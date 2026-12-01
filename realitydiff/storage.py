"""Content-addressed images and transactional comparison/capture history."""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import tempfile
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

ASSET_KEY = re.compile(r"[0-9a-f]{64}\.png\Z")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def asset_url(key: str) -> str:
    return f"/api/assets/{key}"


def serialize(value) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def vector_array(values) -> np.ndarray:
    v = np.asarray(values, dtype="<f4").reshape(-1)
    if v.shape != (512,) or not np.isfinite(v).all():
        raise ValueError("Search requires a finite 512-dimensional embedding.")
    norm = np.linalg.norm(v)
    if norm < 1e-10:
        raise ValueError("Empty search embedding.")
    return v / norm


def key_from_url(value: str) -> str:
    prefix = "/api/assets/"
    key = value.removeprefix(prefix)
    if not value.startswith(prefix) or not ASSET_KEY.fullmatch(key):
        raise ValueError("Invalid internal asset reference.")
    return key


def sync_directory(path: Path):
    # File data was fsynced before publication. Persist the new directory entries on POSIX.
    if os.name == "posix":
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


class Assets:
    def __init__(self, root: Path):
        self.root = root
        self.staging = root / ".staging"
        self.staging.mkdir(exist_ok=True, parents=True, mode=0o700)

    def path(self, key: str) -> Path:
        if not ASSET_KEY.fullmatch(key):
            raise KeyError(key)
        return self.root / key[:2] / key

    @contextmanager
    def batch(self):
        with tempfile.TemporaryDirectory(prefix="request-", dir=self.staging) as tmp:
            yield AssetBatch(self, Path(tmp))

    def read(self, key: str) -> Image.Image:
        with Image.open(self.path(key)) as image:
            return image.copy()


class AssetBatch:
    """Private writes on the target volume. Only Store.save publishes canonical bytes."""
    def __init__(self, assets: Assets, directory: Path):
        self.assets = assets
        self.directory = directory
        self.files: dict[str, Path] = {}

    def put(self, image: Image.Image) -> str:
        clean = Image.frombytes(image.mode, image.size, image.tobytes())
        # Stream PNG encoding to a private temporary file. Hash the file without buffering its bytes.
        with tempfile.NamedTemporaryFile(dir=self.directory, delete=False) as tmp:
            clean.save(tmp, format="PNG", compress_level=3)
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp.seek(0)
            key = hashlib.file_digest(tmp, "sha256").hexdigest() + ".png"
        if key in self.files:
            Path(tmp.name).unlink()
        else:
            self.files[key] = Path(tmp.name)
        return key

    def capture(self, image: Image.Image, metadata: dict) -> dict:
        return {**metadata, "id": uuid.uuid4().hex, "created_at": now(), "asset": asset_url(self.put(image))}

    def publish(self, keys: set[str]):
        # Racing writers can install the same immutable bytes. Never unlink another writer's file.
        directories = set()
        for key in keys:
            target = self.assets.path(key)
            if key in self.files:
                target.parent.mkdir(exist_ok=True)
                try:
                    os.link(self.files[key], target)
                except FileExistsError:
                    pass
                directories.add(target.parent)
            if not target.is_file():
                raise FileNotFoundError("Referenced evidence file is missing.")
        for directory in directories:
            sync_directory(directory)
        sync_directory(self.assets.root)


class Store:
    def __init__(self, root: Path, database_url: str | None):
        root.mkdir(exist_ok=True, parents=True)
        self.assets = Assets(root / "assets")
        self.pg = bool(database_url)
        if database_url and not database_url.startswith(("postgresql://", "postgres://")):
            raise ValueError("DATABASE_URL must use postgresql:// or postgres://; leave unset for SQLite.")
        self.dsn = database_url or str(root / "history.sqlite3")
        with self.connection() as db:
            if self.pg:
                # Serialize schema bootstrap across workers sharing the database.
                db.execute("SELECT pg_advisory_xact_lock(93811427)")
                db.execute("CREATE EXTENSION IF NOT EXISTS vector")
            else:
                db.execute("PRAGMA journal_mode=WAL")
                db.execute("BEGIN IMMEDIATE")
            db.execute("""CREATE TABLE IF NOT EXISTS rd_captures (
                id TEXT PRIMARY KEY, environment TEXT NOT NULL, created_at TEXT NOT NULL, metadata TEXT NOT NULL)""")
            vector_type = "vector(512)" if self.pg else "BLOB"
            db.execute(f"""CREATE TABLE IF NOT EXISTS rd_comparisons (
                id TEXT PRIMARY KEY, environment TEXT NOT NULL, created_at TEXT NOT NULL,
                before_id TEXT NOT NULL REFERENCES rd_captures(id), after_id TEXT NOT NULL REFERENCES rd_captures(id),
                payload TEXT NOT NULL, space TEXT NOT NULL, embedding {vector_type} NOT NULL)""")
            db.execute("CREATE INDEX IF NOT EXISTS rd_env_time ON rd_comparisons(environment, created_at DESC)")
            db.execute("CREATE INDEX IF NOT EXISTS rd_cap_time ON rd_captures(environment, created_at DESC)")
            # Exact vector ordering preserves recall under environment and space filters.
            db.execute("CREATE TABLE IF NOT EXISTS rd_inference_cache (cache_key TEXT PRIMARY KEY, result TEXT NOT NULL)")
            # One-time manifest backfill keeps pre-staging comparisons readable on upgrade.
            check = ("SELECT to_regclass('rd_assets')" if self.pg
                     else "SELECT name FROM sqlite_master WHERE type='table' AND name='rd_assets'")
            row = db.execute(check).fetchone()
            if not row or row[0] is None:
                db.execute("CREATE TABLE rd_assets (key TEXT PRIMARY KEY)")
                for (metadata,) in db.execute("SELECT metadata FROM rd_captures"):
                    self.record_keys(db, [key_from_url(json.loads(metadata)["asset"])])
                for table, field in (("rd_comparisons", "payload"), ("rd_inference_cache", "result")):
                    for (raw,) in db.execute(f"SELECT {field} FROM {table}"):
                        self.record_keys(db, [key_from_url(url) for url in json.loads(raw)["assets"].values()])


    @contextmanager
    def connection(self):
        if self.pg:
            import psycopg
            db = psycopg.connect(self.dsn, connect_timeout=8)
        else:
            db = sqlite3.connect(self.dsn, timeout=15)
            db.execute("PRAGMA foreign_keys=ON")
            db.create_function("rd_similarity", 2, lambda a, b: float(np.dot(np.frombuffer(a, "<f4"), np.frombuffer(b, "<f4"))),
                               deterministic=True)
        try:
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def execute(self, db, sql, params=()):
        return db.execute(sql.replace("?", "%s") if self.pg else sql, params)

    def record_keys(self, db, keys):
        sql = "INSERT INTO rd_assets(key) VALUES(?) ON CONFLICT(key) DO NOTHING"
        cursor = db.cursor()
        try:
            cursor.executemany(sql.replace("?", "%s") if self.pg else sql, [(key,) for key in sorted(keys)])
        finally:
            cursor.close()

    def asset_committed(self, key):
        with self.connection() as db:
            return self.execute(db, "SELECT 1 FROM rd_assets WHERE key=?", (key,)).fetchone() is not None

    def captures(self, environment: str, limit: int, offset: int) -> list:
        with self.connection() as db:
            rows = self.execute(db, """SELECT metadata FROM rd_captures WHERE environment=?
                ORDER BY created_at DESC,id DESC LIMIT ? OFFSET ?""", (environment, limit, offset))
            return [json.loads(row[0]) for row in rows]

    def get_capture(self, capture_id: str, environment: str) -> dict:
        with self.connection() as db:
            row = self.execute(db, "SELECT metadata FROM rd_captures WHERE id=? AND environment=?",
                               (capture_id, environment)).fetchone()
        if not row:
            raise KeyError(capture_id)
        return json.loads(row[0])

    def cached(self, key: str | None) -> dict | None:
        if key:
            with self.connection() as db:
                row = self.execute(db, "SELECT result FROM rd_inference_cache WHERE cache_key=?", (key,)).fetchone()
            if row:
                return json.loads(row[0])
        return None

    def save(self, environment, domain, before, after, inference, space, embedding, batch, cache_key=None):
        created = now()
        data = {**inference["payload"], "assets": inference["assets"], "id": uuid.uuid4().hex,
                "environment": environment, "domain": domain, "created_at": created,
                "captures": {"before": before, "after": after}}
        v = vector_array(embedding)
        keys = {key_from_url(url) for url in [before["asset"], after["asset"], *inference["assets"].values()]}
        with self.connection() as db:
            for capture in (before, after):
                self.execute(db, """INSERT INTO rd_captures(id,environment,created_at,metadata) VALUES(?,?,?,?)
                    ON CONFLICT(id) DO NOTHING""", (capture["id"], environment, capture["created_at"], serialize(capture)))
            bind = "?::vector" if self.pg else "?"
            params = (data["id"], environment, created, before["id"], after["id"], serialize(data), space,
                      serialize(v.tolist()) if self.pg else v.tobytes())
            self.execute(db, f"""INSERT INTO rd_comparisons(id,environment,created_at,before_id,after_id,payload,space,embedding)
                VALUES(?,?,?,?,?,?,?,{bind})""", params)
            if cache_key:
                self.execute(db, """INSERT INTO rd_inference_cache(cache_key,result) VALUES(?,?)
                    ON CONFLICT(cache_key) DO NOTHING""", (cache_key, serialize(inference)))
            self.record_keys(db, keys)
            # Publish after SQL preparation and before commit. Readers must see committed
            # manifest rows. Crash-window leftovers are reclaimed during offline maintenance.
            batch.publish(keys)
        return data

    def get(self, comparison_id: str) -> dict:
        with self.connection() as db:
            row = self.execute(db, "SELECT payload FROM rd_comparisons WHERE id=?", (comparison_id,)).fetchone()
        if not row:
            raise KeyError(comparison_id)
        return json.loads(row[0])

    def history(self, environment, limit, offset, embedding=None, space=None) -> list:
        fields = "payload"
        filters, select_params, where_params = [], [], []
        order = "created_at DESC,id DESC"
        if environment:
            filters.append("environment=?")
            where_params.append(environment)
        if embedding is not None:
            filters.append("space=?")
            where_params.append(space)
            v = vector_array(embedding)
            if self.pg:
                fields += ", 1-(embedding <=> ?::vector) AS similarity"
                select_params.append(serialize(v.tolist()))
            else:
                fields += ", rd_similarity(embedding,?) AS similarity"
                select_params.append(v.tobytes())
            order = "similarity DESC," + order
        where = " WHERE " + " AND ".join(filters) if filters else ""
        with self.connection() as db:
            rows = self.execute(db, f"SELECT {fields} FROM rd_comparisons{where} ORDER BY {order} LIMIT ? OFFSET ?",
                                (*select_params, *where_params, limit, offset))
            results = []
            for row in rows:
                item = json.loads(row[0])
                if embedding is not None:
                    item["search_similarity"] = float(row[1])
                results.append(item)
        return results
