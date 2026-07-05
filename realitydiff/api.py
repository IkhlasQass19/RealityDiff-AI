"""HTTP interface for a single trusted inspection workspace."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from html import escape
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from PIL import Image, ImageDraw
from pydantic import BaseModel, ConfigDict, Field
from starlette.datastructures import UploadFile

from .ingest import decode_image, domain_name, environment_name, read_form
from .storage import Store, asset_url, serialize

log = logging.getLogger("uvicorn.error")


def event(name, **fields):
    log.info(json.dumps({"event": name, **fields}, separators=(",", ":")))


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=1000)


class Pair(BaseModel):
    model_config = ConfigDict(extra="forbid")
    before_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    after_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    environment: str = Field(min_length=1, max_length=96)
    domain: str = "general"


class InferenceAdmission:
    """One POST per process bounds simultaneous decoders and mutable model predictors."""
    def __init__(self, app):
        self.app = app
        self.slot = threading.BoundedSemaphore(1)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            return await self.app(scope, receive, send)
        if not self.slot.acquire(blocking=False):
            return await JSONResponse({"detail": "Comparison worker busy. Retry shortly."}, 429,
                                      headers={"Retry-After": "2"})(scope, receive, send)
        try:
            if scope["path"] == "/api/comparisons":
                return await self.app(scope, receive, send)
            # The remaining POST routes use short JSON messages. Bound chunked bodies too.
            total = 0

            async def bounded_receive():
                nonlocal total
                message = await receive()
                total += len(message.get("body", b""))
                if total > 8192:
                    raise HTTPException(413, "Request body exceeds 8 KiB.")
                return message
            return await self.app(scope, bounded_receive, send)
        finally:
            self.slot.release()


def report_html(store: Store, item: dict) -> str:
    def label(value) -> str:
        return escape(str(value), quote=True)

    def picture(side, title):
        def open_asset(name):
            return store.assets.read(item["assets"][name].rsplit("/", 1)[-1])
        frame = open_asset(side).convert("RGBA")
        overlay = open_asset(side + "_overlay").convert("RGBA")
        combined = Image.alpha_composite(frame, overlay).convert("RGB")
        draw = ImageDraw.Draw(combined)
        for change in item["changes"]:
            box = change.get(side + "_box")
            if box is None:
                continue
            draw.rectangle(box, outline=(255, 210, 83), width=2)
            x, y = (max(0, int(i)) for i in box[:2])
            draw.text((x+2, y+2), change["id"], fill="white", stroke_width=2, stroke_fill="black")
        stream = io.BytesIO()
        combined.save(stream, format="PNG")
        encoded = base64.b64encode(stream.getvalue()).decode("ascii")
        return f'<figure><img src="data:image/png;base64,{encoded}" alt="{title}"><figcaption>{title}</figcaption></figure>'

    images = picture("before", "Before evidence") + picture("after", "After evidence")
    rows = []
    for c in item["changes"]:
        cells = [c["id"], c["label"], c["kind"], c["relevance"], f'{c["confidence"]:.0%}', c["reason"]]
        rows.append("<tr>" + "".join(f"<td>{label(s)}</td>" for s in cells) + "</tr>")
    warnings = "".join(f"<li>{label(s)}</li>" for s in item.get("warnings", []))
    alignment = "Accepted" if item["alignment"]["reliable"] else "Insufficient evidence"
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'">
<title>RealityDiff AI inspection report</title><style>body{{max-width:960px;margin:4% auto;padding:1rem;font:16px/1.5 system-ui;color:#182c31}}
section{{display:flex;gap:1rem}}figure{{margin:0;flex:1;min-width:0}}img{{width:100%}}table{{border-collapse:collapse}}
th,td{{border-bottom:1px solid #bbb;text-align:left;padding:0.45rem}}small{{color:#455}}</style>
<h1>Visual inspection report</h1><h2>{label(item['environment'])}</h2>
<p>{label(item['created_at'])} · {label(item['profile'])} · {label(item['domain'])}</p>
<p>{label(item['summary'])}</p><p>Alignment: {alignment}. Confidence scores are heuristic evidence scores.</p>
<ul>{warnings}</ul><section>{images}</section><h2>Object evidence</h2>
<table><thead><tr><th>ID</th><th>Object</th><th>Change</th><th>Relevance</th><th>Confidence</th><th>Observation</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table><p><small>RealityDiff AI · Comparison {label(item['id'])} · For human review.</small></p></html>"""


UPLOAD_SCHEMA = {"requestBody": {"required": True, "content": {"multipart/form-data": {"schema": {
    "type": "object", "properties": {"before": {"type": "string", "format": "binary"},
    "after": {"type": "string", "format": "binary"}, "environment": {"type": "string"},
    "domain": {"type": "string", "default": "general"}}, "required": ["before", "after", "environment"]}}}}}


def create_app(root=None, database_url=None, engine_factory=None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        app.state.store = await run_in_threadpool(Store, Path(root or os.getenv("REALITYDIFF_DATA_DIR", "data")),
                                                 database_url if database_url is not None else os.getenv("DATABASE_URL"))
        app.state.engine = None
        yield

    app = FastAPI(title="RealityDiff AI", version="1.0.0", lifespan=lifespan)
    app.add_middleware(InferenceAdmission)

    def compute(before, after, before_meta, after_meta, environment, domain, batch):
        from . import search
        start = time.monotonic()
        store = app.state.store
        revision = os.getenv("RD_CACHE_REVISION", "").strip()
        cache_key = None
        if revision:
            signature = [revision, os.getenv("RD_PROFILE", "demo"), domain, before_meta["asset"], after_meta["asset"]]
            cache_key = hashlib.sha256(serialize(signature).encode()).hexdigest()
        inference = store.cached(cache_key)
        hit = inference is not None
        try:
            if inference is None:
                if app.state.engine is None:
                    if engine_factory:
                        app.state.engine = engine_factory()
                    else:
                        from .engine import Engine
                        app.state.engine = Engine()
                payload, images = app.state.engine.compare(before, after, domain=domain)
                urls = {name: asset_url(batch.put(im)) for name, im in images.items()}
                inference = {"payload": payload, "assets": urls}
            payload = inference["payload"]
            text = " ".join([payload["summary"], *(f"{c['kind']} {c['label']} {c['relevance']}" for c in payload["changes"])])
            space = search.space_id()
            embedding = search.encode(text)
        except ValueError as exc:
            # Configuration locations and model paths belong in server logs only.
            if "domain" in str(exc).lower():
                raise HTTPException(422, "Unknown relevance domain.") from exc
            log.exception("Comparison rejected by the configured pipeline")
            raise HTTPException(422, "The comparison could not be processed with the configured pipeline.") from exc
        except (RuntimeError, ImportError, FileNotFoundError) as exc:
            log.exception("Inference dependency unavailable")
            raise HTTPException(503, "The configured model or search backend is unavailable.") from exc
        item = store.save(environment, domain, before_meta, after_meta, inference, space, embedding, batch, cache_key)
        event("comparison.saved", id=item["id"], profile=item["profile"], cache_hit=hit,
              elapsed_ms=round((time.monotonic()-start)*1000))
        return item

    def upload(before_file, after_file, environment, domain):
        before = decode_image(before_file)
        after = decode_image(after_file)
        store = app.state.store
        with store.assets.batch() as batch:
            return compute(before.image, after.image, batch.capture(before.image, before.metadata),
                           batch.capture(after.image, after.metadata), environment, domain, batch)

    def get_item(comparison_id):
        try:
            return app.state.store.get(comparison_id)
        except KeyError as exc:
            raise HTTPException(404, "Comparison not found.") from exc

    @app.get("/api/health")
    def health():
        with app.state.store.connection() as db:
            db.execute("SELECT 1")
        return {"status": "ok", "database": "postgresql" if app.state.store.pg else "sqlite",
                "profile": os.getenv("RD_PROFILE", "demo")}

    @app.post("/api/comparisons", status_code=201, openapi_extra=UPLOAD_SCHEMA)
    async def compare(request: Request):
        form = await read_form(request)
        try:
            pairs = form.multi_items()
            if len(pairs) != len(form) or set(form) - {"before", "after", "environment", "domain"}:
                raise HTTPException(422, "Unexpected or duplicate upload fields.")
            before, after = form.get("before"), form.get("after")
            if not isinstance(before, UploadFile) or not isinstance(after, UploadFile):
                raise HTTPException(422, "Both before and after must be image files.")
            name, domain = form.get("environment", ""), form.get("domain", "general")
            if not isinstance(name, str) or not isinstance(domain, str):
                raise HTTPException(422, "Invalid environment or domain.")
            return await run_in_threadpool(upload, before.file, after.file, environment_name(name), domain_name(domain))
        finally:
            await form.close()

    @app.post("/api/comparisons/from-captures", status_code=201)
    def compare_captures(pair: Pair):
        store = app.state.store
        environment = environment_name(pair.environment)
        try:
            before = store.get_capture(pair.before_id, environment)
            after = store.get_capture(pair.after_id, environment)
        except KeyError as exc:
            raise HTTPException(404, "Capture not found in this environment.") from exc
        with store.assets.batch() as batch:
            return compute(store.assets.read(before["asset"].rsplit("/", 1)[-1]),
                           store.assets.read(after["asset"].rsplit("/", 1)[-1]), before, after, environment,
                           domain_name(pair.domain), batch)

    @app.get("/api/environments/{environment}/captures")
    def captures(environment: str, limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0)):
        return {"items": app.state.store.captures(environment_name(environment), limit, offset)}

    @app.get("/api/comparisons")
    def history(environment: str = Query("", max_length=96), q: str = Query("", max_length=512),
                limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0)):
        from . import search
        query = q.strip()
        try:
            embedding, space = (search.encode(query), search.space_id()) if query else (None, None)
        except (RuntimeError, ImportError, FileNotFoundError, ValueError) as exc:
            raise HTTPException(503, "The configured search encoder is unavailable.") from exc
        return {"items": app.state.store.history(environment_name(environment) if environment else None,
                                                  limit, offset, embedding, space)}

    @app.get("/api/comparisons/{comparison_id}")
    def comparison(comparison_id: str):
        return get_item(comparison_id)

    @app.post("/api/comparisons/{comparison_id}/questions")
    def question(comparison_id: str, body: Question):
        from .reasoning import answer
        item = get_item(comparison_id)
        assets = app.state.store.assets
        before, after = (assets.read(item["assets"][k].rsplit("/", 1)[-1]) for k in ("before", "after"))
        return answer(item, body.question, before=before, after=after)

    @app.get("/api/comparisons/{comparison_id}/report", response_class=HTMLResponse)
    def report(comparison_id: str):
        item = get_item(comparison_id)
        return HTMLResponse(report_html(app.state.store, item), headers={
            "Content-Disposition": f'attachment; filename="realitydiff-{item["id"]}.html"',
            "X-Content-Type-Options": "nosniff"})

    @app.get("/api/assets/{key}")
    def asset(key: str):
        try:
            path = app.state.store.assets.path(key)
        except KeyError as exc:
            raise HTTPException(404, "Asset not found.") from exc
        if not app.state.store.asset_committed(key) or not path.is_file():
            raise HTTPException(404, "Asset not found.")
        return FileResponse(path, media_type="image/png", headers={
            "X-Content-Type-Options": "nosniff", "Cache-Control": "private, max-age=31536000, immutable"})

    return app


app = create_app()
