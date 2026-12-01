import base64
import io
import re
import os
import threading
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image, PngImagePlugin

from realitydiff.api import create_app
from realitydiff.storage import AssetBatch, Store


def png(color="blue", size=(80, 64)):
    buff = io.BytesIO()
    info = PngImagePlugin.PngInfo()
    info.add_text("comment", "private identifying metadata")
    Image.new("RGB", size, color).save(buff, format="PNG", pnginfo=info)
    return buff.getvalue()


class FakeEngine:
    def __init__(self):
        self.calls = 0

    def compare(self, before, after, domain):
        self.calls += 1
        if domain != "general":
            raise ValueError("unknown domain")
        payload = {"profile": "demo", "alignment": {"reliable": True},
                   "changes": [{"id": "E1", "label": "box", "kind": "added", "relevance": "operational",
                                "reason": "Box appears in the second capture.", "confidence": .84,
                                "before_box": None, "after_box": [1, 2, 4, 6]}],
                   "summary": "Box added [E1].", "width": before.width, "height": before.height,
                   "warnings": ["Check <evidence>."]}
        return payload, {"before": before, "after": after, "before_overlay": Image.new("RGBA", before.size),
                         "after_overlay": Image.new("RGBA", after.size),
                         "change_mask": Image.new("L", before.size)}


def fixed_vector(text):
    vector = np.zeros(512, dtype=np.float32)
    vector[7 if "box" in text.lower() else 8] = 1
    return vector


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.dir = TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.engine = FakeEngine()
        app = create_app(root=self.dir.name, database_url="", engine_factory=lambda: self.engine)
        self.client = self.enterContext(TestClient(app))
        self.store = app.state.store
        self.enterContext(patch.dict(os.environ, {"RD_CACHE_REVISION": "api-test"}))
        self.enterContext(patch("realitydiff.search.encode", side_effect=fixed_vector))
        self.enterContext(patch("realitydiff.search.space_id", return_value="test-512"))

    def upload(self, env="demo", before=None, after=None, domain="general"):
        return self.client.post("/api/comparisons", files={
            "before": ("../../input.txt", png() if before is None else before, "text/plain"),
            "after": ("camera.jpeg", png("red") if after is None else after, "image/jpeg")},
            data={"environment": env, "domain": domain})

    def test_image_pair_capture_history_search_question_report(self):
        env = "Plant <north>"
        result = self.upload(env)
        self.assertEqual(result.status_code, 201, result.text)
        record = result.json()
        self.assertEqual(record["captures"]["before"]["format"], "PNG")
        asset = self.client.get(record["assets"]["before"])
        self.assertEqual(asset.headers["content-type"], "image/png")
        self.assertNotIn(b"private identifying metadata", asset.content)
        self.assertEqual(self.client.get("/api/comparisons/" + record["id"]).json(), record)
        caps = self.client.get(f"/api/environments/{env}/captures").json()["items"]
        self.assertEqual(len(caps), 2)
        form = {"environment": env, "before_id": record["captures"]["before"]["id"],
                "after_id": record["captures"]["after"]["id"]}
        second = self.client.post("/api/comparisons/from-captures", json=form).json()
        self.assertNotEqual(second["id"], record["id"])
        self.assertEqual(self.engine.calls, 1)
        self.assertEqual(len(self.client.get(f"/api/environments/{env}/captures").json()["items"]), 2)
        self.assertEqual(self.client.post("/api/comparisons/from-captures", json={**form, "environment": "elsewhere"}).status_code, 404)
        history = self.client.get("/api/comparisons", params={"environment": env, "q": "box"}).json()["items"]
        self.assertEqual([h["id"] for h in history], [second["id"], record["id"]])
        self.assertAlmostEqual(history[0]["search_similarity"], 1)
        with patch("realitydiff.search.space_id", return_value="different") as _:
            self.assertEqual(self.client.get("/api/comparisons", params={"q": "box"}).json()["items"], [])
        url = "/api/comparisons/" + record["id"]
        answer = {"answer": "Box added [E1].", "evidence_ids": ["E1"]}
        with patch("realitydiff.reasoning.answer", return_value=answer) as qa:
            self.assertEqual(self.client.post(url + "/questions", json={"question": " What appeared? "}).json(), answer)
            self.assertEqual(qa.call_args.kwargs["before"].size, (80, 64))
        report = self.client.get(url + "/report")
        self.assertIn("attachment", report.headers["content-disposition"])
        self.assertIn("Plant &lt;north&gt;", report.text)
        inline_images = re.findall(r'data:image/png;base64,([A-Za-z0-9+/=]+)', report.text)
        self.assertEqual(len(inline_images), 2)
        with Image.open(io.BytesIO(base64.b64decode(inline_images[0]))) as frame:
            self.assertEqual(frame.getpixel((70, 50)), (0, 0, 255))
        overlay = self.client.get(record["assets"]["after_overlay"])
        with Image.open(io.BytesIO(overlay.content)) as layer:
            self.assertEqual(layer.getpixel((70, 50)), (0, 0, 0, 0))
        self.assertNotIn("Check <evidence>", report.text)

    def test_reject_bad_images_paths_domains_without_history(self):
        self.assertEqual(self.upload(before=b"GIF87a").status_code, 415)
        self.assertEqual(self.upload(before=b"").status_code, 415)
        self.assertEqual(self.upload(before=png(size=(12, 40))).status_code, 422)
        self.assertEqual(self.upload(before=png(size=(8200, 32))).status_code, 413)
        animated = io.BytesIO()
        Image.new("RGB", (64, 64)).save(animated, "PNG", save_all=True,
                                         append_images=[Image.new("RGB", (64, 64), "red")])
        self.assertEqual(self.upload(after=animated.getvalue()).status_code, 415)
        self.assertEqual(self.upload(env="../other").status_code, 422)
        self.assertEqual(self.upload(domain="invalid").status_code, 422)
        self.assertEqual(self.client.get("/api/assets/history.sqlite3").status_code, 404)
        self.assertEqual(self.client.get("/api/comparisons").json()["items"], [])
        self.assertEqual(self.client.get("/api/environments/demo/captures").json()["items"], [])

    def test_retains_only_offset_qualified_capture_time(self):
        exif = Image.Exif()
        exif[0x9003] = "2024:06:15 13:24:51"
        exif[0x9011] = "+02:00"
        exif[0x013B] = "private name"
        data = io.BytesIO()
        Image.new("RGB", (60, 60), "white").save(data, "JPEG", exif=exif)
        item = self.upload(before=data.getvalue()).json()
        cap = item["captures"]["before"]
        self.assertEqual(cap["captured_at"], "2024-06-15T11:24:51+00:00")
        self.assertIsNone(item["captures"]["after"]["captured_at"])
        self.assertNotIn(b"private name", self.client.get(cap["asset"]).content)

    def test_rejected_images_leave_no_files_or_rows(self):
        accepted = self.upload().json()
        def canonical():
            return set(self.store.assets.root.glob("[0-9a-f][0-9a-f]/*.png"))

        tables = ("rd_captures", "rd_comparisons", "rd_inference_cache", "rd_assets")

        def counts():
            with self.store.connection() as db:
                return tuple(db.execute(f"SELECT count(*) FROM {table}").fetchone()[0] for table in tables)

        original_files, original_rows = canonical(), counts()
        rejects = {"after": png("green")}
        self.assertEqual(self.upload(**rejects, domain="unknown").status_code, 422)
        with patch("realitydiff.search.encode", side_effect=RuntimeError("encoder unavailable")):
            self.assertEqual(self.upload(**rejects).status_code, 503)
        self.assertEqual(canonical(), original_files)
        self.assertEqual(counts(), original_rows)
        self.assertEqual(list(self.store.assets.staging.iterdir()), [])
        self.assertEqual(self.client.get(accepted["assets"]["before"]).status_code, 200)

    def test_interrupted_publish_hides_uncommitted_files_and_preserves_shared_images(self):
        accepted = self.upload().json()
        original_files = set(self.store.assets.root.glob("[0-9a-f][0-9a-f]/*.png"))
        publish = AssetBatch.publish

        def interrupt(batch, keys):
            publish(batch, keys)
            raise OSError("simulated failure immediately before commit")

        with patch.object(AssetBatch, "publish", interrupt), self.assertRaises(OSError):
            self.upload(after=png("purple"))
        self.assertEqual(len(self.client.get("/api/comparisons").json()["items"]), 1)
        self.assertEqual(len(self.client.get("/api/environments/demo/captures").json()["items"]), 2)
        crash_files = set(self.store.assets.root.glob("[0-9a-f][0-9a-f]/*.png")) - original_files
        self.assertTrue(crash_files)
        for f in crash_files:
            self.assertEqual(self.client.get("/api/assets/" + f.name).status_code, 404)
        self.assertEqual(self.client.get(accepted["assets"]["before"]).status_code, 200)
        self.assertEqual(self.upload(after=png("purple")).status_code, 201)
        for f in crash_files:
            self.assertEqual(self.client.get("/api/assets/" + f.name).status_code, 200)

    def test_manifest_upgrade_restores_committed_references(self):
        original = self.upload().json()
        with self.store.connection() as db:
            db.execute("DROP TABLE rd_assets")
        upgraded = Store(Path(self.dir.name), "")
        for url in [original["captures"]["before"]["asset"], *original["assets"].values()]:
            self.assertTrue(upgraded.asset_committed(url.rsplit("/", 1)[-1]))

    def test_reject_oversized_stream_even_without_content_length(self):
        boundary = "rd-test"
        header = {"Content-Type": "multipart/form-data; boundary=" + boundary}
        # Supply a streaming generator, forcing Transfer-Encoding: chunked.
        def chunks():
            yield b"--rd-test\r\nContent-Disposition: form-data; name=\"before\"; filename=\"x\"\r\n\r\n"
            yield b"x" * 800
        with patch("realitydiff.ingest.MAX_MULTIPART", 512):
            result = self.client.post("/api/comparisons", content=chunks(), headers=header)
        self.assertEqual(result.status_code, 413)
        large_json = self.client.post("/api/comparisons/x/questions", json={"question": "x"*10000})
        self.assertEqual(large_json.status_code, 413)

    def test_unknown_id_and_blank_questions(self):
        self.assertEqual(self.client.get("/api/comparisons/missing").status_code, 404)
        self.assertEqual(self.client.post("/api/comparisons/x/questions", json={"question": " "}).status_code, 422)

    def test_busy_inference_retries_and_revision_change(self):
        entered, release = threading.Event(), threading.Event()
        original = self.engine.compare

        def blocking(*args, **kwargs):
            entered.set()
            release.wait(5)
            return original(*args, **kwargs)

        with patch.object(self.engine, "compare", side_effect=blocking), ThreadPoolExecutor(1) as pool:
            future = pool.submit(self.upload)
            try:
                self.assertTrue(entered.wait(4))
                denied = self.upload()
                self.assertEqual(denied.status_code, 429)
                self.assertIn("retry-after", denied.headers)
            finally:
                release.set()
            self.assertEqual(future.result().status_code, 201)
        with patch.dict(os.environ, {"RD_CACHE_REVISION": "bumped"}):
            self.assertEqual(self.upload().status_code, 201)
        self.assertEqual(self.engine.calls, 2)


@unittest.skipUnless(os.getenv("RD_TEST_DATABASE_URL"), "set RD_TEST_DATABASE_URL to a disposable pgvector database")
class PostgresIntegrationTests(unittest.TestCase):
    def test_native_vector_search_and_space_filter(self):
        with TemporaryDirectory() as tmp:
            store = Store(Path(tmp), os.environ["RD_TEST_DATABASE_URL"])
            env = "integration-" + uuid.uuid4().hex
            rgb = Image.new("RGB", (32, 32), "green")
            with store.assets.batch() as batch:
                cap = batch.capture(rgb, {"width": 32, "height": 32, "format": "PNG", "byte_size": 100})
                data = {"payload": {"summary": "box"}, "assets": {}}
                first = store.save(env, "general", cap, cap, data, "v1", fixed_vector("box"), batch)
                store.save(env, "general", cap, cap, data, "v1", fixed_vector("plane"), batch)
                store.save(env, "general", cap, cap, data, "v2", fixed_vector("box"), batch)
            items = store.history(env, 10, 0, fixed_vector("box"), "v1")
            self.assertEqual(len(items), 2)
            self.assertEqual(items[0]["id"], first["id"])
            self.assertAlmostEqual(items[0]["search_similarity"], 1)
