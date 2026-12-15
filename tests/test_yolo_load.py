import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from uuid import uuid4

import httpx

from qdivzero_trainer import TrainingClient


@unittest.skipUnless(importlib.util.find_spec("tinker"), "install the yolo extra")
class LoadTests(unittest.TestCase):
    def setUp(self):
        self.checkpoint = str(uuid4())
        self.model = str(uuid4())
        self.calls = []
        self.mode = None
        self.client = TrainingClient(
            "https://gateway.test", "key", "detector", transport=httpx.MockTransport(self.handle)
        )
        self.addCleanup(self.client.close)

    def handle(self, request):
        op = request.url.path.split("/")[-1]
        if request.url.host != "gateway.test":
            self.assertNotIn("authorization", request.headers)
            self.assertNotIn("cookie", request.headers)
            if request.url.host == "huggingface.co":
                self.assertEqual(request.url.path, "/owner/repo/resolve/" + "a" * 40 + "/best.pt")
                return httpx.Response(200, content=b"weights")
            self.assertEqual(request.method, "PUT")
            self.assertEqual(request.headers["If-None-Match"], "*")
            self.assertEqual(request.headers["Content-Length"], "7")
            self.assertEqual(request.content, b"weights")
            return httpx.Response(200)
        body = json.loads(request.content or "{}")
        self.calls.append(op)
        result = {"request_id": op}
        if op == "resolve_yolo":
            result = {"model": "owner/repo", "revision": "a" * 40, "filename": "best.pt"}
            if body["model"] == "Ultralytics/YOLO26n":
                result = {"model": body["model"], "bundled": True}
        if op == "archive":
            result = {"id": self.checkpoint, "yolo": True}
        if op == "prepare_yolo_upload":
            self.assertEqual(body["sha256"], hashlib.sha256(b"weights").hexdigest())
            self.assertEqual(body["size_bytes"], 7)
            result = {
                "id": self.checkpoint,
                "url": "https://storage.test/upload",
                "headers": {"If-None-Match": "*"},
            }
        if op == "create_session":
            result = {"session_id": "s"}
        if op == "restore_checkpoint":
            self.mode = body["yolo_mode"]
            self.assertEqual(body["seq_id"], 1)
            self.assertEqual(body["checkpoint_id"], self.checkpoint)
        if op == "retrieve_future":
            result = {
                "create_model": {"model_id": self.model},
                "restore_checkpoint": {"type": "load_weights", "checkpoint_id": self.checkpoint},
            }[body["request_id"]]
        if op == "get_info":
            extra = ["pallet"] if self.mode == "resume" else []
            result = {
                "model_data": {
                    "arch": "YOLOForObjectDetection",
                    "class_names": ["person"] + extra,
                    "yolo_new_classes": extra,
                    "model_name": "Ultralytics/YOLO26n",
                }
            }
        return httpx.Response(200, json=result)

    def test_local(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "best.pt"
            path.write_bytes(b"weights")
            with self.assertRaises(ValueError):
                self.client.load(path, resume=True)
            self.assertFalse(self.calls)
            self.client.load(path)
            self.assertEqual(self.mode, "import")
            with self.assertRaises(RuntimeError):
                self.client.load(path)

    def test_hugging_face(self):
        self.client.open_model(task="yolo", model="owner/repo", filename="best.pt")
        self.assertEqual(self.mode, "import")
        self.assertIn("resolve_yolo", self.calls)

    def test_explicit_bundled_model_is_already_a_source(self):
        self.client.open_model(task="yolo", model="Ultralytics/YOLO26n")
        with self.assertRaises(RuntimeError):
            self.client.load(self.checkpoint)
        self.assertNotIn("restore_checkpoint", self.calls)

    def test_failed_import_cannot_train_the_original_detector(self):
        def fail_put(request):
            if request.method == "PUT":
                return httpx.Response(403)
            return self.handle(request)

        with TrainingClient(
            "https://gateway.test", "key", "detector", transport=httpx.MockTransport(fail_put)
        ) as model:
            with self.assertRaisesRegex(ValueError, "403"):
                model.open_model(task="yolo", model="owner/repo")
            with self.assertRaises(RuntimeError):
                model.save("wrong-detector")
            with self.assertRaises(RuntimeError):
                model.train_step(images=[b"x"], labels=[[(0, 0.5, 0.5, 0.2, 0.2)]])
            self.assertNotIn("restore_checkpoint", self.calls)

    def test_existing_checkpoint(self):
        self.client.load(self.checkpoint)
        self.assertEqual(self.mode, "weights")
        self.assertNotIn("prepare_yolo_upload", self.calls)

    def test_resume_refreshes_class_mapping(self):
        self.client.open_model(task="yolo")
        self.client.load(self.checkpoint, resume=True)
        self.assertEqual(self.mode, "resume")
        self.assertEqual(list(self.client._detector.ids), [1])
