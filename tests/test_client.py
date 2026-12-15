import json
import unittest

import httpx

from qdivzero_trainer import TrainingClient


class ClientTest(unittest.TestCase):
    def test_transform_original_without_replacing_weights(self):
        requests = []
        replies = iter([{"session_id": "s"}, {"request_id": "1"}, {"model_id": "m"},
                        {"request_id": "2"}, {"layers": ["lm_head"]}])

        def respond(request):
            requests.append((request.url.path, json.loads(request.content)))
            return httpx.Response(200, json=next(replies))

        with TrainingClient("http://localhost:8080", "lease", "org/model",
                            transport=httpx.MockTransport(respond)) as model:
            model.transform_layer("lm_head", dtype="fp8")
        self.assertEqual(requests[1][0], "/api/v1/create_model")
        self.assertEqual(requests[1][1]["model_role"], "supervised")
        self.assertEqual(requests[3][0], "/api/v1/transform_layer")

    def test_create_poll_and_train(self):
        requests = []
        replies = iter([
            (200, {"session_id": "s"}), (200, {"request_id": "1"}),
            (408, {}), (200, {"model_id": "m"}),
            (200, {"request_id": "2"}), (200, {"loss": 0.4}),
            (200, {"request_id": "3"}), (200, {"stored_bytes": 64}),
            (200, {"request_id": "4"}), (200, {"predictions": [2]}),
        ])

        def respond(request):
            self.assertEqual(request.headers["authorization"], "Bearer lease")
            requests.append((request.url.path, json.loads(request.content)))
            status, body = next(replies)
            return httpx.Response(status, json=body)

        with TrainingClient("http://localhost:8080", "lease", "org/model",
                            transport=httpx.MockTransport(respond)) as model:
            model.replace_layer("lm_head", type="classification", num_classes=3)
            self.assertEqual(model.train_step([[2, 4]], [1])["loss"], 0.4)
            self.assertEqual(model.transform_layer("lm_head", dtype="int8")["stored_bytes"], 64)
            self.assertEqual(model.predict([[2, 4]]), [2])
            with self.assertRaises(RuntimeError):
                model.replace_layer("lm_head", type="regression")
        self.assertEqual(requests[1][0], "/api/v1/replace_layer")
        self.assertEqual(requests[1][1]["base_model"], "org/model")
        self.assertEqual(requests[2], requests[3])
        self.assertEqual(requests[4][1]["model_id"], "m")
        self.assertEqual(requests[6][1]["seq_id"], 2)
        self.assertEqual(requests[6][1]["transform"]["mode"], "ptq")
