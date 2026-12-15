"""YOLO wire format; the shared client owns transport, sessions and checkpoints."""

from pathlib import Path

try:
    from tinker import types
    from tinker.proto.request_conv import forward_backward_request_to_proto
    from tinker.proto.response_conv import deserialize_forward_backward_output
except ImportError as exc:
    raise ImportError("YOLO requires Python 3.11+ and pip install 'qdivzero-trainer[yolo]'") from exc


class Detector:
    def __init__(self, names):
        if names is not None and (
            not isinstance(names, list)
            or not 1 <= len(names) <= 128
            or any(not isinstance(n, str) or not n.strip() or len(n) > 100 for n in names)
            or len(set(names)) != len(names)
        ):
            raise ValueError("provide 1–128 unique YOLO class names")
        self.names = names
        self.ids = []

    def bind(self, info):
        classes = info.get("class_names")
        if info.get("arch") != "YOLOForObjectDetection" or not classes:
            raise ValueError("expected a YOLO trainer with class names")
        if self.names and classes[-len(self.names) :] != self.names:
            raise ValueError("trainer did not append the requested classes")
        count = len(self.names or classes)
        self.ids = range(len(classes) - count, len(classes))

    def datum(self, image, rows):
        data = image if isinstance(image, bytes) else Path(image).read_bytes()
        if data.startswith(b"\xff\xd8\xff"):
            fmt = "jpeg"
        elif data.startswith(b"\x89PNG\r\n\x1a\n"):
            fmt = "png"
        else:
            raise ValueError("expected JPEG or PNG image data")
        boxes, ids = [], []
        for cls, x, y, w, h in rows:
            if type(cls) is not int or not 0 <= cls < len(self.ids):
                raise ValueError("invalid YOLO class index")
            if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                raise ValueError("expected normalized YOLO coordinates")
            ids.append(self.ids[cls])
            boxes.extend((x, y, w, h))
        if not ids:
            raise ValueError("expected at least one object per image")
        return types.Datum(
            model_input=types.ModelInput(chunks=[types.ImageChunk(data=data, format=fmt)]),
            loss_fn_inputs={
                "boxes": types.TensorData(data=boxes, dtype="float32", shape=[len(ids), 4]),
                "class_ids": types.TensorData(data=ids, dtype="int64", shape=[len(ids)]),
            },
        )

    def encode(self, model_id, sequence, images, labels):
        if not 1 <= len(images) <= 8 or len(images) != len(labels):
            raise ValueError("expected 1–8 images with matching label lists")
        data = [self.datum(image, rows) for image, rows in zip(images, labels)]
        request = types.ForwardBackwardRequest(
            model_id=model_id,
            seq_id=sequence,
            forward_backward_input=types.ForwardBackwardInput(data=data, loss_fn="yolo_detection"),
        )
        body = forward_backward_request_to_proto(request).SerializeToString()
        if len(body) > 1 << 20:
            raise ValueError("YOLO batch exceeds 1 MiB; use fewer or smaller images")
        return body

    @staticmethod
    def loss(content):
        return deserialize_forward_backward_output(content).metrics["loss:mean"]
