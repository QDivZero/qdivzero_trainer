# QDivZero Trainer

Python client for a dedicated QDivZero Trainer endpoint. Train a classifier or
regressor, replace a projection, or quantize a model after training. The model
and optimizer run on the trainer. The client needs Python 3.10+ and HTTPX.

```sh
pip install qdivzero-trainer
```

## Train a classifier

For the managed gateway use `https://api.qdiv0.com` (without `/api/v1`),
your QDivZero account API key and the **training name** from the console.
For a direct trainer tunnel use its local URL, dedicated bearer token and
deployed model ID instead. Managed checkpoints require the gateway.
Set `QDIVZERO_TRAINER_URL`,
`QDIVZERO_TRAINER_TOKEN` and `QDIVZERO_BASE_MODEL` in your environment.
The examples assume a causal LM with an `lm_head` projection.

```python
import os
from qdivzero_trainer import TrainingClient

def connect():
    return TrainingClient(
        base_url=os.environ["QDIVZERO_TRAINER_URL"],
        token=os.environ["QDIVZERO_TRAINER_TOKEN"],
        base_model=os.environ["QDIVZERO_BASE_MODEL"],
    )

# Use the deployed model's tokenizer to produce unpadded sequences.
tokens = [[1, 42, 17], [1, 15]]
with connect() as model:
    model.replace_layer("lm_head", type="classification", num_classes=3)
    print(model.train_step(tokens, labels=[2, 0], learning_rate=0.001))
    print(model.predict(tokens))
```

`train_step` returns the mean loss and predictions before the update.
The trainer accepts up to 128 sequences and 8192 tokens per step. Send
one zero-based class index per sequence, or one numeric target for regression.

## Fine-tuning from a dataset

These are supervised **head-only** examples: the backbone is frozen and
only the new output projection learns. Use a fresh managed trainer for
each example. The examples use the `connect()` helper above with a trainer
deployed from `Qwen/Qwen3-0.6B`. The gateway takes the trainer's name;
the tokenizer takes the original Hugging Face model ID and revision.

Install the extra libraries locally. Only token IDs and labels are sent
to the trainer. The checkpoint examples require client 0.2.0 or later.

```sh
python -m pip install datasets transformers
```

Run this shared setup after defining `connect()`:

```python
from datasets import load_dataset
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(
    "Qwen/Qwen3-0.6B", revision="c1899de289a04d12100db370d81485cdf75e47ca"
)

def batches(dataset, target, batch_size=8):
    for start in range(0, len(dataset), batch_size):
        rows = dataset[start:start + batch_size]
        inputs = tokenizer(rows["text"], truncation=True, max_length=256, padding=False)
        yield inputs["input_ids"], rows[target]
```

### Example 1: news classification with Hugging Face AG News

Train on 256 articles and evaluate on 64 held-out examples. AG News
labels are `0` World, `1` Sports, `2` Business and `3` Sci/Tech.

```python
news = load_dataset("fancyzhx/ag_news", revision="eb185aade064a813bc0b7f42de02595523103ca4")
train = news["train"].shuffle(seed=42).select(range(256))
test = news["test"].shuffle(seed=42).select(range(64))

with connect() as model:
    model.replace_layer("lm_head", type="classification", num_classes=4, pooling="mean")
    for epoch in range(2):
        total_loss = 0.0
        for ids, labels in batches(train.shuffle(seed=epoch), "label"):
            result = model.train_step(ids, labels, learning_rate=0.001)
            total_loss += result["loss"] * len(labels)
        print(f"epoch {epoch + 1}: loss={total_loss / len(train):.4f}")

    correct = 0
    for ids, labels in batches(test, "label"):
        correct += sum(p == y for p, y in zip(model.predict(ids), labels, strict=True))
    print(f"test accuracy: {correct / len(test):.1%}")
    saved = model.save("ag-news-epoch-2", download_to="./checkpoints")
    print(saved.id, saved.local_path)
```

### Example 2: predicting a score from a local CSV

Create `scores.csv` with non-empty text and numeric scores. These rows
demonstrate the input format; use a larger dataset for meaningful metrics.

```csv
text,score
Delivery was fast and everything works,0.95
The item arrived damaged,0.05
Instructions were hard to follow,0.35
Exactly what I needed,1.0
It works but the packaging was poor,0.55
The replacement never arrived,0.1
Customer support solved my problem,0.85
The experience was average,0.5
```

Run on a new trainer, reusing the shared setup:

```python
scores = load_dataset("csv", data_files="scores.csv", split="train")
split = scores.train_test_split(test_size=0.25, seed=42)

with connect() as model:
    model.replace_layer("lm_head", type="regression", pooling="mean")
    for epoch in range(3):
        for ids, targets in batches(split["train"].shuffle(seed=epoch), "score", batch_size=2):
            model.train_step(ids, targets, learning_rate=0.0001)

    errors = []
    for ids, targets in batches(split["test"], "score"):
        errors.extend(abs(p - y) for p, y in zip(model.predict(ids), targets, strict=True))
    print(f"test MAE: {sum(errors) / len(errors):.4f}")
    print(model.save("scores-epoch-3").id)
```

## YOLO object detection from a dataset

YOLO uses the managed gateway's **Tinker** interface. The `TrainingClient`
above is for text models. Deploy **YOLO26n** as `detector` in the console
and set `QDIVZERO_TRAINER_TOKEN` to your account API key. Run the shared
setup and **one** example per fresh trainer session.

```sh
python -m pip install tinker==0.27.2 httpx
```

### Shared setup: read YOLO labels and train one epoch

Pair `images/train/scene.jpg` with `labels/train/scene.txt`. Each line is
`class_id center_x center_y width height`, with coordinates normalized
to the image dimensions. Export **detection** labels, not segmentation
polygons. This example expects at least one annotated object per image.

```python
import json
import os
from pathlib import Path

import httpx
import tinker
from tinker import types

gateway = "https://api.qdiv0.com"
key = os.environ["QDIVZERO_TRAINER_TOKEN"]
service = tinker.ServiceClient(base_url=gateway, api_key="tml-" + key)

def detection(image, label, class_ids):
    boxes, ids = [], []
    for line in label.read_text().splitlines():
        if not line.strip():
            continue
        cls, x, y, w, h = line.split()
        ids.append(class_ids[int(cls)])
        boxes.extend(map(float, (x, y, w, h)))
    if not ids:
        raise ValueError(f"No objects in {label}")
    fmt = "png" if image.suffix.lower() == ".png" else "jpeg"
    chunk = types.ImageChunk(data=image.read_bytes(), format=fmt)
    return types.Datum(
        model_input=types.ModelInput(chunks=[chunk]),
        loss_fn_inputs={
            "boxes": types.TensorData(data=boxes, dtype="float32", shape=[len(ids), 4]),
            "class_ids": types.TensorData(data=ids, dtype="int64", shape=[len(ids)]),
        },
    )

def train_detector(trainer, folder, class_ids, name):
    root = Path(folder)
    images = sorted(p for p in (root / "images/train").iterdir()
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not images:
        raise ValueError(f"No training images in {root}")
    for image in images:
        label = root / "labels/train" / f"{image.stem}.txt"
        datum = detection(image, label, class_ids)
        result = trainer.forward_backward([datum], "yolo_detection").result()
        trainer.optim_step(types.AdamParams(learning_rate=1e-4)).result()
        print(image.name, result.metrics["loss:mean"])
    return trainer.save_state(name).result()
```

The gateway accepts up to eight images and **1 MiB per request**, including
the labels and protocol overhead. The examples use one image per step.
Resize or compress large images before uploading, preserving the aspect ratio.

### Example 1: fine-tune the original COCO classes

Unzip [COCO8](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco8.zip)
in your working directory. Its four training images use the same 80 class
IDs as the COCO-pretrained YOLO26n, so no remapping is needed.

```python
trainer = service.create_lora_training_client(base_model="detector", rank=8)
saved = train_detector(trainer, "coco8", {i: i for i in range(80)}, "coco8-epoch-1")
print(saved.path)
```

### Example 2: add pallet and carton classes

Use an unfused detector and a `warehouse` dataset with local IDs `0` for
pallet and `1` for carton. For example, `warehouse/labels/train/scene.txt`
could describe two objects in `warehouse/images/train/scene.jpg`:

```text
0 0.30 0.60 0.40 0.50
1 0.75 0.35 0.20 0.25
```

Train only the new class outputs. The gateway appends new names after the
original classes. Look up their actual IDs so local label `0` does not
accidentally train the original `person` class.

```python
names = ["pallet", "carton"]
trainer = service.create_lora_training_client(
    base_model="detector", rank=8,
    train_mlp=False, train_attn=False, train_unembed=False,
    user_metadata={"yolo_new_classes": json.dumps(names)},
)
info = httpx.post(
    gateway + "/api/v1/get_info", headers={"X-API-Key": "tml-" + key},
    json={"model_id": trainer.model_id},
).raise_for_status().json()
classes = info["model_data"]["class_names"]
mapping = {i: classes.index(name) for i, name in enumerate(names)}
saved = train_detector(trainer, "warehouse", mapping, "warehouse-epoch-1")
print(saved.path)
```

### Download either detector

The archive contains `yolo.pt` with the merged weights and class names.
Use the signed URL without sending your account key to storage.

```python
rest = service.create_rest_client()
archive = rest.get_checkpoint_archive_url_from_tinker_path(saved.path).result()
with httpx.stream("GET", archive.url, timeout=60) as response:
    response.raise_for_status()
    with Path("detector.tar").open("wb") as output:
        for block in response.iter_bytes():
            output.write(block)
```

## Layer replacement

Choose one operation per fresh trainer before training:

- `model.open_model()` preserves the original weights and trains on next-token
  indices. Without a replacement, the whole model is trainable.
- `model.replace_layer("lm_head", type="regression", pooling="mean")` uses a
  single output and mean squared error. `pooling` defaults to `"last_token"`.
- `model.replace_layer("model.layers.0.mlp.down_proj", type="linear", out_features=4096)`
  replaces a linear layer. Internal projections must preserve the original
  output width; adapt the example to your model.

Replacement freezes the backbone by default. Pass `freeze_backbone=False`
to train it as well. Use one client sequentially per dedicated trainer.
Closing the context closes the HTTP connection, not the deployment.

## Quantization

On a fresh trainer, reuse `connect()` and `tokens` from the first example:

```python
with connect() as model:
    model.replace_layer("lm_head", type="classification", num_classes=3)
    model.transform_layer("lm_head", dtype="int8", mode="qat")
    model.train_step(tokens, labels=[2, 0])
    report = model.transform_layer("lm_head", dtype="int8", mode="ptq")
    print(report["original_bytes"], report["stored_bytes"])
    print(model.predict(tokens))
```

QAT simulates weight quantization while retaining trainable weights.
**PTQ ends training for the session** and packs the selected weights for
inference. You can still pack other layers. Calling `transform_layer` first
opens the original model automatically. For example, on a fresh endpoint:

```python
with connect() as model:
    print(model.transform_layer("model.layers.*.mlp", dtype="nvfp4"))
```

Supported weight formats: `int8`, `fp8` (alias `fp8_e4m3`), `fp8_e5m2`,
`nvfp4` (input width divisible by 16), and `bitnet` (ternary weights, input
width divisible by four). Reported bytes cover the selected projections,
including scales and biases. They do not measure peak GPU memory or latency.

## Managed checkpoints (0.2.0)

Use the gateway with checkpoint storage enabled. Each save needs a fresh
name in the session. Save before PTQ to resume training, or after PTQ to
preserve the packed inference model.

```python
with connect() as model:
    model.replace_layer("lm_head", type="classification", num_classes=3)
    model.train_step(tokens, [2, 0])
    model.transform_layer("lm_head", dtype="int8")
    checkpoint = model.save("int8-final", download_to="./models")
    print(checkpoint.id, checkpoint.local_path)
```

Omit `download_to` for remote storage only. The optional local copy streams
after the remote object and manifest are confirmed. If that copy fails,
`CheckpointDownloadError.checkpoint` keeps the saved ID. After releasing
the GPU, downloads still work with the same account:

```python
with connect() as client:
    archive = client.download(checkpoint.id, "./models")
    # Or consume one block at a time; exhaust the iterator for verification.
    for block in client.stream(checkpoint.id):
        print(len(block))
```

`download` atomically replaces `<id>.tar` after size and SHA-256 verification.
These are native checkpoints (up to 4 GiB), not standalone model exports.
Restore on a **fresh** managed session with matching model revision and
layer settings, before prediction, transformation or training:

```python
with connect() as model:
    model.replace_layer("lm_head", type="classification", num_classes=3)
    model.load(checkpoint.id)
    print(model.predict(tokens))
```

## Errors and development

HTTP errors raise `httpx.HTTPStatusError`. The client waits up to 900 seconds
by default for each queued operation. A `TimeoutError` does not cancel the
remote operation; check its status before repeating a training step.

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
```

Licensed under [Apache-2.0](LICENSE).
