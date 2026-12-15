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
