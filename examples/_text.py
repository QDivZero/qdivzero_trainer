from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(
    "Qwen/Qwen3-0.6B", revision="c1899de289a04d12100db370d81485cdf75e47ca"
)


def batches(dataset, target, batch_size=8):
    for start in range(0, len(dataset), batch_size):
        rows = dataset[start : start + batch_size]
        inputs = tokenizer(rows["text"], truncation=True, max_length=256, padding=False)
        yield inputs["input_ids"], rows[target]
