import argparse
from pathlib import Path

from _common import connect
from _text import batches
from datasets import load_dataset


def main():
    parser = argparse.ArgumentParser(description="Train a regression head from a text,score CSV.")
    parser.add_argument("csv", nargs="?", default=str(Path(__file__).with_name("scores.csv")))
    args = parser.parse_args()
    scores = load_dataset("csv", data_files=args.csv, split="train")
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


if __name__ == "__main__":
    main()
