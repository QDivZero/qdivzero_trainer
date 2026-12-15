from _common import connect
from _text import batches
from datasets import load_dataset


def main():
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


if __name__ == "__main__":
    main()
