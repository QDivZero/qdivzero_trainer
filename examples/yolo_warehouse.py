import argparse

from _common import connect
from _yolo import batches


def main():
    parser = argparse.ArgumentParser(description="Train new pallet and carton outputs.")
    parser.add_argument("folder", nargs="?", default="warehouse")
    args = parser.parse_args()

    with connect() as model:
        model.open_model(task="yolo", new_classes=["pallet", "carton"])
        for images, labels in batches(args.folder):
            result = model.train_step(images=images, labels=labels, learning_rate=1e-4)
            print(images[0].name, result["loss"])
        saved = model.save("warehouse-epoch-1", download_to="./checkpoints")
        print(saved.id, saved.local_path)


if __name__ == "__main__":
    main()
