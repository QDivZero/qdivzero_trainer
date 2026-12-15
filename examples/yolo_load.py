"""Load a detector, train one epoch and save it under a new checkpoint ID."""

import argparse

from _common import connect
from _yolo import batches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--weights", help="Local .pt path or managed checkpoint ID")
    source.add_argument("--resume", help="Managed checkpoint ID with optimizer state")
    source.add_argument("--model", help="Public Hugging Face model ID")
    parser.add_argument("--filename", help="Detection .pt file in the Hugging Face repository")
    parser.add_argument("folder", help="YOLO dataset with images/train and labels/train")
    args = parser.parse_args()
    if args.filename and not args.model:
        parser.error("--filename requires --model")

    with connect() as model:
        if args.model:
            model.open_model(task="yolo", model=args.model, filename=args.filename)
        else:
            model.load(args.resume or args.weights, resume=args.resume is not None)
        for images, labels in batches(args.folder):
            result = model.train_step(images=images, labels=labels, learning_rate=1e-4)
            print(images[0].name, result["loss"])
        saved = model.save("next-epoch", download_to="./checkpoints")
        print(saved.id, saved.local_path)


if __name__ == "__main__":
    main()
