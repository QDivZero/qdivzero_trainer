from pathlib import Path


def batches(folder):
    root = Path(folder)
    images = sorted(
        p for p in (root / "images/train").iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not images:
        raise ValueError(f"No training images in {root}")
    for image in images:
        label = root / "labels/train" / f"{image.stem}.txt"
        objects = []
        for line in label.read_text().splitlines():
            if line.strip():
                cls, x, y, w, h = line.split()
                objects.append((int(cls), float(x), float(y), float(w), float(h)))
        yield [image], [objects]
