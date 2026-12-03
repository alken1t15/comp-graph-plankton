import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw


SAMPLES = (
    ("train_round", "round", "train"),
    ("train_elongated", "elongated", "train"),
    ("valid_round", "round", "validation"),
    ("valid_elongated", "elongated", "validation"),
    ("holdout_round", "round", "holdout"),
    ("holdout_elongated", "elongated", "holdout"),
    ("competition_001", "", "kaggle_test"),
)


def make_fixture(output: Path) -> None:
    raw = output / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    with (output / "manifest.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("image_id", "path", "label", "split"))
        for index, (image_id, label, split) in enumerate(SAMPLES):
            relative = Path("train", label, f"{image_id}.jpg") if label else Path("test", f"{image_id}.jpg")
            target = raw / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            image = Image.new("L", (48, 48), 245)
            bounds = (7 + index, 18, 35, 29) if label == "elongated" else (10 + index, 11, 33 + index, 34)
            ImageDraw.Draw(image).ellipse(bounds, fill=45 + index * 10)
            image.save(target, quality=95)
            writer.writerow((image_id, relative.as_posix(), label, split))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic pipeline fixtures.")
    parser.add_argument("output", type=Path)
    make_fixture(parser.parse_args().output)
