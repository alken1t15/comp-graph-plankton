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
    with (
        (output / "manifest.csv").open("w", newline="", encoding="utf-8") as manifest,
        (output / "features.csv").open("w", newline="", encoding="utf-8") as features,
    ):
        manifest_writer = csv.writer(manifest)
        feature_writer = csv.writer(features)
        manifest_writer.writerow(("image_id", "path", "label", "split"))
        feature_writer.writerow(("image_id", "fixture_aspect_ratio", "fixture_gray_level"))
        for index, (image_id, label, split) in enumerate(SAMPLES):
            relative = Path("train", label, f"{image_id}.jpg") if label else Path("test", f"{image_id}.jpg")
            target = raw / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            image = Image.new("L", (48, 48), 245)
            bounds = (7 + index, 18, 35, 29) if label == "elongated" else (10 + index, 11, 33 + index, 34)
            gray_level = 45 + index * 10
            ImageDraw.Draw(image).ellipse(bounds, fill=gray_level)
            image.save(target, quality=95)
            manifest_writer.writerow((image_id, relative.as_posix(), label, split))
            left, top, right, bottom = bounds
            aspect_ratio = (right - left) / (bottom - top)
            feature_writer.writerow((image_id, aspect_ratio, gray_level))

    with (output / "sampleSubmission.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("image", "elongated", "round"))
        for image_id, _, split in SAMPLES:
            if split == "kaggle_test":
                writer.writerow((f"{image_id}.jpg", 0.5, 0.5))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic pipeline fixtures.")
    parser.add_argument("output", type=Path)
    make_fixture(parser.parse_args().output)
