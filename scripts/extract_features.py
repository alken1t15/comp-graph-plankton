import argparse
from contextlib import ExitStack
import csv
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps


FEATURE_NAMES = (
    "foreground_fraction",
    "box_aspect_ratio",
    "foreground_mean",
    "foreground_std",
    "mean_neighbor_difference",
)


def read_gray(source) -> np.ndarray:
    with Image.open(source) as image:
        return np.asarray(ImageOps.grayscale(ImageOps.exif_transpose(image)), dtype=np.uint8)


def percentile_mask(gray: np.ndarray) -> np.ndarray:
    # Provisional threshold for dark objects on a bright background.
    return gray <= 0.8 * np.percentile(gray, 90)


def extract_features(source) -> list[float]:
    gray = read_gray(source)
    return measure_mask(gray, percentile_mask(gray))


def measure_mask(gray: np.ndarray, mask: np.ndarray) -> list[float]:
    gray = gray.astype(float)
    rows, columns = np.nonzero(mask)
    if not rows.size:
        return [0.0, float("nan"), float("nan"), float("nan"), float("nan")]

    height = rows.max() - rows.min() + 1
    width = columns.max() - columns.min() + 1
    pixels = gray[mask]
    horizontal = np.abs(np.diff(gray, axis=1))[mask[:, 1:] & mask[:, :-1]]
    vertical = np.abs(np.diff(gray, axis=0))[mask[1:, :] & mask[:-1, :]]
    differences = np.concatenate((horizontal, vertical))
    return [
        float(mask.mean()),
        float(max(width, height) / min(width, height)),
        float(pixels.mean() / 255),
        float(pixels.std() / 255),
        float(differences.mean() / 255) if differences.size else float("nan"),
    ]


def export_features(manifest: Path, raw: Path, output: Path, archives: Path | None = None) -> None:
    raw = raw.resolve()
    with manifest.open(newline="", encoding="utf-8-sig") as file:
        records = list(csv.DictReader(file))
    output.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        zip_sources = {
            split: stack.enter_context(ZipFile(archives / f"{split}.zip"))
            for split in ("train", "test")
        } if archives is not None else {}
        file = stack.enter_context(output.open("w", newline="", encoding="utf-8"))
        writer = csv.writer(file)
        writer.writerow(("image_id", *FEATURE_NAMES))
        for row in records:
            if zip_sources:
                split = "test" if row["split"] == "kaggle_test" else "train"
                with zip_sources[split].open(row["path"]) as source:
                    values = extract_features(source)
            else:
                source = (raw / row["path"]).resolve()
                if not source.is_relative_to(raw):
                    raise ValueError(f"{row['image_id']}: image path escapes the raw directory")
                values = extract_features(source)
            writer.writerow([row["image_id"], *("" if np.isnan(value) else value for value in values)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract initial shape and texture features.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--archives", type=Path, help="Read JPEGs directly from train.zip and test.zip")
    args = parser.parse_args()
    if args.manifest.resolve() == args.output.resolve():
        parser.error("Output must differ from the manifest")
    export_features(args.manifest, args.raw, args.output, args.archives)
