import argparse
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import joblib
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from scripts.extract_features import FEATURE_NAMES, measure_mask, percentile_mask, read_gray


def downsample(image: Image.Image) -> Image.Image:
    reduced = tuple(max(1, size // 2) for size in image.size)
    return image.resize(reduced, Image.Resampling.BOX).resize(image.size, Image.Resampling.BILINEAR)


def recompress(image: Image.Image) -> Image.Image:
    with BytesIO() as buffer:
        image.save(buffer, format="JPEG", quality=20)
        buffer.seek(0)
        with Image.open(buffer) as compressed:
            return compressed.copy()


TRANSFORMS = {
    "rotation_90": lambda image: image.transpose(Image.Transpose.ROTATE_90),
    "horizontal_flip": ImageOps.mirror,
    "brightness_80pct": lambda image: ImageEnhance.Brightness(image).enhance(0.8),
    "gaussian_blur_1px": lambda image: image.filter(ImageFilter.GaussianBlur(radius=1)),
    "downsample_half": downsample,
    "jpeg_quality_20": recompress,
    "white_padding_4px": lambda image: ImageOps.expand(image, border=4, fill=255),
}


def compare(model, clean: np.ndarray, transformed: np.ndarray, labels: np.ndarray, groups: np.ndarray, seed: int) -> dict:
    columns = np.searchsorted(model.classes_, labels)
    index = np.arange(len(labels))
    epsilon = np.finfo(float).eps
    clean_losses = -np.log(np.clip(clean[index, columns], epsilon, 1))
    transformed_losses = -np.log(np.clip(transformed[index, columns], epsilon, 1))
    differences = transformed_losses - clean_losses
    sums = np.bincount(groups, weights=differences)
    counts = np.bincount(groups)
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(1000):
        sampled = rng.integers(len(sums), size=len(sums))
        means.append(sums[sampled].sum() / counts[sampled].sum())
    return {
        "clean_log_loss": float(clean_losses.mean()),
        "transformed_log_loss": float(transformed_losses.mean()),
        "delta_log_loss": float(differences.mean()),
        "bootstrap_95pct": np.quantile(means, [0.025, 0.975]).tolist(),
        "max_probability_delta": float(np.max(np.abs(transformed - clean))),
        "top_class_change_rate": float(np.mean(transformed.argmax(axis=1) != clean.argmax(axis=1))),
    }


def run(manifest: Path, train_zip: Path, model_path: Path, output: Path, seed: int) -> dict:
    artifact = joblib.load(model_path)
    if artifact["features"] != list(FEATURE_NAMES):
        raise ValueError("Saved model uses a different feature schema")
    model = artifact["model"]
    with manifest.open(newline="", encoding="utf-8-sig") as file:
        records = [row for row in csv.DictReader(file) if row["split"] == "validation"]
    labels = np.asarray([row["label"] for row in records])
    if not len(labels) or set(labels) - set(model.classes_):
        raise ValueError("Validation must have known class labels")
    matrices = {name: [] for name in ("clean", *TRANSFORMS)}
    groups = {}
    group_ids = []
    with ZipFile(train_zip) as archive:
        for record in records:
            with archive.open(record["path"]) as source:
                gray = read_gray(source)
            image = Image.fromarray(gray)
            key = sha256(repr(gray.shape).encode("ascii") + gray.tobytes()).digest()
            group_ids.append(groups.setdefault(key, len(groups)))
            matrices["clean"].append(measure_mask(gray, percentile_mask(gray)))
            for name, transform in TRANSFORMS.items():
                changed = np.asarray(transform(image))
                matrices[name].append(measure_mask(changed, percentile_mask(changed)))

    clean = model.predict_proba(matrices.pop("clean"))
    groups_array = np.asarray(group_ids)
    report = {
        "split": "validation",
        "images": len(records),
        "groups": len(groups),
        "seed": seed,
        "transforms": {
            name: compare(model, clean, model.predict_proba(values), labels, groups_array, seed)
            for name, values in matrices.items()
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Measure effects of controlled image transformations on validation.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("train_zip", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(run(args.manifest, args.train_zip, args.model, args.output, args.seed), indent=2))
