import argparse
import csv
from hashlib import file_digest
from itertools import batched
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from scripts.cnn_image import prepare_image
from scripts.cnn_onnx import OnnxPlankton


def evaluate(model_path: Path, manifest: Path, train_zip: Path, split: str) -> dict:
    with model_path.open("rb") as file:
        digest = file_digest(file, "sha256").hexdigest()
    model = OnnxPlankton(model_path)
    class_ids = {name: index for index, name in enumerate(model.classes)}
    with manifest.open(newline="", encoding="utf-8-sig") as file:
        rows = [row for row in csv.DictReader(file) if row["split"] == split]
    if not rows:
        raise ValueError(f"No images in split {split}")
    losses, hits = [], []
    with ZipFile(train_zip) as archive:
        for group in batched(rows, 32):
            prepared = []
            for row in group:
                with archive.open(row["path"]) as contents, Image.open(contents) as image:
                    prepared.append(prepare_image(image))
            images, dimensions = (np.stack(items) for items in zip(*prepared))
            probabilities = model.predict_arrays(images, dimensions)
            labels = np.asarray([class_ids[row["label"]] for row in group])
            matching = probabilities[np.arange(len(group)), labels]
            losses.extend(-np.log(np.clip(matching, 1e-15, 1)))
            hits.extend(probabilities.argmax(axis=1) == labels)
    return {
        "split": split, "images": len(rows), "onnx_sha256": digest,
        "log_loss": float(np.mean(losses)), "accuracy": float(np.mean(hits)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate the exported CNN, without training or updating it.")
    for name in ("model", "manifest", "train_zip"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--split", choices=("validation", "holdout"), default="validation")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.model, args.manifest, args.train_zip, args.split), indent=2))
