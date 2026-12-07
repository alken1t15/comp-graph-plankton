import argparse
import csv
from hashlib import file_digest
from itertools import batched
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from scripts.cnn_image import VIEW_COUNTS, prepare_image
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
                    prepared.append(prepare_image(image, model.input_size))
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


def evaluate_checkpoint(model_path, manifest, train_zip, split, views, temperature, *,
                        blend_checkpoint=None, blend_views=8, blend_temperature=1.0, blend_weight=0.0,
                        skip_view_group=None):
    import torch

    from scripts.cnn_onnx import average_probabilities
    from scripts.train_cnn import load_model, predict_views, prepare

    if any(not np.isfinite(value) or value <= 0 for value in (temperature, blend_temperature)):
        raise ValueError("Temperatures must be positive and finite")
    if skip_view_group is not None and (views < 16 or not 0 <= skip_view_group < views // 8):
        raise ValueError("Skipping a group requires at least two groups of eight views")
    if not 0 <= blend_weight <= 1 or bool(blend_checkpoint) != (blend_weight > 0):
        raise ValueError("Supply both a blend checkpoint and a weight in (0, 1]")
    model, classes = load_model(model_path)
    if blend_checkpoint:
        second, second_classes = load_model(blend_checkpoint)
        if second_classes != classes:
            raise ValueError("Blend checkpoints must have the same class order")
    class_ids = {name: index for index, name in enumerate(classes)}
    with manifest.open(newline="", encoding="utf-8-sig") as file:
        rows = [row for row in csv.DictReader(file) if row["split"] == split]
    if not rows:
        raise ValueError(f"No images in split {split}")
    losses, hits = [], []
    with ZipFile(train_zip) as archive:
        for batch in batched(rows, 128):
            images, sizes = (torch.from_numpy(item).cuda() for item in prepare(archive, batch, model.input_size))
            logits = predict_views(model, images.float() / 255, sizes, views,
                                   skip_view_group=skip_view_group).cpu().numpy()
            probabilities = average_probabilities(logits, temperature)
            if blend_checkpoint:
                blend_images = images
                if second.input_size != model.input_size:
                    blend_images = torch.from_numpy(prepare(archive, batch, second.input_size)[0]).cuda()
                second_logits = predict_views(second, blend_images.float() / 255, sizes, blend_views).cpu().numpy()
                probabilities = (1 - blend_weight) * probabilities + blend_weight * average_probabilities(
                    second_logits, blend_temperature
                )
            labels = np.asarray([class_ids[row["label"]] for row in batch])
            losses.extend(-np.log(probabilities[np.arange(len(batch)), labels].clip(1e-15, 1)))
            hits.extend(probabilities.argmax(axis=1) == labels)
    with model_path.open("rb") as file:
        digest = file_digest(file, "sha256").hexdigest()
    result = {
        "split": split, "images": len(rows), "checkpoint_sha256": digest,
        "views": views, "temperature": temperature, "input_size": model.input_size,
        "log_loss": float(np.mean(losses)), "accuracy": float(np.mean(hits)),
    }
    if blend_checkpoint:
        with blend_checkpoint.open("rb") as file:
            result["blend"] = {
                "checkpoint_sha256": file_digest(file, "sha256").hexdigest(),
                "input_size": second.input_size, "weight": blend_weight,
                "views": blend_views, "temperature": blend_temperature,
            }
    if skip_view_group is not None:
        result["skip_view_group"] = skip_view_group
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a CNN without training or updating it.")
    for name in ("model", "manifest", "train_zip"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--split", choices=("validation", "holdout"), default="validation")
    parser.add_argument("--views", type=int, choices=VIEW_COUNTS, default=4,
                        help="Number of transformations when evaluating a .pt checkpoint")
    parser.add_argument("--skip-view-group", type=int, help="Omit one group of eight views by its zero-based index")
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="Temperature when evaluating a .pt checkpoint")
    parser.add_argument("--blend-checkpoint", type=Path)
    parser.add_argument("--blend-views", type=int, choices=VIEW_COUNTS, default=8)
    parser.add_argument("--blend-temperature", type=float, default=1.0)
    parser.add_argument("--blend-weight", type=float, default=0.0)
    args = parser.parse_args()
    if args.model.suffix == ".pt":
        result = evaluate_checkpoint(args.model, args.manifest, args.train_zip, args.split,
                                     args.views, args.temperature, blend_checkpoint=args.blend_checkpoint,
                                     blend_views=args.blend_views, blend_temperature=args.blend_temperature,
                                     blend_weight=args.blend_weight, skip_view_group=args.skip_view_group)
    else:
        if args.blend_checkpoint or args.blend_weight:
            parser.error("Blend evaluation requires PyTorch checkpoints")
        if args.skip_view_group is not None:
            parser.error("Skipping a view group requires a PyTorch checkpoint")
        result = evaluate(args.model, args.manifest, args.train_zip, args.split)
    print(json.dumps(result, indent=2))
