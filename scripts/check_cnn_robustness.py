import argparse
import csv
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from torch.nn import functional as F

from scripts.train_cnn import load_model, predict_views, prepare
from scripts.tune_cnn_inference import split_validation


def affine(images, matrix):
    theta = images.new_tensor(matrix).expand(len(images), -1, -1)
    grid = F.affine_grid(theta, images.shape, align_corners=False)
    return F.grid_sample(images, grid, align_corners=False)


@torch.inference_mode()
def evaluate(checkpoint, manifest, archive_path):
    model, classes = load_model(checkpoint)
    with manifest.open(newline="", encoding="utf-8-sig") as file:
        rows = [row for row in csv.DictReader(file) if row["split"] == "validation"]
    class_ids = {name: index for index, name in enumerate(classes)}
    labels = np.asarray([class_ids[row["label"]] for row in rows])
    _, score = split_validation(labels, seed=42)
    if not len(score):
        raise ValueError("Manifest must contain evaluation images")
    selected = [rows[index] for index in score]
    with ZipFile(archive_path) as archive:
        images, sizes = (torch.from_numpy(item).cuda() for item in prepare(archive, selected, model.input_size))
    targets = torch.tensor(labels[score], device="cuda")
    variants = {
        "clean": lambda image: image,
        "gamma_1_4": lambda image: image.pow(1.4),
        "stretch_x_1_25": lambda image: affine(image, [[0.8, 0, 0], [0, 1, 0]]),
        "shift_x_7_5pct": lambda image: affine(image, [[1, 0, -0.15], [0, 1, 0]]),
    }
    probabilities = {}
    for name, transform in variants.items():
        batches = []
        for batch, size in zip(images.split(128), sizes.split(128), strict=True):
            logits = predict_views(model, transform(batch.float() / 255), size, 8)
            batches.append(logits.softmax(dim=-1).mean(dim=0))
        probabilities[name] = torch.cat(batches)

    def losses(values):
        matching = values.gather(1, targets[:, None]).clamp_min(1e-15)
        return -matching.log().flatten().cpu().numpy()

    baseline = probabilities.pop("clean")
    clean_losses = losses(baseline)
    rng = np.random.default_rng(42)
    samples = rng.integers(len(score), size=(5000, len(score)), dtype=np.int32)
    alpha = 0.05 / len(probabilities)
    report = {}
    for name, values in probabilities.items():
        changed_losses = losses(values)
        differences = changed_losses - clean_losses
        interval = np.quantile(differences[samples].mean(axis=1), [alpha / 2, 1 - alpha / 2])
        report[name] = {
            "log_loss": float(changed_losses.mean()),
            "delta_log_loss": float(differences.mean()),
            "simultaneous_95_interval": interval.tolist(),
            "prediction_changed": (values.argmax(1) != baseline.argmax(1)).float().mean().item(),
        }
    return {"images": len(score), "views": 8, "clean_log_loss": float(clean_losses.mean()), "results": report}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Measure paired CNN sensitivity to three image perturbations.")
    for name in ("checkpoint", "manifest", "archive"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.checkpoint, args.manifest, args.archive), indent=2))
