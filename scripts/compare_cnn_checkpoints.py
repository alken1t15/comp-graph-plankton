import argparse
import csv
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.optimize import minimize_scalar
import torch

from scripts.cnn_onnx import average_probabilities
from scripts.train_cnn import load_model, predict_views, prepare
from scripts.tune_cnn_inference import split_validation


def logits_for(model, views, train_zip, rows):
    with ZipFile(train_zip) as archive:
        images, sizes = (torch.from_numpy(array).cuda() for array in prepare(archive, rows, model.input_size))
    batches = [
        predict_views(model, image.float() / 255, size, views).cpu().numpy()
        for image, size in zip(images.split(128), sizes.split(128), strict=True)
    ]
    return np.concatenate(batches, axis=1)


def compare(manifest, train_zip, original, candidate, original_temperature, original_views, *,
            original_blend=None, original_blend_temperature=1.0, original_blend_weight=0.0):
    if not math.isfinite(original_temperature) or original_temperature <= 0:
        raise ValueError("Original temperature must be positive and finite")
    if not 0 <= original_blend_weight <= 1 or bool(original_blend) != (original_blend_weight > 0):
        raise ValueError("Supply both an original blend checkpoint and a weight in (0, 1]")
    if not math.isfinite(original_blend_temperature) or original_blend_temperature <= 0:
        raise ValueError("Original blend temperature must be positive and finite")
    with manifest.open(newline="", encoding="utf-8-sig") as file:
        rows = [row for row in csv.DictReader(file) if row["split"] == "validation"]
    if not rows:
        raise ValueError("Manifest has no validation images")
    baseline, classes = load_model(original)
    updated, updated_classes = load_model(candidate)
    if classes != updated_classes:
        raise ValueError("Checkpoints must use the same class order")
    class_ids = {name: index for index, name in enumerate(classes)}
    labels = np.array([class_ids[row["label"]] for row in rows])
    tune, score = split_validation(labels, seed=42)
    if not len(tune) or not len(score):
        raise ValueError("Validation needs disjoint calibration and evaluation samples")
    indices = np.arange(len(labels))

    def loss(probabilities, subset):
        return float(-np.log(probabilities[indices[subset], labels[subset]].clip(1e-15, 1)).mean())

    baseline_probs = average_probabilities(logits_for(baseline, original_views, train_zip, rows), original_temperature)
    if original_blend:
        second, second_classes = load_model(original_blend)
        if second_classes != classes:
            raise ValueError("Checkpoints must use the same class order")
        second_probs = average_probabilities(logits_for(second, original_views, train_zip, rows), original_blend_temperature)
        baseline_probs = (1 - original_blend_weight) * baseline_probs + original_blend_weight * second_probs
    all_logits = logits_for(updated, 32, train_zip, rows)
    tuning_labels = labels[tune]

    results = {}
    for views in (8, 16, 24, 32):
        logits = all_logits[:views]
        tuning_logits = logits[:, tune]

        def temperature_loss(value):
            probabilities = average_probabilities(tuning_logits, value)
            matching = probabilities[np.arange(len(tune)), tuning_labels]
            return float(-np.log(matching.clip(1e-15, 1)).mean())

        fit = minimize_scalar(temperature_loss, bounds=(0.5, 2.0), method="bounded")
        if not fit.success:
            raise RuntimeError("Temperature fitting failed")
        updated_probs = average_probabilities(logits, fit.x)

        def mixture(weight):
            return (1 - weight) * baseline_probs + weight * updated_probs

        blend = minimize_scalar(lambda weight: loss(mixture(weight), tune), bounds=(0.0, 1.0), method="bounded")
        if not blend.success:
            raise RuntimeError("Blend fitting failed")
        weight = min((0.0, blend.x, 1.0), key=lambda value: loss(mixture(value), tune))
        results[views] = {
            "candidate_log_loss": loss(updated_probs, score),
            "candidate_temperature": float(fit.x),
            "candidate_tuning_log_loss": loss(updated_probs, tune),
            "blend_log_loss": loss(mixture(weight), score),
            "blend_candidate_weight": float(weight),
            "blend_tuning_log_loss": loss(mixture(weight), tune),
        }
    return {
        "evaluation_images": len(score),
        "original_views": original_views,
        "original_temperature": original_temperature,
        "original_log_loss": loss(baseline_probs, score),
        "original_tuning_log_loss": loss(baseline_probs, tune),
        "results": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare two CNN checkpoints on disjoint calibration and evaluation samples.")
    for name in ("manifest", "train_zip", "original", "candidate"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--original-temperature", type=float, default=0.9570921142902248)
    parser.add_argument("--original-views", type=int, choices=(8, 16, 24, 32), default=8)
    parser.add_argument("--original-blend", type=Path)
    parser.add_argument("--original-blend-temperature", type=float, default=1.0)
    parser.add_argument("--original-blend-weight", type=float, default=0.0)
    args = parser.parse_args()
    print(json.dumps(compare(args.manifest, args.train_zip, args.original, args.candidate,
                             args.original_temperature, args.original_views, original_blend=args.original_blend,
                             original_blend_temperature=args.original_blend_temperature,
                             original_blend_weight=args.original_blend_weight), indent=2))
