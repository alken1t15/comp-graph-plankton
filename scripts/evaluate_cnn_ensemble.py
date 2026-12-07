import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from scripts.cnn_image import VIEW_COUNTS
from scripts.cnn_onnx import average_probabilities
from scripts.compare_cnn_checkpoints import logits_for
from scripts.train_cnn import load_model
from scripts.tune_cnn_inference import split_validation


def select_view_logits(logits, views, skip_group):
    selected = logits[:views]
    if skip_group is None:
        return selected
    if views < 16 or not 0 <= skip_group < views // 8:
        raise ValueError("Skipping a group requires at least two groups of eight views")
    start = skip_group * 8
    return np.concatenate((selected[:start], selected[start + 8:]), axis=0)


def evaluate(manifest, train_zip, components, candidates=(), *, try_skipping_groups=False):
    with manifest.open(newline="", encoding="utf-8-sig") as file:
        records = list(csv.DictReader(file))
    rows = [row for row in records if row["split"] == "validation"]
    if not rows:
        raise ValueError("Manifest has no validation images")
    weights = np.array([item["weight"] for item in components], dtype=np.float64)
    if not len(weights) or not np.isfinite(weights).all() or np.any(weights < 0) or not np.isclose(weights.sum(), 1):
        raise ValueError("Ensemble weights must be non-negative and sum to 1")
    baseline = None
    classes = None
    candidate_paths = {candidate.resolve() for candidate in candidates}
    reusable_logits = {}
    for item in components:
        if item["views"] not in VIEW_COUNTS:
            raise ValueError("Invalid ensemble view count")
        if not np.isfinite(item["temperature"]) or item["temperature"] <= 0:
            raise ValueError("Ensemble temperatures must be positive and finite")
        checkpoint = Path(item["checkpoint"])
        model, names = load_model(checkpoint)
        if classes is not None and names != classes:
            raise ValueError("Checkpoints must use the same class order")
        classes = names
        if checkpoint.resolve() in candidate_paths:
            logits = logits_for(model, VIEW_COUNTS[-1], train_zip, rows)
            reusable_logits[checkpoint.resolve()] = logits
        else:
            logits = logits_for(model, item["views"], train_zip, rows)
        view_logits = select_view_logits(logits, item["views"], item.get("skip_view_group"))
        probabilities = average_probabilities(view_logits, item["temperature"])
        if baseline is None:
            baseline = np.zeros_like(probabilities, dtype=np.float64)
        baseline += item["weight"] * probabilities
    class_ids = {name: index for index, name in enumerate(classes)}
    labels = np.array([class_ids[row["label"]] for row in rows])
    frequencies = np.bincount([class_ids[row["label"]] for row in records if row["split"] == "train"],
                              minlength=len(classes))
    tune, score = split_validation(labels, seed=42)
    if not len(tune) or not len(score):
        raise ValueError("Validation needs disjoint tuning and evaluation samples")
    matching = baseline[np.arange(len(labels)), labels]

    def losses(values):
        return -np.log(np.clip(values, 1e-15, 1))

    base_losses = losses(matching[score])
    class_counts = np.bincount(labels[score], minlength=len(classes))
    class_losses = np.bincount(labels[score], weights=base_losses, minlength=len(classes))
    represented = np.flatnonzero(class_counts)
    hardest = represented[np.argsort(class_losses[represented])[-5:][::-1]]
    rare = np.zeros(len(score), dtype=bool)
    if frequencies.any():
        rare = frequencies[labels[score]] <= np.median(frequencies[frequencies > 0])
    result = {
        "tuning_images": len(tune), "evaluation_images": len(score),
        "baseline_log_loss": float(base_losses.mean()),
        "baseline_accuracy": float(np.mean(baseline[score].argmax(axis=1) == labels[score])),
        "largest_loss_contributions": [
            {"class": classes[index], "images": int(class_counts[index]),
             "mean_class_loss": float(class_losses[index] / class_counts[index]),
             "share_of_total_loss": float(class_losses[index] / base_losses.sum())}
            for index in hardest
        ],
    }
    if rare.any():
        result["rare_classes"] = {
            "images": int(rare.sum()),
            "baseline_log_loss": float(base_losses[rare].mean()),
        }
    if not candidates:
        return result

    def candidate_options(candidate):
        logits = reusable_logits.get(candidate.resolve())
        if logits is None:
            model, names = load_model(candidate)
            if names != classes:
                raise ValueError("Candidate must use the same class order")
            logits = logits_for(model, VIEW_COUNTS[-1], train_zip, rows)
        configurations = [(views, None) for views in VIEW_COUNTS[1:]]
        if try_skipping_groups:
            configurations.extend((64, group) for group in range(8))
        for views, skip_group in configurations:
            view_logits = select_view_logits(logits, views, skip_group)
            tuning = view_logits[:, tune]

            def temperature_loss(temperature):
                probs = average_probabilities(tuning, temperature)
                return losses(probs[np.arange(len(tune)), labels[tune]]).mean()

            calibration = minimize_scalar(temperature_loss, bounds=(0.5, 2), method="bounded")
            if not calibration.success:
                raise RuntimeError("Temperature fitting failed")
            probs = average_probabilities(view_logits, calibration.x)
            candidate_matching = probs[np.arange(len(labels)), labels]

            def mixed(weight):
                return (1 - weight) * matching + weight * candidate_matching

            def tuning_loss(weight):
                return losses(mixed(weight)[tune]).mean()

            blend = minimize_scalar(tuning_loss, bounds=(0, 1), method="bounded")
            if not blend.success:
                raise RuntimeError("Weight fitting failed")
            weight = min((0.0, float(blend.x), 1.0), key=tuning_loss)
            yield (tuning_loss(weight), views, skip_group, float(calibration.x), weight, mixed(weight), probs[score])

    options = []
    for candidate in candidates:
        options.append((*min(candidate_options(candidate), key=lambda option: option[0]), candidate))
    tuning_loss, views, skip_group, temperature, weight, mixed_matching, candidate_probs, candidate = min(
        options, key=lambda option: option[0]
    )
    candidate_losses = losses(mixed_matching[score])
    predictions = (1 - weight) * baseline[score] + weight * candidate_probs
    gains = base_losses - candidate_losses
    class_gains = np.bincount(labels[score], weights=gains, minlength=len(classes))
    for row, index in zip(result["largest_loss_contributions"], hardest, strict=True):
        row["mean_gain"] = float(class_gains[index] / class_counts[index])
    rng = np.random.default_rng(42)
    sampled = rng.integers(len(score), size=(2000, len(score)))
    result.update(
        checkpoint=str(candidate), views=views, temperature=temperature, weight=weight,
        skip_view_group=skip_group,
        tuning_log_loss=float(tuning_loss),
        ensemble_log_loss=float(candidate_losses.mean()),
        ensemble_accuracy=float(np.mean(predictions.argmax(axis=1) == labels[score])),
        improved_images=int(np.count_nonzero(gains > 0)),
        gain=float(gains.mean()),
        gain_interval_95=np.quantile(gains[sampled].mean(axis=1), [0.025, 0.975]).tolist(),
    )
    if rare.any():
        result["rare_classes"]["ensemble_log_loss"] = float(candidate_losses[rare].mean())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare a calibrated CNN addition with a fixed ensemble.")
    for name in ("manifest", "train_zip", "ensemble"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--candidate", type=Path, action="append", default=[])
    parser.add_argument("--try-skipping-groups", action="store_true")
    args = parser.parse_args()
    components = json.loads(args.ensemble.read_text(encoding="utf-8-sig"))
    print(json.dumps(evaluate(args.manifest, args.train_zip, components, args.candidate,
                              try_skipping_groups=args.try_skipping_groups), indent=2))
