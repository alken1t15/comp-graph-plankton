import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold

from scripts.compact_forest import CompactForest
from scripts.diagnose_model import load_inputs, measure
from scripts.extract_features import FEATURE_NAMES


WEIGHTS = (0.0, 0.001, 0.003, 0.01, 0.03, 0.05, 0.1, 0.15, 0.2, 0.3)


def frequencies(labels, classes):
    counts = np.bincount(np.searchsorted(classes, labels), minlength=len(classes))
    return counts / counts.sum()


def summarize(labels, probabilities, classes):
    return measure(labels, classes[probabilities.argmax(axis=1)], probabilities, classes)


def run(manifest: Path, features: Path, source: Path, compact: Path, output: Path) -> dict:
    destination = output / "random_forest_smoothed.npz"
    if destination.resolve() in {compact.resolve(), source.resolve()}:
        raise ValueError("Candidate destination must differ from the input models")
    artifact = joblib.load(source)
    model = artifact["model"]
    classes = model.classes_
    if artifact["features"] != list(FEATURE_NAMES):
        raise ValueError("Unexpected feature schema")
    matrix, labels, splits, groups = load_inputs(manifest, features)
    train = splits == "train"
    validation = splits == "validation"
    x, y = matrix[train], labels[train]
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    fit, tune = next(folds.split(x, y, groups[train]))
    tuning_model = clone(model).fit(x[fit], y[fit])
    if not np.array_equal(tuning_model.classes_, classes):
        raise ValueError("Tuning fold does not cover every class")
    tune_base = tuning_model.predict_proba(x[tune])
    tune_prior = frequencies(y[fit], classes)
    tuning = {
        weight: summarize(y[tune], (1-weight)*tune_base + weight*tune_prior, classes)["log_loss"]
        for weight in WEIGHTS
    }
    weight = min(tuning, key=tuning.get)
    prior = frequencies(y, classes)
    base = model.predict_proba(matrix[validation])
    compact_model = CompactForest(compact)
    if (
        compact_model.prior is not None
        or not np.array_equal(compact_model.classes_, classes)
        or not np.array_equal(compact_model.predict_proba(matrix[validation]), base)
    ):
        raise ValueError("Compact and original model probabilities differ on validation")
    smoothed = (1-weight)*base + weight*prior
    truth = labels[validation]
    original_metrics = summarize(truth, base, classes)
    candidate_metrics = summarize(truth, smoothed, classes)
    improved = weight > 0 and candidate_metrics["log_loss"] < original_metrics["log_loss"]
    report = {
        "weight": weight,
        "tuning_images": len(tune),
        "tuning_log_loss": tuning,
        "validation_images": int(validation.sum()),
        "baseline": original_metrics,
        "candidate": candidate_metrics,
        "candidate_model": str(destination) if improved else None,
    }
    output.mkdir(parents=True, exist_ok=True)
    if improved:
        with np.load(compact, allow_pickle=False) as data, destination.open("wb") as file:
            np.savez(file, **{name: data[name] for name in data.files}, prior=prior, prior_weight=weight)
    (output / "smoothing.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tune class-prior smoothing on one train fold.")
    for name in ("manifest", "features", "source", "compact", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.manifest, args.features, args.source, args.compact, args.output), indent=2))
