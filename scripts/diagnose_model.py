import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold

from scripts.extract_features import FEATURE_NAMES


FEATURE_GROUPS = {
    "shape": FEATURE_NAMES[:2],
    "intensity_texture": FEATURE_NAMES[2:],
    "all": FEATURE_NAMES,
}


def load_inputs(manifest: Path, features: Path, selected_splits=("train", "validation")):
    with manifest.open(newline="", encoding="utf-8-sig") as file:
        labels = {
            row["image_id"]: (row["split"], row["label"])
            for row in csv.DictReader(file)
            if row["split"] in selected_splits
        }
    with features.open(newline="", encoding="utf-8-sig") as file:
        pairs = [
            (row["image_id"], tuple(row[name] for name in FEATURE_NAMES))
            for row in csv.DictReader(file)
            if row["image_id"] in labels
        ]
    if len(pairs) != len(labels) or {key for key, _ in pairs} != labels.keys():
        raise ValueError("Missing or repeated feature rows for selected splits")
    groups = {}
    group_ids = [groups.setdefault(values, len(groups)) for _, values in pairs]
    matrix = np.asarray([[float(value) if value else np.nan for value in values] for _, values in pairs])
    return (
        matrix,
        np.asarray([labels[key][1] for key, _ in pairs]),
        np.asarray([labels[key][0] for key, _ in pairs]),
        np.asarray(group_ids),
    )


def measure(truth, predicted, probabilities, classes) -> dict:
    return {
        "log_loss": log_loss(truth, probabilities, labels=classes),
        "accuracy": accuracy_score(truth, predicted),
        "macro_f1": f1_score(truth, predicted, labels=classes, average="macro", zero_division=0),
    }


def run(manifest: Path, features: Path, model_path: Path, output: Path, seed: int) -> dict:
    artifact = joblib.load(model_path)
    if artifact["features"] != list(FEATURE_NAMES):
        raise ValueError("Saved model uses a different feature schema")
    model = artifact["model"]
    matrix, labels, splits, groups = load_inputs(manifest, features)
    train = splits == "train"
    validation = splits == "validation"
    x, y = matrix[train], labels[train]
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    fit, evaluate = next(folds.split(x, y, groups[train]))
    if set(y[fit]) != set(model.classes_):
        raise ValueError("Exploratory training fold does not cover all classes")

    ablation = {}
    for name, features_in_group in FEATURE_GROUPS.items():
        columns = [FEATURE_NAMES.index(feature) for feature in features_in_group]
        candidate = clone(model).fit(x[fit][:, columns], y[fit])
        examples = x[evaluate][:, columns]
        ablation[name] = measure(
            y[evaluate], candidate.predict(examples), candidate.predict_proba(examples), candidate.classes_
        )

    predicted = model.predict(matrix[validation])
    actual = labels[validation]
    counts = Counter(actual)
    errors = Counter((truth, guess) for truth, guess in zip(actual, predicted, strict=True) if truth != guess)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "confusions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("true_class", "predicted_class", "count", "true_class_count", "share_of_true_class"))
        for (truth, guess), count in sorted(errors.items(), key=lambda entry: (-entry[1], entry[0])):
            writer.writerow((truth, guess, count, counts[truth], count / counts[truth]))

    report = {
        "ablation_split": "first stratified group fold within train",
        "seed": seed,
        "fit_images": len(fit),
        "evaluation_images": len(evaluate),
        "ablation": ablation,
        "confusions_split": "validation on the saved model",
        "validation_images": int(validation.sum()),
        "validation_errors": int((predicted != actual).sum()),
    }
    (output / "diagnostics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare feature groups and rank model confusions.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("features", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(run(args.manifest, args.features, args.model, args.output, args.seed), indent=2))
