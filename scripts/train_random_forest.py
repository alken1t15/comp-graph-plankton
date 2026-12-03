import argparse
import csv
import json
from itertools import batched
from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import log_loss

from scripts.check_submission import read_table, validate_submission


def train_and_export(manifest: Path, features: Path, sample: Path, output: Path, seed: int) -> dict:
    header, competition_rows = read_table(sample)
    with manifest.open(newline="", encoding="utf-8-sig") as file:
        records = list(csv.DictReader(file))
    with features.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        names = (reader.fieldnames or [])[1:]
        if not names or reader.fieldnames[0] != "image_id" or len(set(names)) != len(names):
            raise ValueError("Expected image_id followed by unique named features")
        vectors = {}
        for row in reader:
            image_id = row["image_id"]
            if not image_id or image_id in vectors:
                raise ValueError(f"Missing or duplicate feature ID: {image_id!r}")
            vectors[image_id] = [float(row[name]) if row[name] else float("nan") for name in names]

    identifiers = [row["image_id"] for row in records]
    if len(set(identifiers)) != len(records) or set(identifiers) != vectors.keys():
        raise ValueError("Manifest and feature IDs must match uniquely")
    train = [row for row in records if row["split"] == "train"]
    validation = [row for row in records if row["split"] == "validation"]
    labels = [row["label"] for row in train]
    if set(labels) != set(header[1:]) or not validation:
        raise ValueError("Training must cover every class and validation must be nonempty")

    model = RandomForestClassifier(n_estimators=100, max_leaf_nodes=1024, random_state=seed)
    model.fit([vectors[row["image_id"]] for row in train], labels)
    validation_probabilities = model.predict_proba([vectors[row["image_id"]] for row in validation])
    score = log_loss(
        [row["label"] for row in validation],
        validation_probabilities,
        labels=model.classes_,
    )

    test = [row for row in records if row["split"] == "kaggle_test"]
    file_names = [Path(row["path"]).name for row in test]
    if len(file_names) != len(competition_rows) or set(file_names) != competition_rows.keys():
        raise ValueError("Competition images must match the sample")
    ids_by_image = dict(zip(file_names, (row["image_id"] for row in test), strict=True))
    class_indices = {label: index for index, label in enumerate(model.classes_)}
    output.mkdir(parents=True, exist_ok=True)
    submission = output / "submission.csv"
    with submission.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        for images in batched(competition_rows, 1024):
            probability_rows = model.predict_proba([vectors[ids_by_image[image]] for image in images])
            for image, probabilities in zip(images, probability_rows, strict=True):
                writer.writerow([image, *(probabilities[class_indices[label]] for label in header[1:])])
    count = validate_submission(sample, submission)
    joblib.dump({"model": model, "features": names, "seed": seed}, output / "random_forest.joblib")
    report = {
        "seed": seed,
        "n_estimators": model.n_estimators,
        "max_leaf_nodes": model.max_leaf_nodes,
        "train_images": len(train),
        "validation_log_loss": score,
        "submission_images": count,
    }
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fit a random forest and export competition probabilities.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("features", type=Path)
    parser.add_argument("sample", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    outputs = {(args.output / name).resolve() for name in ("submission.csv", "metrics.json", "random_forest.joblib")}
    if outputs & {path.resolve() for path in (args.manifest, args.features, args.sample)}:
        parser.error("Output files must differ from the input files")
    print(json.dumps(train_and_export(args.manifest, args.features, args.sample, args.output, args.seed), indent=2))
