import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path

import joblib
from sklearn.metrics import accuracy_score, f1_score, log_loss


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def evaluate(manifest: Path, features: Path, model_path: Path, expected_hash: str) -> dict:
    model_hash = sha256(model_path)
    if model_hash != expected_hash.lower():
        raise ValueError(f"Model SHA-256 differs from the frozen hash: {model_hash}")
    artifact = joblib.load(model_path)
    model = artifact["model"]
    names = artifact["features"]
    with manifest.open(newline="", encoding="utf-8-sig") as file:
        records = [row for row in csv.DictReader(file) if row["split"] == "holdout"]
    labels = {row["image_id"]: row["label"] for row in records}
    if not labels or len(labels) != len(records) or set(labels.values()) - set(model.classes_):
        raise ValueError("Holdout must have unique IDs and known labels")
    with features.open(newline="", encoding="utf-8-sig") as file:
        vectors = {}
        for row in csv.DictReader(file):
            image_id = row["image_id"]
            if image_id in labels:
                if image_id in vectors:
                    raise ValueError(f"Duplicate feature row: {image_id}")
                vectors[image_id] = [float(row[name]) if row[name] else float("nan") for name in names]
    if vectors.keys() != labels.keys():
        raise ValueError("Feature table is missing holdout images")

    image_ids = list(labels)
    actual = [labels[image_id] for image_id in image_ids]
    examples = [vectors[image_id] for image_id in image_ids]
    probabilities = model.predict_proba(examples)
    predicted = model.classes_[probabilities.argmax(axis=1)]
    return {
        "split": "holdout",
        "images": len(image_ids),
        "represented_classes": len(set(actual)),
        "model_classes": len(model.classes_),
        "model_sha256": model_hash,
        "manifest_sha256": sha256(manifest),
        "features_sha256": sha256(features),
        "log_loss": log_loss(actual, probabilities, labels=model.classes_),
        "accuracy": accuracy_score(actual, predicted),
        "macro_f1": f1_score(actual, predicted, labels=model.classes_, average="macro", zero_division=0),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a frozen, locally trusted model on holdout.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("features", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("model_sha256")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.resolve() in {path.resolve() for path in (args.manifest, args.features, args.model)}:
        parser.error("Output must differ from the input files")
    report = evaluate(args.manifest, args.features, args.model, args.model_sha256)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
