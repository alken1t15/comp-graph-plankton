import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

from scripts.check_submission import read_table, validate_submission


def run_baseline(manifest: Path, sample: Path, output: Path) -> dict:
    header, image_rows = read_table(sample)
    classes = header[1:]
    with manifest.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))

    counts = Counter(row["label"] for row in rows if row["split"] == "train")
    if set(counts) != set(classes):
        raise ValueError("Training labels must cover the submission classes")
    total = sum(counts.values())
    probabilities = {label: counts[label] / total for label in classes}

    validation_labels = [row["label"] for row in rows if row["split"] == "validation"]
    if not validation_labels or set(validation_labels) - probabilities.keys():
        raise ValueError("Validation must have known class labels")
    validation_loss = -math.fsum(
        math.log(probabilities[label]) for label in validation_labels
    ) / len(validation_labels)

    competition_images = [
        Path(row["path"]).name for row in rows if row["split"] == "kaggle_test"
    ]
    if len(competition_images) != len(image_rows) or set(competition_images) != image_rows.keys():
        raise ValueError("Competition images must match the sample")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        for image in image_rows:
            writer.writerow([image, *(probabilities[label] for label in classes)])
    return {
        "train_images": total,
        "validation_log_loss": validation_loss,
        "submission_images": validate_submission(sample, output),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the class-frequency baseline.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("sample", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.resolve() in {args.sample.resolve(), args.manifest.resolve()}:
        parser.error("Output must differ from the input files")
    print(json.dumps(run_baseline(args.manifest, args.sample, args.output), indent=2))
