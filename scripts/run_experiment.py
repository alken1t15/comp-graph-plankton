import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import random

from PIL import Image, ImageOps

from scripts.check_submission import read_table
from scripts.extract_features import export_features
from scripts.prior_baseline import run_baseline
from scripts.train_random_forest import train_and_export


def image_files(root: Path):
    return sorted(path for path in root.rglob("*") if path.suffix.lower() in {".jpg", ".jpeg"} and path.is_file())


def build_manifest(raw: Path, sample: Path, manifest: Path, seed: int) -> dict:
    header, competition = read_table(sample)
    groups = {}
    for path in image_files(raw / "train"):
        label = path.parent.name
        with Image.open(path) as image:
            gray = ImageOps.grayscale(ImageOps.exif_transpose(image))
            digest = sha256(repr(gray.size).encode("ascii") + gray.tobytes()).digest()
        groups.setdefault(digest, []).append((path, label))

    by_label = defaultdict(list)
    conflicts = 0
    for group in groups.values():
        labels = {label for _, label in group}
        if len(labels) != 1:
            conflicts += len(group)
            continue
        by_label[group[0][1]].append(group)
    if set(by_label) != set(header[1:]):
        raise ValueError("Training folders after duplicate checks must match the sample classes")

    generator = random.Random(seed)
    rows = []
    counts = defaultdict(int)
    for label, class_groups in sorted(by_label.items()):
        generator.shuffle(class_groups)
        reserve = min(max(1, round(0.15 * len(class_groups))), (len(class_groups) - 1) // 2)
        for index, group in enumerate(class_groups):
            split = "holdout" if index < reserve else "validation" if index < 2 * reserve else "train"
            for path, _ in group:
                relative = path.relative_to(raw).as_posix()
                rows.append((relative, relative, label, split))
                counts[split] += 1
    if not counts["validation"] or not counts["holdout"]:
        raise ValueError("Not enough distinct labelled groups for validation and holdout")

    test = {}
    for path in image_files(raw / "test"):
        if path.name in test:
            raise ValueError(f"Duplicate competition filename: {path.name}")
        test[path.name] = path
    if test.keys() != competition.keys():
        raise ValueError("Test filenames must match the sample CSV")
    for name in competition:
        relative = test[name].relative_to(raw).as_posix()
        rows.append((relative, relative, "", "kaggle_test"))
    counts["kaggle_test"] = len(test)

    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("image_id", "path", "label", "split"))
        writer.writerows(rows)
    return {
        "seed": seed,
        "split_counts": dict(counts),
        "duplicate_groups": sum(len(group) > 1 for group in groups.values()),
        "conflicting_images_excluded": conflicts,
        "classes_without_eval_groups": sorted(label for label, values in by_label.items() if len(values) < 3),
    }


def run(raw: Path, sample: Path, output: Path, seed: int, archives: Path | None = None) -> dict:
    manifest = output / "manifest.csv"
    features = output / "features.csv"
    reserved = (manifest, features, output / "comparison.json", output / "prior/submission.csv", output / "forest/submission.csv")
    raw = raw.resolve()
    if any(path.resolve().is_relative_to(raw) or path.resolve() == sample.resolve() for path in reserved):
        raise ValueError("Output must be separate from the source images and sample")
    audit = build_manifest(raw, sample, manifest, seed)
    export_features(manifest, raw, features, archives)
    prior = run_baseline(manifest, sample, output / "prior/submission.csv")
    forest = train_and_export(manifest, features, sample, output / "forest", seed)
    report = {"audit": audit, "prior": prior, "random_forest": forest}
    (output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the labelled plankton workflow and export predictions.")
    parser.add_argument("raw", type=Path)
    parser.add_argument("sample", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--archives", type=Path, help="Read features directly from the competition ZIP files")
    args = parser.parse_args()
    print(json.dumps(run(args.raw, args.sample, args.output, args.seed, args.archives), indent=2))
