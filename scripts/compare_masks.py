import argparse
import csv
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold

from scripts.diagnose_model import measure
from scripts.extract_features import measure_mask, percentile_mask, read_gray


def otsu_mask(gray: np.ndarray) -> np.ndarray:
    histogram = np.bincount(gray.ravel(), minlength=256)
    if np.count_nonzero(histogram) <= 1:
        return np.zeros_like(gray, dtype=bool)
    intensity = np.arange(256)
    count_left = np.cumsum(histogram)
    count_right = gray.size - count_left
    sum_left = np.cumsum(histogram * intensity)
    difference = sum_left * gray.size - sum_left[-1] * count_left
    score = np.divide(
        difference.astype(float) ** 2,
        count_left * count_right.astype(float),
        out=np.zeros(256),
        where=(count_left > 0) & (count_right > 0),
    )
    return gray <= int(score.argmax())


def save_examples(samples, output: Path) -> None:
    sheet = Image.new("RGB", (880, 210 * len(samples) + 35), "white")
    draw = ImageDraw.Draw(sheet)
    for x, title in zip((12, 300, 590), ("Original", "Percentile", "Otsu"), strict=True):
        draw.text((x, 8), title, fill="black")
    for index, (path, gray, current, alternative) in enumerate(samples):
        y = 33 + 210 * index
        draw.text((12, y), path, fill="black")
        for x, values in zip((12, 300, 590), (gray, current * 255, alternative * 255), strict=True):
            image = Image.fromarray(values.astype("uint8"))
            sheet.paste(ImageOps.contain(image, (260, 182), Image.Resampling.NEAREST), (x, y + 20))
    sheet.save(output)


def run(manifest: Path, train_zip: Path, output: Path, seed: int) -> dict:
    with manifest.open(newline="", encoding="utf-8-sig") as file:
        rows = [row for row in csv.DictReader(file) if row["split"] == "train"]
    labels = np.asarray([row["label"] for row in rows])
    features = {"percentile": [], "otsu": []}
    by_class = {}
    groups = {}
    group_ids = []
    with ZipFile(train_zip) as archive:
        for row in rows:
            with archive.open(row["path"]) as source:
                gray = read_gray(source)
            current = percentile_mask(gray)
            alternative = otsu_mask(gray)
            baseline = measure_mask(gray, current)
            features["percentile"].append(baseline)
            features["otsu"].append(measure_mask(gray, alternative))
            key = tuple(None if np.isnan(value) else value for value in baseline)
            group_ids.append(groups.setdefault(key, len(groups)))
            disagreement = float(np.mean(current != alternative))
            previous = by_class.get(row["label"])
            if previous is None or disagreement > previous[0]:
                by_class[row["label"]] = (disagreement, row["path"], gray, current, alternative)

    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    fit, test = next(folds.split(features["percentile"], labels, group_ids))
    classes = np.unique(labels)
    if set(labels[fit]) != set(classes):
        raise ValueError("Exploratory training fold does not cover every class")
    metrics = {}
    per_image = {}
    target_columns = np.searchsorted(classes, labels[test])
    for name, values in features.items():
        matrix = np.asarray(values)
        model = RandomForestClassifier(n_estimators=100, max_leaf_nodes=1024, random_state=seed)
        model.fit(matrix[fit], labels[fit])
        probabilities = model.predict_proba(matrix[test])
        metrics[name] = measure(labels[test], classes[probabilities.argmax(axis=1)], probabilities, classes)
        metrics[name]["empty_masks"] = int(np.count_nonzero(matrix[test, 0] == 0))
        per_image[name] = -np.log(np.clip(probabilities[np.arange(len(test)), target_columns], np.finfo(float).eps, 1))

    difference = per_image["percentile"] - per_image["otsu"]
    _, evaluation_groups = np.unique(np.asarray(group_ids)[test], return_inverse=True)
    group_sum = np.bincount(evaluation_groups, weights=difference)
    group_size = np.bincount(evaluation_groups)
    random = np.random.default_rng(seed)
    means = []
    for _ in range(1000):
        sampled = random.integers(len(group_sum), size=len(group_sum))
        means.append(group_sum[sampled].sum() / group_size[sampled].sum())
    report = {
        "split": "first stratified group fold within train",
        "seed": seed,
        "fit_images": len(fit),
        "evaluation_images": len(test),
        "metrics": metrics,
        "log_loss_improvement_otsu": float(difference.mean()),
        "paired_group_bootstrap_95pct": np.quantile(means, [0.025, 0.975]).tolist(),
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    examples = sorted(by_class.values(), key=lambda sample: (-sample[0], sample[1]))[:8]
    save_examples([sample[1:] for sample in examples], output / "mask_examples.png")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare percentile and Otsu segmentation on train.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("train_zip", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(run(args.manifest, args.train_zip, args.output, args.seed), indent=2))
