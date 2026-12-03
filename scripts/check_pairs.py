import argparse
from collections import Counter
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.base import clone

from scripts.diagnose_model import load_inputs, measure
from scripts.extract_features import FEATURE_NAMES


PAIRS = (
    ("Oithona", ("copepod_cyclopoid_oithona", "copepod_cyclopoid_oithona_eggs"), (1, 2, 3, 4), (0, 1, 2, 3, 4)),
    ("Chaetognath", ("chaetognath_sagitta", "chaetognath_other"), (0, 1), (0, 1, 2, 3, 4)),
)


def compare_pair(model, matrix, labels, splits, groups, pair, baseline, expanded, seed):
    selected = np.isin(labels, pair)
    train = selected & (splits == "train")
    validation = selected & (splits == "validation")
    truth = labels[validation]
    if set(labels[train]) != set(pair) or set(truth) != set(pair):
        raise ValueError(f"Both classes must be represented in train and validation: {pair}")

    results = {}
    losses = {}
    for name, columns in (("baseline", baseline), ("expanded", expanded)):
        candidate = clone(model).set_params(random_state=seed)
        candidate.fit(matrix[train][:, columns], labels[train])
        probabilities = candidate.predict_proba(matrix[validation][:, columns])
        classes = candidate.classes_
        predicted = classes[probabilities.argmax(axis=1)]
        results[name] = measure(truth, predicted, probabilities, classes)
        target = np.searchsorted(classes, truth)
        losses[name] = -np.log(np.clip(probabilities[np.arange(len(truth)), target], np.finfo(float).eps, 1))

    difference = losses["baseline"] - losses["expanded"]
    _, group_ids = np.unique(groups[validation], return_inverse=True)
    sums = np.bincount(group_ids, weights=difference)
    counts = np.bincount(group_ids)
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(2000):
        sampled = rng.integers(len(sums), size=len(sums))
        means.append(sums[sampled].sum() / counts[sampled].sum())

    return {
        "classes": list(pair),
        "train_counts": dict(Counter(labels[train].tolist())),
        "validation_counts": dict(Counter(truth.tolist())),
        "baseline_features": [FEATURE_NAMES[index] for index in baseline],
        "expanded_features": [FEATURE_NAMES[index] for index in expanded],
        "validation_empty_masks": int(np.count_nonzero(matrix[validation, 0] == 0)),
        "metrics": results,
        "log_loss_improvement": float(difference.mean()),
        "bootstrap_95pct": np.quantile(means, [0.025, 0.975]).tolist(),
    }


def save_plot(results, output: Path) -> None:
    low = min(0, *(result["bootstrap_95pct"][0] for result in results.values()))
    high = max(0, *(result["bootstrap_95pct"][1] for result in results.values()))
    span = max(high - low, 1e-6)
    low -= 0.1 * span
    high += 0.1 * span

    def position(value):
        return 175 + 470 * (value - low) / (high - low)

    zero = position(0)
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 690 235" font-family="sans-serif">',
        '<rect width="690" height="235" fill="white"/>',
        '<text x="20" y="28" font-size="18">Feature contribution on validation</text>',
        f'<path d="M {zero} 52 V 170" stroke="#667085" stroke-dasharray="4 4"/>',
        f'<text x="{zero}" y="190" font-size="13" text-anchor="middle">0</text>',
    ]
    for y, (name, result) in zip((86, 145), results.items(), strict=True):
        lower, upper = result["bootstrap_95pct"]
        value = result["log_loss_improvement"]
        lines.extend((
            f'<text x="20" y="{y + 5}" font-size="15">{name}</text>',
            f'<path d="M {position(lower)} {y} H {position(upper)}" stroke="#176b75" stroke-width="3"/>',
            f'<circle cx="{position(value)}" cy="{y}" r="6" fill="#176b75"/>',
            f'<text x="20" y="{y + 24}" font-size="12">{value:+.3f} [{lower:+.3f}, {upper:+.3f}]</text>',
        ))
    lines.extend((
        '<text x="20" y="217" font-size="13">Baseline log loss minus expanded log loss (95% paired bootstrap interval)</text>',
        '</svg>',
    ))
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(manifest: Path, features: Path, model_path: Path, output: Path, seed: int) -> dict:
    artifact = joblib.load(model_path)
    if artifact["features"] != list(FEATURE_NAMES):
        raise ValueError("Saved model uses a different feature schema")
    matrix, labels, splits, groups = load_inputs(manifest, features)
    results = {
        name: compare_pair(artifact["model"], matrix, labels, splits, groups, pair, baseline, expanded, seed)
        for name, pair, baseline, expanded in PAIRS
    }
    output.mkdir(parents=True, exist_ok=True)
    report = {"evaluation": "exploratory validation", "seed": seed, "pairs": results}
    (output / "pairs.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    save_plot(results, output / "pair-effects.svg")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate feature contributions for selected class pairs.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("features", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(run(args.manifest, args.features, args.model, args.output, args.seed), indent=2))
