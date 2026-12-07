import argparse
import csv
import json
from itertools import batched
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax

from scripts.check_submission import validate_submission


def fit(log_probs, labels, penalty):
    rows = np.arange(len(labels))

    def objective(parameters):
        scale, biases = parameters[0], parameters[1:]
        adjusted = log_softmax(scale * log_probs + biases, axis=1)
        residual = np.exp(adjusted)
        residual[rows, labels] -= 1
        loss = -adjusted[rows, labels].mean() + penalty * np.dot(biases, biases) / 2
        gradient = np.r_[np.sum(residual * log_probs) / len(rows), residual.mean(axis=0) + penalty * biases]
        return loss, gradient

    initial = np.zeros(log_probs.shape[1] + 1)
    initial[0] = 1
    result = minimize(objective, initial, jac=True, method="L-BFGS-B",
                      bounds=[(0.5, 2)] + [(None, None)] * log_probs.shape[1])
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def cross_validate(probabilities, labels, seed=42):
    logs = np.log(np.clip(probabilities.astype(np.float64), 1e-15, 1))
    folds = np.array_split(np.random.default_rng(seed).permutation(len(labels)), 3)
    grid = (0.003, 0.01, 0.03, 0.1, 1.0)
    scores = []
    for penalty in grid:
        losses = []
        for index, valid in enumerate(folds):
            train = np.concatenate([fold for i, fold in enumerate(folds) if i != index])
            params = fit(logs[train], labels[train], penalty)
            predicted = log_softmax(params[0] * logs[valid] + params[1:], axis=1)
            losses.extend(-predicted[np.arange(len(valid)), labels[valid]])
        scores.append(np.mean(losses))
    best = int(np.argmin(scores))
    return fit(logs, labels, grid[best]), float(scores[best])


def rewrite(sample, original, output, config):
    temporary = output.with_suffix(output.suffix + ".tmp")
    if {output.resolve(), temporary.resolve()} & {sample.resolve(), original.resolve()}:
        raise ValueError("Output must differ from the input files")
    scale = float(config["scale"])
    if not np.isfinite(scale) or not 0.5 <= scale <= 2:
        raise ValueError("Invalid calibration scale")
    output.parent.mkdir(parents=True, exist_ok=True)
    with original.open(newline="", encoding="utf-8-sig") as source, temporary.open(
        "w", newline="", encoding="utf-8"
    ) as target:
        reader, writer = csv.reader(source), csv.writer(target)
        header = next(reader)
        bias = np.array([config["biases"][name] for name in header[1:]])
        writer.writerow(header)
        for group in batched(reader, 256):
            probabilities = np.asarray([row[1:] for row in group], dtype=np.float64)
            if (not np.isfinite(probabilities).all() or np.any(probabilities < 0)
                    or np.any(probabilities > 1)
                    or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-6, rtol=0)):
                raise ValueError("Invalid input probabilities")
            logs = np.log(np.clip(probabilities, 1e-15, 1))
            adjusted = np.exp(log_softmax(scale * logs + bias, axis=1))
            writer.writerows((row[0], *values) for row, values in zip(group, adjusted, strict=True))
    count = validate_submission(sample, temporary)
    temporary.replace(output)
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Apply a fitted probability calibration to a submission.")
    for name in ("sample", "original", "output", "config"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    print(f"Validated {rewrite(args.sample, args.original, args.output, config)} calibrated predictions.")
