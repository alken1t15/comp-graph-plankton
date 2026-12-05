import argparse
from pathlib import Path

import numpy as np

from scripts.extract_features import FEATURE_NAMES


class CompactForest:
    def __init__(self, path: Path):
        with np.load(path, allow_pickle=False) as data:
            if data["feature_names"].tolist() != list(FEATURE_NAMES):
                raise ValueError("Unexpected feature schema")
            self.classes_ = data["classes"]
            self.roots = data["roots"]
            self.left = data["left"]
            self.right = data["right"]
            self.features = data["features"]
            self.thresholds = data["thresholds"]
            self.missing_left = data["missing_left"]
            self.offsets = data["offsets"]
            self.indices = data["indices"]
            self.weights = data["weights"]
            self.prior_weight = float(data["prior_weight"]) if "prior_weight" in data else 0.0
            self.prior = data["prior"] if self.prior_weight else None
            if self.prior is not None and (
                not 0 < self.prior_weight < 1
                or self.prior.shape != self.classes_.shape
                or not np.isfinite(self.prior).all()
                or (self.prior < 0).any()
                or not np.isclose(self.prior.sum(), 1)
            ):
                raise ValueError("Invalid class prior")

    def predict_proba(self, rows):
        result = np.zeros((len(rows), len(self.classes_)))
        for row, output in zip(np.asarray(rows, dtype=np.float32), result, strict=True):
            nodes = self.roots.copy()
            active = self.left[nodes] >= 0
            while active.any():
                branch = nodes[active]
                values = row[self.features[branch]]
                go_left = np.where(np.isnan(values), self.missing_left[branch], values <= self.thresholds[branch])
                nodes[active] = np.where(go_left, self.left[branch], self.right[branch])
                active = self.left[nodes] >= 0
            for node in nodes:
                start, stop = self.offsets[node:node + 2]
                output[self.indices[start:stop]] += self.weights[start:stop]
            output /= len(nodes)
        if self.prior is not None:
            return (1 - self.prior_weight) * result + self.prior_weight * self.prior
        return result


def export(source: Path, destination: Path) -> None:
    import joblib

    artifact = joblib.load(source)
    if artifact["features"] != list(FEATURE_NAMES):
        raise ValueError("Unexpected feature schema")
    model = artifact["model"]
    roots, left, right, features, thresholds, missing_left = [], [], [], [], [], []
    offsets, indices, weights = [0], [], []
    size = 0
    for estimator in model.estimators_:
        tree = estimator.tree_
        roots.append(size)
        left.extend(np.where(tree.children_left < 0, -1, tree.children_left + size))
        right.extend(np.where(tree.children_right < 0, -1, tree.children_right + size))
        features.extend(tree.feature)
        thresholds.extend(tree.threshold)
        missing_left.extend(tree.missing_go_to_left)
        for node in range(tree.node_count):
            if tree.children_left[node] < 0:
                probabilities = tree.value[node, 0]
                present = np.flatnonzero(probabilities)
                indices.extend(present)
                weights.extend(probabilities[present])
            offsets.append(len(indices))
        size += tree.node_count

    with destination.open("wb") as file:
        np.savez(file, feature_names=FEATURE_NAMES, classes=model.classes_.astype(str), roots=np.asarray(roots, dtype=np.int32),
                 left=np.asarray(left, dtype=np.int32), right=np.asarray(right, dtype=np.int32),
                 features=np.asarray(features, dtype=np.int8), thresholds=np.asarray(thresholds),
                 missing_left=np.asarray(missing_left, dtype=bool), offsets=np.asarray(offsets, dtype=np.int32),
                 indices=np.asarray(indices, dtype=np.uint16), weights=np.asarray(weights))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export a trusted local Random Forest for compact inference.")
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.destination.resolve() == args.source.resolve() or args.destination.suffix != ".npz":
        parser.error("Choose a separate .npz output")
    export(args.source, args.destination)
