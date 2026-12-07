import argparse
import csv
from hashlib import file_digest
from itertools import batched
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.optimize import minimize_scalar

from scripts.cnn_image import prepare_image
from scripts.cnn_onnx import OnnxPlankton, average_probabilities


def split_validation(labels: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    tuning, evaluation = [], []
    for label in np.unique(labels):
        indices = rng.permutation(np.flatnonzero(labels == label))
        midpoint = len(indices) // 2
        tuning.extend(indices[:midpoint])
        evaluation.extend(indices[midpoint:])
    return np.asarray(tuning), np.asarray(evaluation)


def losses_for(logits: np.ndarray, labels: np.ndarray, temperature: float) -> np.ndarray:
    probabilities = average_probabilities(logits, temperature)
    return -np.log(probabilities[np.arange(len(labels)), labels].clip(1e-15, 1))


def run(model_path: Path, manifest: Path, archive_path: Path, output: Path, seed: int) -> dict:
    import onnx

    model = OnnxPlankton(model_path)
    classes = {name: index for index, name in enumerate(model.classes)}
    with manifest.open(newline="", encoding="utf-8-sig") as file:
        rows = [row for row in csv.DictReader(file) if row["split"] == "validation"]
    labels = np.asarray([classes[row["label"]] for row in rows])
    tune, score = split_validation(labels, seed)
    if not len(tune) or not len(score):
        raise ValueError("Validation needs enough images for disjoint calibration and evaluation")
    batches = []
    with ZipFile(archive_path) as archive:
        for batch in batched(rows, 32):
            prepared = []
            for row in batch:
                with archive.open(row["path"]) as contents, Image.open(contents) as image:
                    prepared.append(prepare_image(image, model.input_size))
            images, sizes = (np.stack(items) for items in zip(*prepared))
            batches.append(model.predict_logits(images, sizes, 8))
    logits = np.concatenate(batches, axis=1)
    original = losses_for(logits[:4, score], labels[score], 1)
    rng = np.random.default_rng(seed)
    sampled = rng.integers(len(score), size=(2000, len(score)))
    output.mkdir(parents=True, exist_ok=True)
    with model_path.open("rb") as file:
        digest = file_digest(file, "sha256").hexdigest()
    results = {}
    for views in (4, 8):
        objective = lambda temperature: float(losses_for(logits[:views, tune], labels[tune], temperature).mean())
        fit = minimize_scalar(objective, bounds=(0.5, 2.0), method="bounded")
        if not fit.success:
            raise RuntimeError(f"Temperature fit failed for {views} views")
        for name, temperature in (("original", 1.0), ("calibrated", float(fit.x))):
            selected = logits[:views, score]
            losses = losses_for(selected, labels[score], temperature)
            gain = original - losses
            probabilities = average_probabilities(selected, temperature)
            results[f"{views}_{name}"] = {
                "temperature": temperature,
                "log_loss": float(losses.mean()),
                "accuracy": float(np.mean(probabilities.argmax(axis=1) == labels[score])),
                "gain_interval_95": np.quantile(gain[sampled].mean(axis=1), [0.025, 0.975]).tolist(),
            }
        candidate_path = output / f"cnn-{views}-calibrated.onnx"
        if candidate_path.resolve() == model_path.resolve():
            raise ValueError("Output must differ from the original ONNX model")
        graph = onnx.load(model_path)
        metadata = {item.key: item.value for item in graph.metadata_props}
        metadata.update(plankton_views=str(views), plankton_temperature=str(fit.x))
        onnx.helper.set_model_props(graph, metadata)
        onnx.save(graph, candidate_path)

    report = {
        "seed": seed, "tuning_images": len(tune), "evaluation_images": len(score),
        "onnx_sha256": digest, "results": results,
    }
    (output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare temperature scaling and reflected CNN views.")
    for name in ("model", "manifest", "archive", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(run(args.model, args.manifest, args.archive, args.output, args.seed), indent=2))
