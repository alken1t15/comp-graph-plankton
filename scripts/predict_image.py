import argparse
import json
from pathlib import Path

from scripts.extract_features import FEATURE_NAMES, extract_features


def load_model(model_path: Path):
    if model_path.suffix.lower() == ".onnx":
        from scripts.cnn_onnx import OnnxPlankton

        return OnnxPlankton(model_path)
    if model_path.suffix.lower() == ".npz":
        from scripts.compact_forest import CompactForest

        return CompactForest(model_path)
    import joblib

    artifact = joblib.load(model_path)
    if artifact["features"] != list(FEATURE_NAMES):
        raise ValueError("The model was trained with a different feature schema")
    return artifact["model"]


def predict_with_model(model, source) -> dict[str, float]:
    if hasattr(model, "predict_source"):
        return model.predict_source(source)
    probabilities = model.predict_proba([extract_features(source)])[0]
    return {str(label): float(value) for label, value in zip(model.classes_, probabilities, strict=True)}


def predict_image(model_path: Path, source) -> dict[str, float]:
    return predict_with_model(load_model(model_path), source)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict class probabilities using a trusted local model.")
    parser.add_argument("model", type=Path)
    parser.add_argument("image", type=Path)
    args = parser.parse_args()
    print(json.dumps(predict_image(args.model, args.image), ensure_ascii=False, indent=2))
