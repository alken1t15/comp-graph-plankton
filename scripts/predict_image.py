import argparse
import json
from pathlib import Path

import joblib

from scripts.extract_features import FEATURE_NAMES, extract_features


def predict_image(model_path: Path, source) -> dict[str, float]:
    artifact = joblib.load(model_path)
    if artifact["features"] != list(FEATURE_NAMES):
        raise ValueError("The model was trained with a different feature schema")
    model = artifact["model"]
    probabilities = model.predict_proba([extract_features(source)])[0]
    return {str(label): float(value) for label, value in zip(model.classes_, probabilities, strict=True)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict class probabilities using a trusted local model.")
    parser.add_argument("model", type=Path)
    parser.add_argument("image", type=Path)
    args = parser.parse_args()
    print(json.dumps(predict_image(args.model, args.image), ensure_ascii=False, indent=2))
