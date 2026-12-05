import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.cnn_image import prepare_image, SIZE


class OnnxPlankton:
    def __init__(self, path: Path):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        self.classes = json.loads(self.session.get_modelmeta().custom_metadata_map["plankton_classes"])

    def predict_source(self, source) -> dict[str, float]:
        with Image.open(source) as raw:
            image, sizes = prepare_image(raw)
        probabilities = self.predict_arrays(image[None], sizes[None])[0]
        return {name: float(value) for name, value in zip(self.classes, probabilities, strict=True)}

    def predict_arrays(self, images: np.ndarray, sizes: np.ndarray) -> np.ndarray:
        views = np.concatenate([np.rot90(images, k, axes=(2, 3)) for k in range(4)]).astype(np.float32) / 255
        logits, = self.session.run(None, {"images": views, "sizes": np.tile(sizes, (4, 1))})
        weights = np.exp(logits - logits.max(axis=1, keepdims=True))
        probabilities = weights / weights.sum(axis=1, keepdims=True)
        return probabilities.reshape(4, len(images), len(self.classes)).mean(axis=0)


def export(checkpoint: Path, destination: Path) -> None:
    import onnx
    import torch

    from scripts.train_cnn import PlanktonNet

    artifact = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = PlanktonNet(len(artifact["classes"]))
    model.load_state_dict(artifact["weights"])
    model.eval()
    torch.onnx.export(
        model, (torch.zeros(4, 1, SIZE, SIZE), torch.zeros(4, 2)),
        destination, input_names=["images", "sizes"], output_names=["logits"],
        dynamic_axes={"images": {0: "batch"}, "sizes": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17, dynamo=False,
    )
    graph = onnx.load(destination)
    onnx.helper.set_model_props(graph, {"plankton_classes": json.dumps(artifact["classes"])})
    onnx.checker.check_model(graph)
    onnx.save(graph, destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export a CNN checkpoint for CPU prediction.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.destination.resolve() == args.checkpoint.resolve() or args.destination.suffix != ".onnx":
        parser.error("Choose a separate .onnx output")
    export(args.checkpoint, args.destination)
