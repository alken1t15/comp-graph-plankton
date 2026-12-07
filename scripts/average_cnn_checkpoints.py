import argparse
from pathlib import Path

import torch


def average(best_path: Path, last_path: Path, output: Path) -> None:
    temporary = output.with_suffix(output.suffix + ".tmp")
    if {output.resolve(), temporary.resolve()} & {best_path.resolve(), last_path.resolve()}:
        raise ValueError("Output must differ from the input checkpoints")
    best = torch.load(best_path, map_location="cpu", weights_only=True)
    last = torch.load(last_path, map_location="cpu", weights_only=True)
    fields = {"input_size": 80, "spatial_pool": False}
    if best["classes"] != last["classes"] or any(
        best.get(key, default) != last.get(key, default) for key, default in fields.items()
    ):
        raise ValueError("Checkpoints must use the same classes and architecture")
    if last["averaged_model"] is None:
        raise ValueError("The training checkpoint must contain EMA weights")
    last_weights = last["averaged_model"]
    weights = {}
    for name, value in best["weights"].items():
        other = last_weights["module." + name]
        if value.shape != other.shape or value.dtype != other.dtype:
            raise ValueError(f"Incompatible tensor: {name}")
        weights[name] = torch.lerp(value, other, 0.5) if value.is_floating_point() else value
    artifact = {key: best.get(key, default) for key, default in fields.items()}
    artifact.update(classes=best["classes"], weights=weights,
                    averaged_epochs=[best["metrics"]["epoch"], last["history"][-1]["epoch"]])
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact, temporary)
    temporary.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Average the best and final EMA CNN weights.")
    for name in ("best", "last", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    average(args.best, args.last, args.output)
