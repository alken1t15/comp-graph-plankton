import argparse
import csv
from itertools import batched
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

from scripts.check_submission import read_table, validate_submission
from scripts.cnn_image import VIEW_COUNTS, prepare_image
from scripts.train_cnn import load_model, predict_views


@torch.inference_mode()
def export(checkpoint: Path, test_zip: Path, sample: Path, output: Path, batch_size: int,
           *, views: int = 4, temperature: float = 1.0, blend_checkpoint: Path | None = None,
           blend_temperature: float = 1.0, blend_views: int = 8, blend_weight: float = 0.0,
           skip_view_group: int | None = None) -> int:
    if views not in VIEW_COUNTS or blend_views not in VIEW_COUNTS:
        raise ValueError(f"Choose one of these view counts: {VIEW_COUNTS}")
    if skip_view_group is not None and (views < 16 or not 0 <= skip_view_group < views // 8):
        raise ValueError("Skipping a group requires at least two groups of eight views")
    if any(not math.isfinite(t) or t <= 0 for t in (temperature, blend_temperature)):
        raise ValueError("Temperature must be positive and finite")
    if not 0 <= blend_weight <= 1 or bool(blend_checkpoint) != (blend_weight > 0):
        raise ValueError("Supply both a blend checkpoint and a weight in (0, 1]")
    model, classes = load_model(checkpoint)
    if blend_checkpoint:
        second, second_classes = load_model(blend_checkpoint)
        if second_classes != classes:
            raise ValueError("Blend checkpoints must have the same class order")
    header, test_ids = read_table(sample)
    if set(header[1:]) != set(classes):
        raise ValueError("Checkpoint classes do not match the sample")
    order = [classes.index(name) for name in header[1:]]
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with ZipFile(test_zip) as archive, temporary.open("w", newline="", encoding="utf-8") as file:
        paths = {Path(name).name: name for name in archive.namelist() if name.lower().endswith((".jpg", ".jpeg"))}
        if set(paths) != set(test_ids):
            raise ValueError("Archive JPEG names do not match the sample")
        writer = csv.writer(file)
        writer.writerow(header)
        for images_in_batch in batched(test_ids, batch_size):
            images, dimensions, blend_images = [], [], []
            for name in images_in_batch:
                with archive.open(paths[name]) as contents, Image.open(contents) as image:
                    prepared, sizes = prepare_image(image, model.input_size)
                    images.append(prepared)
                    dimensions.append(sizes)
                    if blend_checkpoint and second.input_size != model.input_size:
                        blend_images.append(prepare_image(image, second.input_size)[0])
            batch = torch.from_numpy(np.stack(images)).cuda().float() / 255
            sizes_batch = torch.from_numpy(np.stack(dimensions)).cuda()
            logits = predict_views(model, batch, sizes_batch, views, skip_view_group=skip_view_group)
            probabilities = (logits / temperature).softmax(dim=-1).mean(dim=0)
            if blend_checkpoint:
                second_batch = torch.from_numpy(np.stack(blend_images)).cuda().float() / 255 if blend_images else batch
                second_logits = predict_views(second, second_batch, sizes_batch, blend_views)
                second_probs = (second_logits / blend_temperature).softmax(dim=-1).mean(dim=0)
                probabilities = torch.lerp(probabilities, second_probs, blend_weight)
            averaged = probabilities.cpu().numpy().astype(np.float64)
            averaged /= averaged.sum(axis=1, keepdims=True)
            for name, probabilities in zip(images_in_batch, averaged[:, order], strict=True):
                writer.writerow((name, *probabilities))
    count = validate_submission(sample, temporary)
    temporary.replace(output)
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export CNN predictions in Kaggle order.")
    for name in ("checkpoint", "test_zip", "sample", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--views", type=int, choices=VIEW_COUNTS, default=4)
    parser.add_argument("--skip-view-group", type=int, help="Omit one group of eight views by its zero-based index")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--blend-checkpoint", type=Path)
    parser.add_argument("--blend-temperature", type=float, default=1.0)
    parser.add_argument("--blend-views", type=int, choices=VIEW_COUNTS, default=8)
    parser.add_argument("--blend-weight", type=float, default=0.0)
    args = parser.parse_args()
    outputs = {args.output.resolve(), args.output.with_suffix(args.output.suffix + ".tmp").resolve()}
    inputs = (args.sample, args.checkpoint, args.test_zip, args.blend_checkpoint)
    if outputs & {path.resolve() for path in inputs if path is not None}:
        parser.error("Output must differ from the input files")
    count = export(args.checkpoint, args.test_zip, args.sample, args.output, args.batch_size,
                   views=args.views, temperature=args.temperature, blend_checkpoint=args.blend_checkpoint,
                   blend_temperature=args.blend_temperature, blend_views=args.blend_views,
                   blend_weight=args.blend_weight, skip_view_group=args.skip_view_group)
    print(f"Validated {count} predictions.")
