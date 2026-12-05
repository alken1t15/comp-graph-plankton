import argparse
import csv
from itertools import batched
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

from scripts.check_submission import read_table, validate_submission
from scripts.cnn_image import prepare_image
from scripts.train_cnn import PlanktonNet


@torch.inference_mode()
def export(checkpoint: Path, test_zip: Path, sample: Path, output: Path, batch_size: int) -> int:
    artifact = torch.load(checkpoint, map_location="cpu", weights_only=True)
    classes = artifact["classes"]
    header, test_ids = read_table(sample)
    if set(header[1:]) != set(classes):
        raise ValueError("Checkpoint classes do not match the sample")
    order = [classes.index(name) for name in header[1:]]
    model = PlanktonNet(len(classes)).cuda().to(memory_format=torch.channels_last)
    model.load_state_dict(artifact["weights"])
    model.eval()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with ZipFile(test_zip) as archive, temporary.open("w", newline="", encoding="utf-8") as file:
        paths = {Path(name).name: name for name in archive.namelist() if name.lower().endswith((".jpg", ".jpeg"))}
        if set(paths) != set(test_ids):
            raise ValueError("Archive JPEG names do not match the sample")
        writer = csv.writer(file)
        writer.writerow(header)
        for images_in_batch in batched(test_ids, batch_size):
            images, dimensions = [], []
            for name in images_in_batch:
                with archive.open(paths[name]) as contents, Image.open(contents) as image:
                    prepared, sizes = prepare_image(image)
                    images.append(prepared)
                    dimensions.append(sizes)
            batch = torch.from_numpy(np.stack(images)).cuda().float() / 255
            sizes_batch = torch.from_numpy(np.stack(dimensions)).cuda()
            predictions = []
            for view in range(4):
                rotated = batch.rot90(view, (2, 3)).contiguous(memory_format=torch.channels_last)
                with torch.autocast("cuda", dtype=torch.float16):
                    predictions.append(model(rotated, sizes_batch).float().softmax(dim=1))
            averaged = torch.stack(predictions).mean(dim=0).cpu().numpy().astype(np.float64)
            averaged /= averaged.sum(axis=1, keepdims=True)
            for name, probabilities in zip(images_in_batch, averaged[:, order], strict=True):
                writer.writerow((name, *probabilities))
    count = validate_submission(sample, temporary)
    temporary.replace(output)
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export four-view CNN predictions in Kaggle order.")
    for name in ("checkpoint", "test_zip", "sample", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    outputs = {args.output.resolve(), args.output.with_suffix(args.output.suffix + ".tmp").resolve()}
    if outputs & {path.resolve() for path in (args.sample, args.checkpoint, args.test_zip)}:
        parser.error("Output must differ from the input files")
    print(f"Validated {export(args.checkpoint, args.test_zip, args.sample, args.output, args.batch_size)} predictions.")
