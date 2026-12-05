import argparse
import csv
import json
import math
from pathlib import Path
import time
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F


from scripts.cnn_image import SIZE, prepare_image


def prepare(archive: ZipFile, rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    images = np.zeros((len(rows), 1, SIZE, SIZE), dtype=np.uint8)
    sizes = np.empty((len(rows), 2), dtype=np.float32)
    for index, row in enumerate(rows):
        with archive.open(row["path"]) as file, Image.open(file) as raw:
            images[index], sizes[index] = prepare_image(raw)
    return images, sizes


def conv(inputs: int, outputs: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(inputs, outputs, 3, stride, 1, bias=False), nn.BatchNorm2d(outputs))


class Residual(nn.Module):
    def __init__(self, inputs: int, outputs: int, stride: int):
        super().__init__()
        self.body = nn.Sequential(conv(inputs, outputs, stride), nn.SiLU(), conv(outputs, outputs))
        self.skip = nn.Identity() if inputs == outputs and stride == 1 else nn.Sequential(
            nn.Conv2d(inputs, outputs, 1, stride, bias=False), nn.BatchNorm2d(outputs)
        )

    def forward(self, x):
        return F.silu(self.body(x) + self.skip(x))


class PlanktonNet(nn.Module):
    def __init__(self, classes: int):
        super().__init__()
        self.features = nn.Sequential(
            conv(1, 32, 2), nn.SiLU(),
            Residual(32, 48, 1), Residual(48, 64, 2), Residual(64, 64, 1),
            Residual(64, 112, 2), Residual(112, 112, 1),
            Residual(112, 192, 2), Residual(192, 192, 1),
        )
        self.classifier = nn.Sequential(
            nn.Linear(386, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(0.2), nn.Linear(256, classes)
        )

    def forward(self, images, sizes):
        values = self.features(images)
        return self.classifier(torch.cat((values.mean((2, 3)), values.amax((2, 3)), sizes), dim=1))


def augment(images):
    n = len(images)
    device = images.device
    angle = torch.rand(n, device=device) * (2 * math.pi)
    scale = torch.rand(n, device=device) * 0.3 + 0.85
    flip = torch.where(torch.rand(n, device=device) < 0.5, 1.0, -1.0)
    cosine = angle.cos() * scale
    sine = angle.sin() * scale
    shift = torch.rand(n, 2, device=device) * 0.18 - 0.09
    theta = torch.stack((cosine*flip, -sine, shift[:, 0], sine*flip, cosine, shift[:, 1]), dim=1)
    grid = F.affine_grid(theta.reshape(n, 2, 3), images.shape, align_corners=False)
    images = F.grid_sample(images, grid, padding_mode="zeros", align_corners=False)
    return torch.clamp(images * (torch.rand(n, 1, 1, 1, device=device) * 0.3 + 0.85), 0, 1)


@torch.inference_mode()
def evaluate(model, images, sizes, labels, batch_size, views=1):
    model.eval()
    logits = []
    for image, size in zip(images.split(batch_size), sizes.split(batch_size), strict=True):
        image = image.float() / 255
        batch = []
        for view in range(views):
            transformed = image.rot90(view % 4, (2, 3))
            if view >= 4:
                transformed = transformed.flip((3,))
            with torch.autocast("cuda", dtype=torch.float16):
                batch.append(model(transformed.contiguous(memory_format=torch.channels_last), size).float())
        logits.append(torch.stack(batch, dim=1))
    logits = torch.cat(logits)
    probabilities = logits.softmax(dim=2).mean(dim=1)
    loss = -probabilities.gather(1, labels[:, None]).clamp_min(1e-15).log().mean().item()
    correct = (probabilities.argmax(1) == labels).float().mean().item()
    return loss, correct


def train(args):
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    args.output.mkdir(parents=True, exist_ok=True)
    records = {"train": [], "validation": []}
    with args.manifest.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            if row["split"] in records:
                records[row["split"]].append(row)
    classes = sorted({row["label"] for row in records["train"]})
    class_ids = {name: index for index, name in enumerate(classes)}
    datasets = {}
    with ZipFile(args.train_zip) as archive:
        for split, rows in records.items():
            arrays = prepare(archive, rows)
            datasets[split] = (
                *(torch.from_numpy(array).cuda() for array in arrays),
                torch.tensor([class_ids[row["label"]] for row in rows], device="cuda"),
            )
            print(f"{split}: {len(rows)} images", flush=True)

    train_images, train_sizes, train_labels = datasets["train"]
    model = PlanktonNet(len(classes)).cuda().to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.015, fused=True)
    scaler = torch.amp.GradScaler("cuda")
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=0.00005)
    best = float("inf")
    history = []
    checkpoint_path = args.output / "checkpoint.pt"
    if args.resume:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint["classes"] != classes or checkpoint["epochs"] != args.epochs:
            raise ValueError("Resume requires the original classes and epoch budget")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        schedule.load_state_dict(checkpoint["schedule"])
        torch.cuda.set_rng_state(checkpoint["cuda_rng"])
        history = checkpoint["history"]
        best = min(
            (row["validation_log_loss"] for row in history if row.get("weights") == "raw"),
            default=float("inf"),
        )
    elif checkpoint_path.exists():
        raise ValueError("Use --resume or choose a fresh output directory")

    for epoch in range(len(history) + 1, args.epochs + 1):
        started = time.perf_counter()
        model.train()
        for indices in torch.randperm(len(train_images), device="cuda").split(args.batch_size):
            images = augment(train_images[indices].float() / 255)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(images.contiguous(memory_format=torch.channels_last), train_sizes[indices])
                loss = F.cross_entropy(logits, train_labels[indices], label_smoothing=0.01)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        schedule.step()
        metric, accuracy = evaluate(model, *datasets["validation"], args.batch_size, views=4)
        row = {"epoch": epoch, "weights": "raw", "validation_log_loss": metric, "validation_accuracy": accuracy,
               "seconds": time.perf_counter() - started}
        history.append(row)
        print(json.dumps(row), flush=True)
        (args.output / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        if metric < best:
            best = metric
            temporary = args.output / "latest-best.tmp"
            torch.save({"weights": model.state_dict(), "classes": classes, "metrics": row}, temporary)
            temporary.replace(args.output / "best.pt")
        temporary = checkpoint_path.with_suffix(".tmp")
        torch.save({
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(), "schedule": schedule.state_dict(),
            "cuda_rng": torch.cuda.get_rng_state(), "history": history, "classes": classes,
            "epochs": args.epochs,
        }, temporary)
        temporary.replace(checkpoint_path)
        if best < args.target:
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a compact CNN from scratch on the Kaggle images.")
    for name in ("manifest", "train_zip", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target", type=float, default=1.0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("A CUDA-enabled PyTorch installation and GPU are required")
    train(args)
