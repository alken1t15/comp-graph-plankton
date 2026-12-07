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

def prepare(archive: ZipFile, rows: list[dict], side: int = SIZE) -> tuple[np.ndarray, np.ndarray]:
    images = np.zeros((len(rows), 1, side, side), dtype=np.uint8)
    sizes = np.empty((len(rows), 2), dtype=np.float32)
    for index, row in enumerate(rows):
        with archive.open(row["path"]) as file, Image.open(file) as raw:
            images[index], sizes[index] = prepare_image(raw, side)
    return images, sizes


def load_pseudo_labels(archive_path, predictions_path, classes, threshold, seed, side):
    with predictions_path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.reader(file)
        header = next(reader)
        if len(header) != len(classes) + 1 or header[0] != "image" or set(header[1:]) != set(classes):
            raise ValueError("Pseudo-label columns must match the model classes")
        order = [header.index(name) - 1 for name in classes]
        selected = []
        seen = set()
        for name, *values in reader:
            probabilities = np.asarray(values, dtype=np.float32)
            if (not name or name in seen or len(probabilities) != len(classes)
                    or not np.isfinite(probabilities).all() or probabilities.min() < 0
                    or not np.isclose(probabilities.sum(), 1, atol=1e-6, rtol=0)):
                raise ValueError(f"Invalid pseudo-label row for {name!r}")
            seen.add(name)
            if probabilities.max() >= threshold:
                selected.append((name, probabilities[order]))
    if not selected:
        raise ValueError("No pseudo-labels pass the confidence threshold")
    rng = np.random.default_rng(seed)
    if len(selected) > 25000:
        selected = [selected[index] for index in rng.choice(len(selected), 25000, replace=False)]
    with ZipFile(archive_path) as archive:
        members = {Path(path).name: path for path in archive.namelist() if path.lower().endswith((".jpg", ".jpeg"))}
        images, sizes = prepare(archive, [{"path": members[name]} for name, _ in selected], side)
    targets = np.stack([probabilities for _, probabilities in selected])
    targets /= targets.sum(axis=1, keepdims=True)
    print(f"pseudo-labels: {len(targets)} images", flush=True)
    return tuple(torch.from_numpy(item).cuda() for item in (images, sizes, targets))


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
    input_size = SIZE

    def __init__(self, classes: int, spatial_pool: bool = False):
        super().__init__()
        self.spatial_pool = spatial_pool
        self.features = nn.Sequential(
            conv(1, 32, 2), nn.SiLU(),
            Residual(32, 48, 1), Residual(48, 64, 2), Residual(64, 64, 1),
            Residual(64, 112, 2), Residual(112, 112, 1),
            Residual(112, 192, 2), Residual(192, 192, 1),
        )
        self.classifier = nn.Sequential(
            nn.Linear(386 + (768 if spatial_pool else 0), 256), nn.LayerNorm(256),
            nn.SiLU(), nn.Dropout(0.2), nn.Linear(256, classes)
        )

    def forward(self, images, sizes):
        values = self.features(images)
        pooled = [values.mean((2, 3)), values.amax((2, 3)), sizes]
        if self.spatial_pool:
            local = F.avg_pool2d(values, 3, stride=1, padding=1, count_include_pad=False)
            pooled.append(F.interpolate(local, size=(2, 2), mode="bilinear", align_corners=False).flatten(1))
        return self.classifier(torch.cat(pooled, dim=1))


def load_model(checkpoint):
    artifact = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = PlanktonNet(len(artifact["classes"]), artifact.get("spatial_pool", False))
    model.input_size = artifact.get("input_size", SIZE)
    model.load_state_dict(artifact["weights"])
    return model.cuda().to(memory_format=torch.channels_last).eval(), artifact["classes"]


def augment(images, robust=False):
    n = len(images)
    device = images.device
    angle = torch.rand(n, device=device) * (2 * math.pi)
    scale = torch.rand(n, device=device) * 0.3 + 0.85
    flip = torch.where(torch.rand(n, device=device) < 0.5, 1.0, -1.0)
    cosine = angle.cos() * scale
    sine = angle.sin() * scale
    shift = torch.rand(n, 2, device=device) * 0.18 - 0.09
    stretch = 1.0
    if robust:
        stretch = torch.exp(torch.rand(n, device=device) * 0.24 - 0.12)
        shift = shift * 1.35
    theta = torch.stack((cosine*flip*stretch, -sine/stretch, shift[:, 0],
                         sine*flip*stretch, cosine/stretch, shift[:, 1]), dim=1)
    grid = F.affine_grid(theta.reshape(n, 2, 3), images.shape, align_corners=False)
    images = F.grid_sample(images, grid, padding_mode="zeros", align_corners=False)
    if robust:
        gamma = 0.8 + 0.4 * torch.rand(n, 1, 1, 1, device=device)
        images = images.pow(gamma)
    return torch.clamp(images * (torch.rand(n, 1, 1, 1, device=device) * 0.3 + 0.85), 0, 1)


@torch.inference_mode()
def predict_views(model, image, size, views, *, skip_view_group=None):
    logits = []
    sources = [image]
    cosine = math.sqrt(0.5)
    transforms = (
        (cosine, cosine),
        (1.12, 0.0),
        (cosine / 1.12, cosine / 1.12),
        (math.cos(math.pi / 8), math.sin(math.pi / 8)),
        (math.sin(math.pi / 8), math.cos(math.pi / 8)),
        (1 / 1.12, 0.0),
        (cosine * 1.12, cosine * 1.12),
    )
    for x, y in transforms[:(views - 1) // 8]:
        theta = image.new_tensor([[x, -y, 0], [y, x, 0]])
        grid = F.affine_grid(theta.expand(len(image), -1, -1), image.shape, align_corners=False)
        sources.append(F.grid_sample(image, grid, align_corners=False))
    if views == 80:
        sources.extend((image.pow(0.9), image.pow(1.1)))
    with torch.autocast("cuda", dtype=torch.float16):
        for view in range(views):
            if view // 8 == skip_view_group:
                continue
            transformed = sources[view // 8].rot90(view % 4, (2, 3))
            if view % 8 >= 4:
                transformed = transformed.flip((3,))
            logits.append(model(transformed.contiguous(memory_format=torch.channels_last), size).float())
    return torch.stack(logits)


@torch.inference_mode()
def evaluate(model, images, sizes, labels, batch_size, views=1):
    model.eval()
    logits = []
    for image, size in zip(images.split(batch_size), sizes.split(batch_size), strict=True):
        logits.append(predict_views(model, image.float() / 255, size, views).transpose(0, 1))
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
            arrays = prepare(archive, rows, args.image_size)
            datasets[split] = (
                *(torch.from_numpy(array).cuda() for array in arrays),
                torch.tensor([class_ids[row["label"]] for row in rows], device="cuda"),
            )
            print(f"{split}: {len(rows)} images", flush=True)

    train_images, train_sizes, train_labels = datasets["train"]
    class_weights = None
    if args.class_balance:
        counts = torch.bincount(train_labels, minlength=len(classes))
        class_weights = counts.float().pow(-args.class_balance)
        class_weights /= (class_weights * counts).sum() / len(train_labels)
    pseudo = None
    pseudo_config = None
    if args.pseudo_predictions:
        pseudo_config = (str(args.pseudo_archive.resolve()), str(args.pseudo_predictions.resolve()),
                         args.pseudo_threshold, args.seed)
        pseudo = load_pseudo_labels(args.pseudo_archive, args.pseudo_predictions, classes,
                                    args.pseudo_threshold, args.seed, args.image_size)
    model = PlanktonNet(len(classes), args.spatial_pool).cuda().to(memory_format=torch.channels_last)
    if args.initialize_from:
        initial = torch.load(args.initialize_from, map_location="cpu", weights_only=True)
        if initial["classes"] != classes:
            raise ValueError("Initialization requires matching classes")
        state = initial["weights"]
        if args.spatial_pool and not initial.get("spatial_pool", False):
            state["classifier.0.weight"] = F.pad(state["classifier.0.weight"], (0, 768))
        model.load_state_dict(state)
    lr = args.learning_rate or (0.0004 if args.initialize_from else 0.002)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.015, fused=True)
    scaler = torch.amp.GradScaler("cuda")
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=0.00005)
    averaged_model = None
    if pseudo is not None:
        from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

        averaged_model = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.995),
                                      use_buffers=args.ema_buffers)
    training_options = (args.learning_rate, args.pseudo_weight, args.ema_buffers)
    best = float("inf")
    history = []
    checkpoint_path = args.output / "checkpoint.pt"
    if args.resume:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if (checkpoint["classes"] != classes or checkpoint["epochs"] != args.epochs
                or checkpoint.get("pseudo_config") != pseudo_config
                or checkpoint.get("training_options", (None, 0.25, False)) != training_options
                or checkpoint.get("robust_augmentation", False) != args.robust_augmentation
                or checkpoint.get("class_balance", 0.0) != args.class_balance
                or checkpoint.get("spatial_pool", False) != args.spatial_pool
                or checkpoint.get("input_size", SIZE) != args.image_size):
            raise ValueError("Resume requires the original classes, epoch budget and pseudo-label configuration")
        model.load_state_dict(checkpoint["model"])
        if averaged_model is not None:
            averaged_model.load_state_dict(checkpoint["averaged_model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        schedule.load_state_dict(checkpoint["schedule"])
        torch.cuda.set_rng_state(checkpoint["cuda_rng"])
        history = checkpoint["history"]
        best = min(
            (row["validation_log_loss"] for row in history),
            default=float("inf"),
        )
    elif checkpoint_path.exists():
        raise ValueError("Use --resume or choose a fresh output directory")

    for epoch in range(len(history) + 1, args.epochs + 1):
        started = time.perf_counter()
        model.train()
        labeled_batch = args.batch_size if pseudo is None else args.batch_size - args.batch_size // 4
        for indices in torch.randperm(len(train_images), device="cuda").split(labeled_batch):
            images = train_images[indices]
            sizes = train_sizes[indices]
            if pseudo is not None:
                sampled = torch.randint(len(pseudo[0]), (max(1, len(indices) // 3),), device="cuda")
                images = torch.cat((images, pseudo[0][sampled]))
                sizes = torch.cat((sizes, pseudo[1][sampled]))
            images = augment(images.float() / 255, args.robust_augmentation)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(images.contiguous(memory_format=torch.channels_last), sizes)
                labels = train_labels[indices]
                if class_weights is None:
                    loss = F.cross_entropy(logits[:len(indices)], labels, label_smoothing=0.01)
                else:
                    labeled_losses = F.cross_entropy(
                        logits[:len(indices)], labels, label_smoothing=0.01, reduction="none"
                    )
                    loss = (labeled_losses * class_weights[labels]).mean()
                if pseudo is not None:
                    loss = loss + args.pseudo_weight * F.cross_entropy(logits[len(indices):], pseudo[2][sampled])
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if averaged_model is not None:
                averaged_model.update_parameters(model)
        schedule.step()
        evaluated_model = averaged_model.module if averaged_model is not None else model
        metric, accuracy = evaluate(evaluated_model, *datasets["validation"], args.batch_size, views=4)
        row = {"epoch": epoch, "weights": "ema" if averaged_model is not None else "raw",
               "validation_log_loss": metric, "validation_accuracy": accuracy,
               "seconds": time.perf_counter() - started}
        history.append(row)
        print(json.dumps(row), flush=True)
        (args.output / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        if metric < best:
            best = metric
            temporary = args.output / "latest-best.tmp"
            torch.save({"weights": evaluated_model.state_dict(), "classes": classes, "metrics": row,
                        "input_size": args.image_size, "spatial_pool": args.spatial_pool}, temporary)
            temporary.replace(args.output / "best.pt")
        temporary = checkpoint_path.with_suffix(".tmp")
        torch.save({
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "averaged_model": averaged_model.state_dict() if averaged_model is not None else None,
            "scaler": scaler.state_dict(), "schedule": schedule.state_dict(),
            "cuda_rng": torch.cuda.get_rng_state(), "history": history, "classes": classes,
            "epochs": args.epochs, "pseudo_config": pseudo_config, "input_size": args.image_size,
            "training_options": training_options, "spatial_pool": args.spatial_pool,
            "robust_augmentation": args.robust_augmentation,
            "class_balance": args.class_balance,
        }, temporary)
        temporary.replace(checkpoint_path)
        if best < args.target:
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a CNN on the Kaggle images.")
    for name in ("manifest", "train_zip", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target", type=float, default=1.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--initialize-from", type=Path)
    parser.add_argument("--pseudo-archive", type=Path)
    parser.add_argument("--pseudo-predictions", type=Path)
    parser.add_argument("--pseudo-threshold", type=float, default=0.85)
    parser.add_argument("--pseudo-weight", type=float, default=0.25)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--ema-buffers", action="store_true")
    parser.add_argument("--spatial-pool", action="store_true")
    parser.add_argument("--robust-augmentation", action="store_true")
    parser.add_argument("--class-balance", type=float, default=0.0,
                        help="Exponent for inverse-frequency weighting of labeled examples")
    parser.add_argument("--image-size", type=int, choices=(80, 112, 128, 144), default=SIZE)
    args = parser.parse_args()
    if args.resume and args.initialize_from:
        parser.error("--resume and --initialize-from are mutually exclusive")
    if bool(args.pseudo_archive) != bool(args.pseudo_predictions):
        parser.error("--pseudo-archive and --pseudo-predictions must be supplied together")
    if not 0 < args.pseudo_threshold <= 1 or args.batch_size < 4:
        parser.error("Choose a threshold in (0, 1] and a batch size of at least four")
    if not math.isfinite(args.pseudo_weight) or args.pseudo_weight < 0:
        parser.error("Pseudo-label weight must be non-negative and finite")
    if not 0 <= args.class_balance <= 1:
        parser.error("Class balance must be in [0, 1]")
    if args.learning_rate is not None and (not math.isfinite(args.learning_rate) or args.learning_rate <= 0):
        parser.error("Learning rate must be positive and finite")
    if not torch.cuda.is_available():
        parser.error("A CUDA-enabled PyTorch installation and GPU are required")
    train(args)
