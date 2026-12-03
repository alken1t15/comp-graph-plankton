import argparse
import json
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile


def inspect_archive(path: Path, split: str) -> dict:
    images = []
    with ZipFile(path) as archive:
        for entry in archive.infolist():
            name = PurePosixPath(entry.filename)
            if entry.is_dir() or name.suffix.lower() not in {".jpg", ".jpeg"}:
                continue
            if name.is_absolute() or ".." in name.parts or "\\" in entry.filename:
                raise ValueError(f"Unexpected image path: {entry.filename}")
            images.append(name)

    if not images:
        raise ValueError(f"No JPEG files found in {path.name}")
    result = {"archive": path.name, "images": len(images)}
    if split == "train":
        if any(len(name.parts) < 2 for name in images):
            raise ValueError("Training images must have class directories")
        result["class_directories"] = len({name.parent.name for name in images})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect local Kaggle archives before extraction.")
    parser.add_argument("directory", type=Path)
    arguments = parser.parse_args()
    try:
        report = {
            split: inspect_archive(arguments.directory / f"{split}.zip", split)
            for split in ("train", "test")
        }
    except (OSError, ValueError, BadZipFile) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(report, indent=2))
