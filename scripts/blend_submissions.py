import argparse
import csv
from itertools import batched
from pathlib import Path

import numpy as np

from scripts.check_submission import validate_submission


def blend(sample: Path, original: Path, candidate: Path, output: Path, weight: float) -> int:
    if not 0 <= weight <= 1:
        raise ValueError("Candidate weight must be in [0, 1]")
    temporary = output.with_suffix(output.suffix + ".tmp")
    if {output.resolve(), temporary.resolve()} & {path.resolve() for path in (sample, original, candidate)}:
        raise ValueError("Output must differ from the input files")
    output.parent.mkdir(parents=True, exist_ok=True)
    with (
        original.open(newline="", encoding="utf-8-sig") as left,
        candidate.open(newline="", encoding="utf-8-sig") as right,
        temporary.open("w", newline="", encoding="utf-8") as file,
    ):
        left_rows, right_rows = csv.reader(left), csv.reader(right)
        header = next(left_rows)
        if header != next(right_rows):
            raise ValueError("Prediction headers differ")
        writer = csv.writer(file)
        writer.writerow(header)
        for batch in batched(zip(left_rows, right_rows, strict=True), 256):
            if any(len(row) != len(header) or len(other) != len(header) or row[0] != other[0]
                   for row, other in batch):
                raise ValueError("Prediction rows must follow the same image and class order")
            left_probs = np.asarray([row[1:] for row, _ in batch], dtype=np.float64)
            right_probs = np.asarray([row[1:] for _, row in batch], dtype=np.float64)
            for probabilities in (left_probs, right_probs):
                if (not np.isfinite(probabilities).all() or np.any(probabilities < 0)
                        or np.any(probabilities > 1)
                        or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-6, rtol=0)):
                    raise ValueError("Invalid input probabilities")
            mixed = (1 - weight) * left_probs + weight * right_probs
            writer.writerows((row[0], *probabilities) for (row, _), probabilities in zip(batch, mixed, strict=True))
    count = validate_submission(sample, temporary)
    temporary.replace(output)
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Average predictions from two existing submission files.")
    for name in ("sample", "original", "candidate", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--weight", type=float, required=True, help="Weight of the candidate CSV")
    args = parser.parse_args()
    print(f"Validated {blend(args.sample, args.original, args.candidate, args.output, args.weight)} predictions.")
