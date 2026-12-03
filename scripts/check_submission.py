import argparse
import csv
import math
from pathlib import Path


def read_table(path: Path, *, check_probabilities: bool = False) -> tuple[list[str], dict[str, None]]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.reader(file)
        header = next(reader, [])
        if len(header) < 2 or header[0] != "image" or len(set(header)) != len(header):
            raise ValueError(f"{path.name}: invalid submission header")
        rows = {}
        for row in reader:
            if len(row) != len(header) or not row[0] or row[0] in rows:
                raise ValueError(f"{path.name}: invalid row at line {reader.line_num}")
            if check_probabilities:
                validate_probabilities(row[0], row[1:])
            rows[row[0]] = None
        if not rows:
            raise ValueError(f"{path.name}: no image rows")
    return header, rows


def validate_probabilities(image_id: str, values: list[str]) -> None:
    try:
        probabilities = [float(value) for value in values]
    except ValueError as error:
        raise ValueError(f"{image_id}: expected numeric probabilities") from error
    if not all(math.isfinite(value) and 0 <= value <= 1 for value in probabilities):
        raise ValueError(f"{image_id}: probability outside [0, 1]")
    if not math.isclose(math.fsum(probabilities), 1.0, rel_tol=0, abs_tol=1e-6):
        raise ValueError(f"{image_id}: probabilities must sum to 1")


def validate_submission(sample: Path, prediction: Path) -> int:
    expected_header, expected_rows = read_table(sample)
    actual_header, actual_rows = read_table(prediction, check_probabilities=True)
    if actual_header != expected_header:
        raise ValueError("Prediction columns must match the sample in name and order")
    missing = expected_rows.keys() - actual_rows.keys()
    unexpected = actual_rows.keys() - expected_rows.keys()
    if missing or unexpected:
        raise ValueError(f"Image IDs differ: {len(missing)} missing, {len(unexpected)} unexpected")
    return len(actual_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate a prediction CSV against the Kaggle sample.")
    parser.add_argument("sample", type=Path)
    parser.add_argument("prediction", type=Path)
    arguments = parser.parse_args()
    try:
        count = validate_submission(arguments.sample, arguments.prediction)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"{error}\n")
    print(f"Validated {count} image predictions.")
