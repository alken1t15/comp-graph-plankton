import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from scripts.extract_features import export_features
from scripts.make_fixture import make_fixture
from scripts.run_experiment import run


class ExperimentTest(unittest.TestCase):
    def test_runs_and_keeps_copies_together(self):
        with TemporaryDirectory() as temporary:
            fixture = Path(temporary)
            make_fixture(fixture)
            original = fixture / "raw/train/round/train_round.jpg"
            duplicate = original.with_name("copy.jpg")
            duplicate.write_bytes(original.read_bytes())
            output = fixture / "run"
            result = run(fixture / "raw", fixture / "sampleSubmission.csv", output, 42)
            self.assertEqual(result["audit"]["duplicate_groups"], 1)
            self.assertEqual(result["random_forest"]["submission_images"], 1)
            with (output / "manifest.csv").open(newline="", encoding="utf-8") as file:
                splits = {Path(row["path"]).name: row["split"] for row in csv.DictReader(file)}
            self.assertEqual(splits[duplicate.name], splits[original.name])
            self.assertTrue((output / "forest/random_forest.joblib").is_file())
            for split in ("train", "test"):
                with ZipFile(fixture / f"{split}.zip", "w") as archive:
                    for path in (fixture / "raw" / split).rglob("*.jpg"):
                        archive.write(path, path.relative_to(fixture / "raw").as_posix())
            archive_features = output / "archive_features.csv"
            export_features(output / "manifest.csv", fixture / "raw", archive_features, fixture)
            self.assertEqual(archive_features.read_bytes(), (output / "features.csv").read_bytes())
