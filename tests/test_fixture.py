import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from scripts.make_fixture import make_fixture


class FixtureTest(unittest.TestCase):
    def test_manifest_points_to_decodable_images(self):
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            make_fixture(output)
            with (output / "manifest.csv").open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))

            self.assertEqual(len({row["image_id"] for row in rows}), 7)
            for split in ("train", "validation", "holdout"):
                self.assertEqual(
                    {row["label"] for row in rows if row["split"] == split},
                    {"round", "elongated"},
                )
            kaggle_rows = [row for row in rows if row["split"] == "kaggle_test"]
            self.assertEqual([row["label"] for row in kaggle_rows], [""])
            with (output / "features.csv").open(newline="", encoding="utf-8") as file:
                features = list(csv.DictReader(file))
            self.assertEqual(
                [row["image_id"] for row in features],
                [row["image_id"] for row in rows],
            )
            for row in features:
                self.assertGreater(float(row["fixture_aspect_ratio"]), 0)
                self.assertGreater(float(row["fixture_gray_level"]), 0)
            with (output / "sampleSubmission.csv").open(newline="", encoding="utf-8") as file:
                reader = csv.DictReader(file)
                self.assertEqual(reader.fieldnames, ["image", "elongated", "round"])
                submission = list(reader)
            self.assertEqual(
                [row["image"] for row in submission],
                [Path(row["path"]).name for row in kaggle_rows],
            )
            for row in submission:
                self.assertAlmostEqual(float(row["elongated"]) + float(row["round"]), 1.0)
            for row in rows:
                with Image.open(output / "raw" / row["path"]) as image:
                    self.assertEqual((image.mode, image.size), ("L", (48, 48)))
                    image.load()
