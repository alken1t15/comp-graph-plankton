from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.evaluate_holdout import evaluate, sha256
from scripts.make_fixture import make_fixture
from scripts.run_experiment import run


class HoldoutTest(unittest.TestCase):
    def test_evaluates_only_holdout_with_matching_frozen_hash(self):
        with TemporaryDirectory() as temporary:
            fixture = Path(temporary)
            make_fixture(fixture)
            output = fixture / "run"
            run(fixture / "raw", fixture / "sampleSubmission.csv", output, 42)
            model = output / "forest/random_forest.joblib"
            manifest = output / "manifest.csv"
            features = output / "features.csv"
            result = evaluate(manifest, features, model, sha256(model))
            self.assertEqual(result["images"], 2)
            self.assertEqual(result["represented_classes"], 2)
            self.assertEqual(result["split"], "holdout")
            self.assertGreaterEqual(result["log_loss"], 0)
            with self.assertRaisesRegex(ValueError, "frozen hash"):
                evaluate(manifest, features, model, "0" * 64)
