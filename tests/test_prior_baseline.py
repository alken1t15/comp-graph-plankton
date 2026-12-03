import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.make_fixture import make_fixture
from scripts.prior_baseline import run_baseline


class PriorBaselineTest(unittest.TestCase):
    def test_runs_end_to_end_on_fixture(self):
        with TemporaryDirectory() as temporary:
            fixture = Path(temporary)
            make_fixture(fixture)
            report = run_baseline(
                fixture / "manifest.csv",
                fixture / "sampleSubmission.csv",
                fixture / "out" / "submission.csv",
            )
            self.assertEqual(report["train_images"], 2)
            self.assertAlmostEqual(report["validation_log_loss"], math.log(2))
            self.assertEqual(report["submission_images"], 1)
