import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.check_submission import validate_submission
from scripts.make_fixture import make_fixture


class SubmissionTest(unittest.TestCase):
    def test_synthetic_sample(self):
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            make_fixture(output)
            sample = output / "sampleSubmission.csv"
            self.assertEqual(validate_submission(sample, sample), 1)

    def test_rejects_bad_predictions(self):
        valid = "image,elongated,round\ncompetition_001.jpg,0.5,0.5\n"
        bad_predictions = {
            "class order": valid.replace("elongated,round", "round,elongated"),
            "image": valid.replace("competition_001.jpg", "unknown.jpg"),
            "probability": valid.replace("0.5,0.5", "nan,0.5"),
            "sum": valid.replace("0.5,0.5", "0.5,0.6"),
            "duplicate": valid + "competition_001.jpg,0.5,0.5\n",
        }
        with TemporaryDirectory() as temporary:
            sample = Path(temporary) / "sample.csv"
            prediction = Path(temporary) / "prediction.csv"
            sample.write_text(valid, encoding="utf-8")
            for case, content in bad_predictions.items():
                with self.subTest(case=case):
                    prediction.write_text(content, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        validate_submission(sample, prediction)
