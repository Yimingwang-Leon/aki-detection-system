import os
import unittest
import tempfile
from datetime import datetime

import numpy as np

from aki_detect import AKIDetector


class DummyModel:
    """Fake model with fixed probability output."""
    def __init__(self, prob=1.0):
        self.prob = prob

    def predict_proba(self, X):
        n = len(X)
        return np.array([[1 - self.prob, self.prob] for _ in range(n)])


class TestAKIDetectorMinimal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Patch load_model so we never need a real .pkl file
        cls._orig_load_model = AKIDetector.load_model
        AKIDetector.load_model = lambda self, _: DummyModel(prob=1.0)

    @classmethod
    def tearDownClass(cls):
        AKIDetector.load_model = cls._orig_load_model

    def setUp(self):
        # Create a temporary history.csv with the EXACT columns your load_history() expects:
        # mrn + creatinine_date_i + creatinine_result_i
        self.tmpdir = tempfile.TemporaryDirectory()
        self.history_path = os.path.join(self.tmpdir.name, "history.csv")

        # IMPORTANT:
        # - MRN is an integer (no leading zeros) to match your real environment
        # - Provide points so that:
        #   - last 7 days has measurements (rv1 exists)
        #   - last 48 hours has measurements (d exists)
        csv_text = "\n".join([
            "mrn,creatinine_date_1,creatinine_result_1,creatinine_date_2,creatinine_result_2,creatinine_date_3,creatinine_result_3",
            "1,2024-01-01 00:00:00,100.0,2024-01-10 00:00:00,120.0,2024-01-11 00:00:00,180.0",
        ])
        with open(self.history_path, "w", encoding="utf-8") as f:
            f.write(csv_text)

        # Build detector (model is dummy; history is our temp file)
        self.detector = AKIDetector(model_path="unused.pkl", history_path=self.history_path)

        # Use MRN as int (pandas reads "1" as int)
        self.mrn = 1

        # Provide patient info, otherwise extract_features returns None
        self.detector.update_patient_info(self.mrn, "2000-01-01", "M")

        # current_time chosen to align with our synthetic data
        self.current_time = datetime(2024, 1, 11, 0, 0, 0)

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_load_history_has_mrn(self):
        self.assertIn(self.mrn, self.detector.patient_history)
        hist = self.detector.patient_history[self.mrn]
        self.assertEqual(len(hist), 3)

    def test_extract_features_not_none(self):
        feats = self.detector.extract_features(self.mrn, self.current_time)
        self.assertIsNotNone(feats)
        # Minimal key checks (your code definitely returns these)
        for k in ["age", "sex", "c1", "rv1", "rv2", "d"]:
            self.assertIn(k, feats)

    def test_predict_aki_true_and_false(self):
        # prob=1.0 => always True (threshold is 0.2 in your code)
        self.detector.model = DummyModel(prob=1.0)
        self.assertTrue(self.detector.predict_aki(self.mrn, self.current_time))

        # prob=0.0 => always False
        self.detector.model = DummyModel(prob=0.0)
        self.assertFalse(self.detector.predict_aki(self.mrn, self.current_time))


if __name__ == "__main__":
    unittest.main()
