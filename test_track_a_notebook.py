import json
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern

import track_a_detector


class NotebookDetectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).with_name("track_a_kaggle_inference.ipynb")
        notebook = json.loads(path.read_text(encoding="utf-8"))
        cls.namespace = {
            "np": np, "cv2": cv2, "hog": hog,
            "local_binary_pattern": local_binary_pattern,
        }
        detector_cell = next(cell for cell in notebook["cells"]
                             if cell["cell_type"] == "code"
                             and "def feature(crop, mode='hog')" in "".join(cell["source"]))
        exec("".join(detector_cell["source"]), cls.namespace)

    def test_notebook_features_match_shared_detector(self):
        image = np.random.default_rng(42).integers(0, 256, (50, 70, 3), dtype=np.uint8)
        for mode in ("hog", "rich"):
            with self.subTest(mode=mode):
                np.testing.assert_array_equal(
                    self.namespace["feature"](image, mode), track_a_detector.feature(image, mode))
        np.testing.assert_array_equal(
            self.namespace["classifier_feature"](image), track_a_detector.classifier_feature(image))

    def test_notebook_selection_matches_shared_detector(self):
        image = np.zeros((10, 10, 3), dtype=np.uint8)
        image[:, :, 0] = np.arange(10)
        boxes = np.asarray([[0, 0, 1, 2], [1, 0, 2, 2], [2, 0, 3, 2]])
        scores = np.asarray([.7, .9, .8])

        class Classifier:
            def decision_function(self, vectors):
                return vectors[:, 0]

        class Regressor:
            def predict(self, vectors):
                return np.zeros((len(vectors), 4))

        def fake_feature(crop):
            return np.asarray([crop[0, 0, 0]])

        with patch.dict(self.namespace, {"svm_candidates": lambda *args: (boxes, scores),
                                         "classifier_feature": fake_feature}), \
                patch.object(track_a_detector, "svm_candidates", return_value=(boxes, scores)), \
                patch.object(track_a_detector, "classifier_feature", side_effect=fake_feature):
            expected = track_a_detector.detect_classical(image, object(), Classifier(), Regressor(), top_k=2)
            actual = self.namespace["detect_classical"](image, object(), Classifier(), Regressor(), 80, 1.25, 2)
        self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
