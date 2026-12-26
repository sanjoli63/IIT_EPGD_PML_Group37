import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import track_a_chunk_inference
import track_a_detector
from track_a_chunk_inference import digest, infer_chunk, merge_chunks, validate_prediction_frame


class ChunkInferenceTests(unittest.TestCase):
    def test_validates_exact_submission_shape_and_bounds(self):
        frame = pd.DataFrame([{"id": "a", "x": .1, "y": .2, "w": .3, "h": .4}])
        validate_prediction_frame(frame, {"a"})

    def test_rejects_duplicates_missing_extra_and_invalid_boxes(self):
        duplicate = pd.DataFrame([
            {"id": "a", "x": .1, "y": .2, "w": .3, "h": .4},
            {"id": "a", "x": .1, "y": .2, "w": .3, "h": .4},
        ])
        with self.assertRaises(ValueError):
            validate_prediction_frame(duplicate)

        invalid = pd.DataFrame([{"id": "a", "x": 0, "y": 0, "w": 0, "h": .4}])
        with self.assertRaises(ValueError):
            validate_prediction_frame(invalid)

        with self.assertRaises(ValueError):
            validate_prediction_frame(pd.DataFrame([{"id": "b", "x": .1, "y": .2, "w": .3, "h": .4}]), {"a"})

    def test_merge_rejects_duplicate_ids_across_chunks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            test_dir = root / "test"
            test_dir.mkdir()
            for name in ("a", "b"):
                (test_dir / f"{name}.jpg").write_bytes(b"")
            frame = pd.DataFrame([{"id": "a", "x": .1, "y": .2, "w": .3, "h": .4},
                                  {"id": "b", "x": .1, "y": .2, "w": .3, "h": .4}])
            chunk_a = root / "chunk_a.csv"
            chunk_b = root / "chunk_b.csv"
            frame.iloc[:1].to_csv(chunk_a, index=False)
            frame.iloc[:1].to_csv(chunk_b, index=False)
            for chunk in (chunk_a, chunk_b):
                chunk.with_name(chunk.name + ".meta.json").write_text(
                    '{"run_signature":"same","images_expected":1,"images_written":1,'
                    f'"output_sha256":"{digest(chunk)}"' + '}', encoding="utf-8")
            with self.assertRaises(ValueError):
                merge_chunks([chunk_a, chunk_b], test_dir, root / "submission.csv")

    def test_interrupted_chunk_resumes_without_repeating_completed_images(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            test_dir = root / "test"
            test_dir.mkdir()
            for name in ("a", "b"):
                (test_dir / f"{name}.jpg").write_bytes(b"image")
            model = root / "model.joblib"
            model.write_bytes(b"model")
            output = root / "chunk.csv"
            calls = []

            def failing_predict(path):
                calls.append(path.stem)
                if path.stem == "b":
                    raise ValueError("unreadable image")
                return {"id": path.stem, "x": .1, "y": .2, "w": .3, "h": .4}

            with patch("track_a_chunk_inference._init_worker"), \
                    patch("track_a_chunk_inference._predict_image", side_effect=failing_predict):
                with self.assertRaises(ValueError):
                    infer_chunk(model, test_dir, output, 0, 2, 1, 80, 1.25)
            self.assertTrue(output.with_name(output.name + ".checkpoint.json").exists())
            self.assertFalse(output.exists())

            model.write_bytes(b"different model")
            with self.assertRaises(ValueError):
                infer_chunk(model, test_dir, output, 0, 2, 1, 80, 1.25, resume=True)
            model.write_bytes(b"model")

            def successful_predict(path):
                calls.append(path.stem)
                return {"id": path.stem, "x": .1, "y": .2, "w": .3, "h": .4}

            with patch("track_a_chunk_inference._init_worker"), \
                    patch("track_a_chunk_inference._predict_image", side_effect=successful_predict):
                infer_chunk(model, test_dir, output, 0, 2, 1, 80, 1.25, resume=True)
            self.assertEqual(calls, ["a", "b", "b"])
            self.assertEqual(pd.read_csv(output).id.tolist(), ["a", "b"])

    def test_merge_uses_sample_submission_order_and_detects_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            test_dir = root / "test"
            test_dir.mkdir()
            for name in ("a", "b"):
                (test_dir / f"{name}.jpg").write_bytes(b"image")
            frame = pd.DataFrame([{"id": name, "x": .1, "y": .2, "w": .3, "h": .4}
                                  for name in ("a", "b")])
            chunk = root / "chunk.csv"
            frame.to_csv(chunk, index=False)
            chunk.with_name(chunk.name + ".meta.json").write_text(
                '{"run_signature":"same","images_expected":2,"images_written":2,'
                f'"output_sha256":"{digest(chunk)}"' + '}', encoding="utf-8")
            sample = root / "sample_submission.csv"
            frame.iloc[::-1].to_csv(sample, index=False)
            output = root / "submission.csv"
            merge_chunks([chunk], test_dir, output, sample)
            self.assertEqual(pd.read_csv(output).id.tolist(), ["b", "a"])
            chunk.write_text("changed", encoding="utf-8")
            with self.assertRaises(ValueError):
                merge_chunks([chunk], test_dir, output, sample)

    def test_rejects_boxes_extending_outside_image(self):
        frame = pd.DataFrame([{"id": "a", "x": .9, "y": .2, "w": .3, "h": .4}])
        with self.assertRaises(ValueError):
            validate_prediction_frame(frame)

    def test_fast_svm_selection_matches_standard_ranking(self):
        image = np.arange(100 * 100, dtype=np.uint16).reshape(100, 100).astype(np.uint8)
        image = np.repeat(image[:, :, None], 3, axis=2)

        class Model:
            def __init__(self, offset, constant=False):
                self.offset = offset
                self.constant = constant

            def decision_function(self, batch):
                return (np.zeros(len(batch)) if self.constant else batch[:, 0]) + self.offset

        def fake_feature(crop, mode):
            return np.array([crop.mean()])

        with patch.object(track_a_detector, "DETECTION_SHAPES", ((48, 48), (64, 64))), \
                patch.object(track_a_detector, "feature", side_effect=fake_feature), \
                patch.object(track_a_detector, "colour_proposals", return_value=[]):
            for model in (Model(0), Model(-256), Model(1, constant=True), Model(-1, constant=True)):
                with self.subTest(offset=model.offset, constant=model.constant):
                    fast = track_a_detector.detect(model, image, stride=20, pyramid_scale=2,
                                                   refine=False, use_quality_ranking=False)
                    original = track_a_detector.detect(model, image, stride=20, pyramid_scale=2,
                                                       proposal_method="hsv", refine=False,
                                                       use_quality_ranking=False)
                    self.assertEqual(fast, original)

    def test_classical_ranking_uses_top_svm_candidates_and_reuses_features(self):
        image = np.zeros((10, 10, 3), dtype=np.uint8)
        image[:, :, 0] = np.arange(10)
        boxes = np.asarray([[0, 0, 1, 2], [1, 0, 2, 2], [2, 0, 3, 2]])
        scores = np.asarray([.7, .9, .8])

        class Classifier:
            def decision_function(self, vectors):
                return vectors[:, 0]

        class Regressor:
            def predict(self, vectors):
                np.testing.assert_array_equal(vectors, [[2]])
                return np.zeros((1, 4))

        def fake_feature(crop):
            return np.asarray([crop[0, 0, 0]])

        with patch.object(track_a_detector, "svm_candidates", return_value=(boxes, scores)), \
                patch.object(track_a_detector, "classifier_feature", side_effect=fake_feature) as extract:
            result = track_a_detector.detect_classical(image, object(), Classifier(), Regressor(), top_k=2)
        self.assertEqual(result, (2, 0, 3, 2))
        self.assertEqual(extract.call_count, 2)

    def test_worker_rejects_classifier_for_a_different_baseline(self):
        baseline = {"model": object(), "config": {"feature_mode": "hog"}, "train_users": ["person"]}
        classifier = {"model": object(), "config": {"baseline_sha256": "wrong"}, "train_users": ["person"]}
        regressor = {"model": object(), "config": {"baseline_sha256": "baseline"}, "train_users": ["person"]}
        with patch.object(track_a_chunk_inference.cv2, "setNumThreads"), \
                patch.object(track_a_chunk_inference, "threadpool_limits"), \
                patch.object(track_a_chunk_inference.joblib, "load", side_effect=[baseline, classifier, regressor]), \
                patch.object(track_a_chunk_inference, "digest", return_value="baseline"):
            with self.assertRaisesRegex(ValueError, "Incompatible classifier"):
                track_a_chunk_inference._init_worker("svm.joblib", {}, "classifier.joblib", "regressor.joblib")


if __name__ == "__main__":
    unittest.main()
