import random
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from quality_ranking_experiment import boxes_and_quality
from evaluate_classical_candidates import local_boxes
from track_a_person_baseline import random_background
from track_a_proposal_benchmark import best_quality, contour_boxes
from train_track_a_hard_negative import background_boxes, classifier_feature
from train_track_a_box_regressor import apply_delta, box_delta
from track_a_iou_ranker import fit_pairwise, fuse_boxes, training_sample_indices


class ClassicalBaselineTests(unittest.TestCase):
    def test_background_samples_avoid_every_annotated_hand(self):
        image = np.zeros((200, 200, 3), dtype=np.uint8)
        hands = pd.DataFrame([{"image_id": "a", "x": .1, "y": .1, "w": .2, "h": .2},
                              {"image_id": "a", "x": .7, "y": .7, "w": .2, "h": .2}])
        crops = []

        def capture(crop, mode):
            crops.append(crop.copy())
            return np.array([crop.shape[0], crop.shape[1]])

        image[20:60, 20:60] = 255
        image[140:180, 140:180] = 255
        with patch("track_a_person_baseline.feature", side_effect=capture):
            result = random_background(image, hands, random.Random(12), 5)
        self.assertEqual(len(result), 5)
        self.assertTrue(all(not crop.any() for crop in crops))

    def test_candidate_oracle_considers_multiple_hands_and_empty_pool(self):
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        hands = pd.DataFrame([{"image_id": "a", "x": .1, "y": .1, "w": .2, "h": .2},
                              {"image_id": "a", "x": .6, "y": .6, "w": .2, "h": .2}])
        self.assertEqual(best_quality(image, hands, []), 0)
        self.assertEqual(best_quality(image, hands, [(60, 60, 80, 80)]), 1)
        _, _, overlaps = boxes_and_quality(image, hands, np.array([[59, 59, 61, 61]]))
        self.assertTrue(overlaps[0])

    def test_invalid_contour_method_raises(self):
        with self.assertRaises(ValueError):
            contour_boxes(np.zeros((100, 100, 3), dtype=np.uint8), "missing")

    def test_classifier_features_and_mined_background_are_finite(self):
        image = np.zeros((200, 200, 3), dtype=np.uint8)
        hands = pd.DataFrame([{"image_id": "a", "x": .1, "y": .1, "w": .2, "h": .2},
                              {"image_id": "a", "x": .7, "y": .7, "w": .2, "h": .2}])
        boxes = np.asarray(background_boxes(image, hands, random.Random(12), 5))
        _, _, overlaps = boxes_and_quality(image, hands, boxes)
        self.assertFalse(overlaps.any())
        self.assertTrue(np.isfinite(classifier_feature(image[50:100, 50:100])).all())

    def test_local_refinement_stays_inside_image(self):
        boxes = local_boxes((0, 0, 20, 40), (100, 100, 3))
        self.assertTrue(np.all(boxes[:, :2] >= 0))
        self.assertTrue(np.all(boxes[:, 2:] <= 100))
        self.assertTrue(np.all(boxes[:, 2:] > boxes[:, :2]))
        self.assertIn((0, 0, 20, 40), {tuple(box) for box in boxes})

    def test_box_regression_round_trip_and_clipping(self):
        source = (20, 20, 60, 60)
        truth = (25, 30, 75, 70)
        prediction = apply_delta(source, box_delta(source, truth), (100, 100, 3))
        np.testing.assert_allclose(prediction, truth, atol=1)
        clipped = apply_delta((0, 0, 30, 30), [-10, -10, 5, 5], (50, 50, 3))
        self.assertTrue(0 <= clipped[0] < clipped[2] <= 50)
        self.assertTrue(0 <= clipped[1] < clipped[3] <= 50)

    def test_pairwise_model_learns_within_image_preference(self):
        features = np.asarray([[3., 1.], [0., 0.], [2., .5], [-1., 0.]])
        targets = np.asarray([.9, 0., .8, .01])
        groups = np.asarray(["image-a", "image-a", "image-b", "image-b"])
        scaler, model, count = fit_pairwise(features, targets, groups, 42)
        ranked = model.decision_function(scaler.transform(features))
        self.assertEqual(count, 4)
        self.assertGreater(ranked[0], ranked[1])
        self.assertGreater(ranked[2], ranked[3])

    def test_training_examples_include_high_medium_and_hard_negatives(self):
        quality = np.asarray([.9, .7, .4, .2, .01, 0., 0.])
        overlaps = np.asarray([True, True, True, True, False, False, False])
        scores = np.arange(len(quality), dtype=float)
        selected = training_sample_indices(quality, overlaps, scores, random.Random(42), 7)
        self.assertIn(0, selected)
        self.assertIn(2, selected)
        self.assertIn(6, selected)

    def test_box_voting_and_fusion_return_valid_boxes(self):
        boxes = np.asarray([[10, 10, 30, 30], [11, 11, 31, 31], [70, 70, 90, 90]])
        scores = np.asarray([.9, .8, .7])
        voted = fuse_boxes(boxes, scores, (100, 100, 3))
        fused = fuse_boxes(boxes, scores, (100, 100, 3), .3)
        self.assertGreater(voted[0], fused[0])
        self.assertTrue(0 <= fused[0] < fused[2] <= 100)


if __name__ == "__main__":
    unittest.main()
