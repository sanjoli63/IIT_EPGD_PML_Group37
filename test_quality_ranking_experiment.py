import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from quality_ranking_experiment import (boxes_and_quality, load_split,
                                        select_candidates, select_training_candidates)


class QualityRankingTests(unittest.TestCase):
    def test_quality_and_negatives_consider_every_hand(self):
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        annotations = pd.DataFrame([
            {"image_id": "a", "x": .1, "y": .1, "w": .2, "h": .2},
            {"image_id": "a", "x": .6, "y": .6, "w": .2, "h": .2},
        ])
        boxes = np.array([[10, 10, 30, 30], [60, 60, 80, 80],
                          [29, 29, 50, 50], [35, 35, 55, 55]])
        _, quality, overlap = boxes_and_quality(image, annotations, boxes)
        np.testing.assert_allclose(quality[:2], [1, 1])
        self.assertTrue(overlap[2])
        self.assertLess(quality[2], .05)
        chosen = select_training_candidates(np.array([1., 2., 100., 3.]), quality,
                                            overlap, random.Random(42))
        self.assertNotIn(2, chosen)
        self.assertIn(3, chosen)

    def test_all_methods_have_same_candidate_pool(self):
        selected = select_candidates(np.array([2., 1., 0.]), np.array([0., .4, .7]))
        self.assertEqual(selected, {"svm": 0, "quality": 2, "combined": 2})
        self.assertEqual(select_candidates(np.ones(2), np.array([.1, .2]))["combined"], 1)

    def test_person_split_excludes_all_sibling_images(self):
        people = [f"person{i}" for i in range(10)]
        shuffled = sorted(people)
        random.Random(42).shuffle(shuffled)
        heldout = set(shuffled[:2])
        rows = []
        for person in people:
            for i in range(250 if person in heldout else 1):
                rows.append({"image_id": f"{person}_{i}", "user_id": person,
                             "x": .1, "y": .1, "w": .2, "h": .2})
        table = pd.DataFrame(rows)
        ids = table[table.user_id.isin(heldout)].image_id
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            table.to_csv(root / "annotations.csv", index=False)
            pd.DataFrame({"id": ids}).to_csv(root / "validation.csv", index=False)
            train, validation, split = load_split(root / "annotations.csv", root / "validation.csv", 42)
        self.assertEqual(split, heldout)
        self.assertEqual(len(validation), 500)
        self.assertFalse({g.user_id.iloc[0] for g in train} & heldout)


if __name__ == "__main__":
    unittest.main()
