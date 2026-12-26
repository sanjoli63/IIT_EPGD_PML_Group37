"""Train a classical HOG/LBP/colour/edge/shape hand-background classifier."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from evaluate_person_baseline import svm_candidates
from quality_ranking_experiment import boxes_and_quality
from track_a_detector import DEFAULT_DATA_ROOT, classifier_feature, crop_with_margin, image_path, to_xyxy


def background_boxes(image, group, rng, count):
    height, width = image.shape[:2]
    boxes = []
    for _ in range(count * 50):
        if len(boxes) == count:
            break
        bw, bh = rng.randint(48, min(width, 192)), rng.randint(48, min(height, 192))
        x, y = rng.randint(0, width - bw), rng.randint(0, height - bh)
        box = (x, y, x + bw, y + bh)
        _, _, overlap = boxes_and_quality(image, group, np.asarray([box]))
        if not overlap[0]:
            boxes.append(box)
    if len(boxes) != count:
        raise ValueError(f"Could not sample hand-free background for {group.image_id.iloc[0]}")
    return boxes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, default=DEFAULT_DATA_ROOT / "train.csv")
    parser.add_argument("--images", type=Path, default=DEFAULT_DATA_ROOT / "photos" / "train")
    parser.add_argument("--hard-negative-images", type=int, default=100)
    parser.add_argument("--hard-negatives-per-image", type=int, default=5)
    parser.add_argument("--random-negatives-per-image", type=int, default=3)
    parser.add_argument("--C", type=float, default=.01)
    args = parser.parse_args()
    if min(args.hard_negative_images, args.hard_negatives_per_image,
           args.random_negatives_per_image) < 1 or args.C <= 0:
        parser.error("Counts and C must be positive")
    saved = joblib.load(args.baseline_dir / "svm.joblib")
    config = saved["config"]
    if config["annotation_sha256"] != hashlib.sha256(args.annotations.read_bytes()).hexdigest():
        raise ValueError("Annotations do not match baseline model")
    images = pd.read_csv(args.baseline_dir / "svm_train_images.csv", dtype=str)
    people = pd.read_csv(args.baseline_dir / "svm_train_users.csv", dtype=str)
    heldout = pd.read_csv(args.baseline_dir / "heldout_users.csv", dtype=str)
    if set(people.user_id) != set(saved["train_users"]) or set(people.user_id) & set(heldout.user_id):
        raise ValueError("Baseline person manifest is invalid")
    if not set(images.user_id).issubset(set(people.user_id)) or images.image_id.duplicated().any():
        raise ValueError("Invalid training image manifest")
    if args.hard_negative_images > len(images):
        raise ValueError("Requested more mining images than the training manifest contains")
    table = pd.read_csv(args.annotations, dtype={"image_id": str, "user_id": str})
    selected = table[table.image_id.isin(set(images.image_id))]
    groups = {name: group for name, group in selected.groupby("image_id", sort=False)}
    for row in images.itertuples(index=False):
        if row.image_id not in groups or set(groups[row.image_id].user_id) != {row.user_id}:
            raise ValueError(f"Training image does not match annotation/person manifest: {row.image_id}")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    rng = random.Random(config["seed"])
    vectors, labels = [], []
    hard_count = 0
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1):
        for n, row in enumerate(images.itertuples(index=False), 1):
            group = groups[row.image_id]
            image = cv2.imread(str(image_path(args.images, row.image_id)))
            if image is None:
                raise FileNotFoundError(f"Unreadable training image: {row.image_id}")
            if min(image.shape[:2]) < 48:
                raise ValueError(f"Training image is too small: {row.image_id}")
            for hand in group.itertuples(index=False):
                truth = to_xyxy([hand.x, hand.y, hand.w, hand.h], image.shape[1], image.shape[0])
                if truth[2] <= truth[0] or truth[3] <= truth[1]:
                    raise ValueError(f"Invalid hand annotation: {row.image_id}")
                vectors.append(classifier_feature(crop_with_margin(image, truth)))
                labels.append(1)
            boxes = background_boxes(image, group, rng, args.random_negatives_per_image)
            if n <= args.hard_negative_images:
                candidates, scores = svm_candidates(image, saved["model"])
                _, _, overlaps = boxes_and_quality(image, group, candidates)
                eligible = np.flatnonzero(~overlaps)
                chosen = eligible[np.argsort(scores[eligible], kind="stable")[-args.hard_negatives_per_image:]]
                boxes.extend(map(tuple, candidates[chosen]))
                hard_count += len(chosen)
            for x1, y1, x2, y2 in boxes:
                vectors.append(classifier_feature(image[y1:y2, x1:x2]))
                labels.append(0)
            if n % 25 == 0:
                print(f"Processed {n}/{len(images)} images; mined {hard_count} hard negatives", flush=True)
        if not hard_count:
            raise ValueError("No hand-free hard negatives were mined")
        model = make_pipeline(StandardScaler(), LinearSVC(
            C=args.C, class_weight="balanced", max_iter=5000, random_state=config["seed"]))
        model.fit(np.asarray(vectors), np.asarray(labels))
    result_config = {"seed": config["seed"], "C": args.C, "features": "rich plus contour shape",
                     "training_images": len(images), "hard_negative_images": args.hard_negative_images,
                     "hard_negatives": hard_count, "random_negatives_per_image": args.random_negatives_per_image,
                     "annotation_sha256": config["annotation_sha256"],
                     "baseline_sha256": hashlib.sha256((args.baseline_dir / "svm.joblib").read_bytes()).hexdigest(),
                     "validation_csv_sha256": config["validation_csv_sha256"]}
    joblib.dump({"model": model, "config": result_config, "train_users": saved["train_users"]},
                args.output_dir / "classifier.joblib")
    people.to_csv(args.output_dir / "train_users.csv", index=False)
    (args.output_dir / "config.json").write_text(json.dumps(result_config, indent=2), encoding="utf-8")
    print(json.dumps(result_config, indent=2), flush=True)


if __name__ == "__main__":
    main()
