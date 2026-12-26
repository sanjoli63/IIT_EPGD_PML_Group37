"""Rebuild a HOG/SVM baseline with recorded person-independent provenance."""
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

from quality_ranking_experiment import load_split, boxes_and_quality
from track_a_detector import DEFAULT_DATA_ROOT, crop_with_margin, feature, image_path, to_xyxy


def random_background(image, group, rng, count):
    height, width = image.shape[:2]
    samples = []
    for _ in range(count * 50):
        if len(samples) == count:
            break
        bw = rng.randint(48, min(width, 192))
        bh = rng.randint(48, min(height, 192))
        x = rng.randint(0, width - bw)
        y = rng.randint(0, height - bh)
        box = np.array([[x, y, x + bw, y + bh]])
        _, _, overlaps = boxes_and_quality(image, group, box)
        if not overlaps[0]:
            samples.append(feature(image[y:y + bh, x:x + bw], "hog"))
    if len(samples) != count:
        raise ValueError(f"Could not sample {count} hand-free negatives for {group.image_id.iloc[0]}")
    return samples


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--annotations", type=Path, default=DEFAULT_DATA_ROOT / "train.csv")
    p.add_argument("--images", type=Path, default=DEFAULT_DATA_ROOT / "photos" / "train")
    p.add_argument("--validation-csv", type=Path, default=Path("quality_ranker_validation.csv"))
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--train-images", type=int, default=1000)
    p.add_argument("--negatives-per-image", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--C", type=float, default=.01)
    args = p.parse_args()
    if args.train_images < 1 or args.negatives_per_image < 1 or args.C <= 0:
        p.error("train-images, negatives-per-image, and C must be positive")
    train, validation, heldout = load_split(args.annotations, args.validation_csv, args.seed,
                                           args.train_images)
    users = sorted({group.user_id.iloc[0] for group in train})
    if set(users) & heldout:
        raise ValueError("Training people overlap the held-out split")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    pd.DataFrame({"user_id": users}).to_csv(args.output_dir / "svm_train_users.csv", index=False)
    pd.DataFrame({"image_id": [g.image_id.iloc[0] for g in train],
                  "user_id": [g.user_id.iloc[0] for g in train]}).to_csv(
                      args.output_dir / "svm_train_images.csv", index=False)
    pd.DataFrame({"id": [g.image_id.iloc[0] for g in validation],
                  "user_id": [g.user_id.iloc[0] for g in validation]}).to_csv(
                      args.output_dir / "validation_images.csv", index=False)
    pd.DataFrame({"user_id": sorted(heldout)}).to_csv(
        args.output_dir / "heldout_users.csv", index=False)
    config = {"seed": args.seed, "validation_person_fraction": .2,
              "training_images": args.train_images, "negatives_per_image": args.negatives_per_image,
              "feature_mode": "hog", "C": args.C, "class_weight": "balanced",
              "classifier": "StandardScaler + LinearSVC", "max_iter": 5000,
              "annotation_sha256": hashlib.sha256(args.annotations.read_bytes()).hexdigest(),
              "validation_csv_sha256": hashlib.sha256(args.validation_csv.read_bytes()).hexdigest()}
    (args.output_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    rng = random.Random(args.seed)
    vectors, labels = [], []
    cv2.setNumThreads(1)
    for number, group in enumerate(train, 1):
        name = group.image_id.iloc[0]
        image = cv2.imread(str(image_path(args.images, name)))
        if image is None:
            raise FileNotFoundError(f"Unreadable training image: {name}")
        if min(image.shape[:2]) < 48:
            raise ValueError(f"Training image is too small: {name}")
        for row in group.itertuples(index=False):
            truth = to_xyxy([row.x, row.y, row.w, row.h], image.shape[1], image.shape[0])
            if truth[2] <= truth[0] or truth[3] <= truth[1]:
                raise ValueError(f"Invalid annotation: {name}")
            vectors.append(feature(crop_with_margin(image, truth), "hog"))
            labels.append(1)
        negatives = random_background(image, group, rng, args.negatives_per_image)
        vectors.extend(negatives)
        labels.extend([0] * len(negatives))
        if number % 100 == 0:
            print(f"Extracted {number}/{len(train)} training images", flush=True)
    model = make_pipeline(StandardScaler(),
                          LinearSVC(C=args.C, class_weight="balanced", max_iter=5000,
                                    random_state=args.seed))
    with threadpool_limits(limits=1):
        model.fit(np.asarray(vectors), np.asarray(labels))
    joblib.dump({"model": model, "config": config, "train_users": users}, args.output_dir / "svm.joblib")
    print(f"Saved SVM trained on {len(train)} images and {len(users)} people", flush=True)


if __name__ == "__main__":
    main()
