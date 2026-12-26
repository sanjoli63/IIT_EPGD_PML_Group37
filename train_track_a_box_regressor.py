"""Fit classical box corrections from training-only detector proposals."""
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
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits

from evaluate_candidate_recall import sliding_proposals
from quality_ranking_experiment import boxes_and_quality
from track_a_detector import DEFAULT_DATA_ROOT, DETECTION_SHAPES, apply_delta, image_path, to_xyxy
from train_track_a_hard_negative import classifier_feature


def box_delta(box, truth):
    bw, bh = box[2] - box[0], box[3] - box[1]
    tw, th = truth[2] - truth[0], truth[3] - truth[1]
    return [((truth[0] + truth[2]) - (box[0] + box[2])) / (2 * bw),
            ((truth[1] + truth[3]) - (box[1] + box[3])) / (2 * bh),
            np.log(tw / bw), np.log(th / bh)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, default=DEFAULT_DATA_ROOT / "train.csv")
    parser.add_argument("--images", type=Path, default=DEFAULT_DATA_ROOT / "photos" / "train")
    parser.add_argument("--train-images", type=int, default=300)
    parser.add_argument("--samples-per-image", type=int, default=10)
    args = parser.parse_args()
    if args.train_images < 1 or args.samples_per_image < 1:
        parser.error("train-images and samples-per-image must be positive")
    baseline_path = args.baseline_dir / "svm.joblib"
    baseline = joblib.load(baseline_path)
    config = baseline["config"]
    if hashlib.sha256(args.annotations.read_bytes()).hexdigest() != config["annotation_sha256"]:
        raise ValueError("Annotations do not match the baseline model")
    images = pd.read_csv(args.baseline_dir / "svm_train_images.csv", dtype=str)
    heldout = pd.read_csv(args.baseline_dir / "heldout_users.csv", dtype=str)
    if len(images) < args.train_images or images.image_id.duplicated().any():
        raise ValueError("Training manifest is too small or contains duplicate images")
    images = images.iloc[:args.train_images]
    if not set(images.user_id).issubset(set(baseline["train_users"])) or set(images.user_id) & set(heldout.user_id):
        raise ValueError("Training people are not disjoint from held-out people")
    table = pd.read_csv(args.annotations, dtype={"image_id": str, "user_id": str})
    groups = {name: group for name, group in table[table.image_id.isin(set(images.image_id))]
              .groupby("image_id", sort=False)}
    args.output_dir.mkdir(parents=True, exist_ok=False)
    rng = random.Random(config["seed"])
    vectors, targets = [], []
    cv2.setNumThreads(1)
    for n, row in enumerate(images.itertuples(index=False), 1):
        group = groups.get(row.image_id)
        if group is None or set(group.user_id) != {row.user_id}:
            raise ValueError(f"Training manifest does not match annotations: {row.image_id}")
        image = cv2.imread(str(image_path(args.images, row.image_id)))
        if image is None:
            raise FileNotFoundError(f"Unreadable training image: {row.image_id}")
        proposals = np.asarray(sliding_proposals(image, 80, 1.25, DETECTION_SHAPES), dtype=np.int32)
        if not len(proposals):
            raise ValueError(f"No proposals for training image: {row.image_id}")
        truths, quality, _ = boxes_and_quality(image, group, proposals)
        eligible = np.flatnonzero((quality >= .3) & (quality <= .8))
        chosen = rng.sample(eligible.tolist(), min(len(eligible), args.samples_per_image))
        for index in chosen:
            box = proposals[index]
            x1, y1, x2, y2 = box
            scores = [boxes_and_quality(image, group.iloc[[j]], np.asarray([box]))[1][0]
                      for j in range(len(truths))]
            truth = truths[int(np.argmax(scores))]
            vectors.append(classifier_feature(image[y1:y2, x1:x2]))
            targets.append(box_delta(box, truth))
        if n % 50 == 0:
            print(f"Processed {n}/{len(images)} images; regression samples={len(targets)}", flush=True)
    if not targets:
        raise ValueError("No matching training candidates for box regression")
    regressor = ExtraTreesRegressor(n_estimators=40, min_samples_leaf=5, max_features=.35,
                                    random_state=config["seed"], n_jobs=1)
    with threadpool_limits(limits=1):
        regressor.fit(np.asarray(vectors), np.asarray(targets))
    result_config = {"seed": config["seed"], "training_images": args.train_images,
                     "samples": len(targets), "candidate_iou_range": [.3, .8],
                     "baseline_sha256": hashlib.sha256(baseline_path.read_bytes()).hexdigest(),
                     "annotation_sha256": config["annotation_sha256"]}
    joblib.dump({"model": regressor, "config": result_config, "train_users": sorted(set(images.user_id))},
                args.output_dir / "regressor.joblib")
    (args.output_dir / "config.json").write_text(json.dumps(result_config, indent=2), encoding="utf-8")
    print(json.dumps(result_config, indent=2), flush=True)


if __name__ == "__main__":
    main()
