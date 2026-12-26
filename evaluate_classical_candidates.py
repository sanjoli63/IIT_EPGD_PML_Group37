"""Evaluate hand/background classification and SVM-seeded local refinement."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from evaluate_person_baseline import svm_candidates
from quality_ranking_experiment import boxes_and_quality, load_split
from track_a_detector import DEFAULT_DATA_ROOT, feature, image_path
from train_track_a_hard_negative import classifier_feature
from train_track_a_box_regressor import apply_delta


def local_boxes(box, image_shape):
    height, width = image_shape[:2]
    x1, y1, x2, y2 = map(float, box)
    bw, bh = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    result = set()
    for dx in (-.15, 0., .15):
        for dy in (-.15, 0., .15):
            for sx in (.8, 1., 1.2):
                for sy in (.8, 1., 1.2):
                    ncx, ncy = cx + dx * bw, cy + dy * bh
                    candidate = (max(0, int(ncx - sx * bw / 2)),
                                 max(0, int(ncy - sy * bh / 2)),
                                 min(width, int(ncx + sx * bw / 2)),
                                 min(height, int(ncy + sy * bh / 2)))
                    if candidate[2] > candidate[0] and candidate[3] > candidate[1]:
                        result.add(candidate)
    return np.asarray(sorted(result), dtype=np.int32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--classifier-dir", type=Path, required=True)
    parser.add_argument("--regressor-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, default=DEFAULT_DATA_ROOT / "train.csv")
    parser.add_argument("--images", type=Path, default=DEFAULT_DATA_ROOT / "photos" / "train")
    parser.add_argument("--validation-csv", type=Path, default=Path("quality_ranker_validation.csv"))
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.limit <= 500 or args.top_k < 1:
        parser.error("limit must be 1..500 and top-k must be positive")
    baseline_path = args.baseline_dir / "svm.joblib"
    baseline = joblib.load(baseline_path)
    classifier = joblib.load(args.classifier_dir / "classifier.joblib")
    config = baseline["config"]
    if classifier["config"]["baseline_sha256"] != hashlib.sha256(baseline_path.read_bytes()).hexdigest():
        raise ValueError("Classifier was trained with a different baseline model")
    if config["annotation_sha256"] != hashlib.sha256(args.annotations.read_bytes()).hexdigest():
        raise ValueError("Annotations do not match training")
    if config["validation_csv_sha256"] != hashlib.sha256(args.validation_csv.read_bytes()).hexdigest():
        raise ValueError("Validation IDs do not match training")
    _, validation, heldout = load_split(args.annotations, args.validation_csv, config["seed"], 1)
    if set(classifier["train_users"]) != set(baseline["train_users"]) or set(baseline["train_users"]) & heldout:
        raise ValueError("Training people are not identical and disjoint from validation people")
    regressor = None
    if args.regressor_dir:
        regressor = joblib.load(args.regressor_dir / "regressor.joblib")
        if regressor["config"]["baseline_sha256"] != hashlib.sha256(baseline_path.read_bytes()).hexdigest():
            raise ValueError("Regressor was trained with a different baseline model")
        if not set(regressor["train_users"]).issubset(set(baseline["train_users"])) or set(regressor["train_users"]) & heldout:
            raise ValueError("Regressor training people overlap held-out people")
    args.output_dir.mkdir(parents=True, exist_ok=args.resume)
    completed = set()
    predictions_path = args.output_dir / "predictions.csv"
    if args.resume and predictions_path.exists():
        completed = set(pd.read_csv(predictions_path, dtype={"id": str}).id)
        mode = "a"
        print(f"Resuming: {len(completed)} held-out images already evaluated", flush=True)
    else:
        mode = "x"
    cv2.setNumThreads(1)
    rows = []
    with predictions_path.open(mode, encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=["id", "user_id", "method", "iou", "candidate_recall_iou",
                                                    "overlaps_hand", "x1", "y1", "x2", "y2"])
        if mode == "x":
            writer.writeheader()
        with threadpool_limits(limits=1):
            for n, group in enumerate(validation[:args.limit], 1):
                name = group.image_id.iloc[0]
                if name in completed:
                    continue
                image = cv2.imread(str(image_path(args.images, name)))
                if image is None:
                    raise FileNotFoundError(f"Unreadable validation image: {name}")
                boxes, scores = svm_candidates(image, baseline["model"])
                _, q, _ = boxes_and_quality(image, group, boxes)
                seed = int(np.argmax(scores))
                top = np.argsort(scores, kind="stable")[-args.top_k:]
                vectors = [classifier_feature(image[y1:y2, x1:x2]) for x1, y1, x2, y2 in boxes[top]]
                rich_index = top[int(np.argmax(classifier["model"].decision_function(np.asarray(vectors))))]
                fine = local_boxes(boxes[seed], image.shape)
                fine_vectors = [feature(image[y1:y2, x1:x2], "hog") for x1, y1, x2, y2 in fine]
                fine_index = int(np.argmax(baseline["model"].decision_function(np.asarray(fine_vectors))))
                _, fine_q, _ = boxes_and_quality(image, group, fine)
                selections = [
                    ("svm", boxes[seed], float(q.max())),
                    ("hard_negative_classifier_top_k", boxes[rich_index], float(q[top].max())),
                    ("coarse_to_fine", fine[fine_index], max(float(q.max()), float(fine_q.max()))),
                ]
                if regressor is not None:
                    for label, index, oracle in (("svm_regressed", seed, float(q.max())),
                                                 ("hard_negative_regressed", rich_index, float(q[top].max()))):
                        x1, y1, x2, y2 = boxes[index]
                        vector = classifier_feature(image[y1:y2, x1:x2])
                        delta = regressor["model"].predict(np.asarray([vector]))[0]
                        corrected = np.asarray(apply_delta(boxes[index], delta, image.shape))
                        selections.append((label, corrected, oracle))
                for method, box, oracle in selections:
                    _, quality, overlap = boxes_and_quality(image, group, np.asarray([box]))
                    row = {"id": name, "user_id": group.user_id.iloc[0], "method": method,
                           "iou": float(quality[0]), "candidate_recall_iou": oracle,
                           "overlaps_hand": bool(overlap[0]),
                           **dict(zip(("x1", "y1", "x2", "y2"), map(int, box)))}
                    rows.append(row)
                    writer.writerow(row)
                output.flush()
                if n % 25 == 0:
                    print(f"Evaluated {n}/{args.limit} images", flush=True)
    result = (pd.read_csv(predictions_path).drop_duplicates(["id", "method"])
              if args.resume else pd.DataFrame(rows))
    metrics = {}
    for method, group in result.groupby("method"):
        metrics[method] = {"images": len(group), "mean_iou": float(group.iou.mean()),
                           "iou_ge_0_50": float((group.iou >= .5).mean()),
                           "iou_ge_0_75": float((group.iou >= .75).mean()),
                           "mean_oracle_iou": float(group.candidate_recall_iou.mean()),
                           "candidate_recall_0_50": float((group.candidate_recall_iou >= .5).mean()),
                           "candidate_recall_0_75": float((group.candidate_recall_iou >= .75).mean()),
                           "no_annotated_hand_overlap": float((~group.overlaps_hand).mean())}
    report = {"metrics": metrics, "top_k": args.top_k,
              "coarse_to_fine": "Refines the SVM top-1 box with local shifts and scale changes.",
              "hard_negative_classifier": "Scores the SVM top-k boxes; recall is measured on that same pool.",
              "regression_recall": "Candidate recall for regressed methods refers to the pre-regression pool.",
              "face_false_positives": "unavailable without face annotations"}
    (args.output_dir / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
