"""Evaluate the documented SVM and its full candidate pool on 500 held-out images."""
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

from quality_ranking_experiment import boxes_and_quality, load_split
from track_a_detector import DEFAULT_DATA_ROOT, image_path, svm_candidates


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--annotations", type=Path, default=DEFAULT_DATA_ROOT / "train.csv")
    p.add_argument("--images", type=Path, default=DEFAULT_DATA_ROOT / "photos" / "train")
    p.add_argument("--validation-csv", type=Path, default=Path("quality_ranker_validation.csv"))
    p.add_argument("--limit", type=int, default=500)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if not 1 <= args.limit <= 500:
        p.error("limit must be between 1 and 500")
    saved = joblib.load(args.model_dir / "svm.joblib")
    config = saved["config"]
    if config["annotation_sha256"] != hashlib.sha256(args.annotations.read_bytes()).hexdigest():
        raise ValueError("Annotations do not match the model training data")
    if config["validation_csv_sha256"] != hashlib.sha256(args.validation_csv.read_bytes()).hexdigest():
        raise ValueError("Validation IDs do not match the model split")
    _, validation, heldout = load_split(args.annotations, args.validation_csv, config["seed"], 1)
    manifest = set(pd.read_csv(args.model_dir / "svm_train_users.csv", dtype=str).user_id)
    if manifest != set(saved["train_users"]) or manifest & heldout:
        raise ValueError("Training person manifest does not match model or overlaps held-out people")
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
    with predictions_path.open(mode, encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=["id", "user_id", "iou", "best_candidate_iou",
                                                 "candidate_count", "overlaps_hand", "x1", "y1", "x2", "y2"])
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
                boxes, scores = svm_candidates(image, saved["model"])
                _, quality, overlap = boxes_and_quality(image, group, boxes)
                index = int(np.argmax(scores))
                row = {"id": name, "user_id": group.user_id.iloc[0], "iou": float(quality[index]),
                       "best_candidate_iou": float(quality.max()), "candidate_count": len(boxes),
                       "overlaps_hand": bool(overlap[index]),
                       **dict(zip(("x1", "y1", "x2", "y2"), map(int, boxes[index])))}
                writer.writerow(row)
                out.flush()
                rows.append(row)
                if n % 25 == 0:
                    print(f"Evaluated {n}/{args.limit} images", flush=True)
    result = pd.read_csv(predictions_path).drop_duplicates("id") if args.resume else pd.DataFrame(rows)
    summary = {"images": len(result), "mean_iou": float(result.iou.mean()),
               "detection_iou_ge_0_50": float((result.iou >= .5).mean()),
               "detection_iou_ge_0_75": float((result.iou >= .75).mean()),
               "mean_best_candidate_iou": float(result.best_candidate_iou.mean()),
               "candidate_recall_0_50": float((result.best_candidate_iou >= .5).mean()),
               "candidate_recall_0_75": float((result.best_candidate_iou >= .75).mean()),
               "no_annotated_hand_overlap": float((~result.overlaps_hand).mean()),
               "face_false_positives": "unavailable: face annotations are not provided"}
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
