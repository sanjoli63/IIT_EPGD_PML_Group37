"""Compare fixed classical candidate generators on the same held-out images."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from evaluate_candidate_recall import sliding_proposals
from quality_ranking_experiment import boxes_and_quality, load_split
from track_a_detector import DEFAULT_DATA_ROOT, DETECTION_SHAPES, image_path


def contour_boxes(image, kind):
    if kind == "edge":
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        mask = cv2.Canny(gray, 50, 150)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    elif kind == "colour":
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        ycc = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
        h, s, v = cv2.split(hsv)
        _, cr, cb = cv2.split(ycc)
        mask = np.uint8((((h < 25) | (h > 160)) & (s > 20) & (s < 230) & (v > 35)
                         & (cr > 125) & (cr < 190) & (cb > 70) & (cb < 145)) * 255)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    else:
        raise ValueError(f"Unknown contour method: {kind}")
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    height, width = image.shape[:2]
    boxes = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if .001 * width * height <= w * h <= .35 * width * height and .2 < w / h < 4:
            margin_x, margin_y = int(.08 * w), int(.08 * h)
            boxes.append((max(0, x - margin_x), max(0, y - margin_y),
                          min(width, x + w + margin_x), min(height, y + h + margin_y)))
    return boxes


def best_quality(image, group, proposals):
    if not proposals:
        return 0.0
    _, quality, _ = boxes_and_quality(image, group, np.asarray(proposals, dtype=np.int32))
    return float(quality.max())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=DEFAULT_DATA_ROOT / "train.csv")
    parser.add_argument("--images", type=Path, default=DEFAULT_DATA_ROOT / "photos" / "train")
    parser.add_argument("--validation-csv", type=Path, default=Path("quality_ranker_validation.csv"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--methods", nargs="+",
                        choices=("multi_scale_square", "multi_scale_aspect",
                                 "dense_multi_scale_aspect", "edge_contours",
                                 "colour_contours", "selective_search_fast"),
                        default=("multi_scale_square", "multi_scale_aspect",
                                 "dense_multi_scale_aspect", "edge_contours", "colour_contours"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.limit <= 500:
        parser.error("limit must be between 1 and 500")
    _, validation, _ = load_split(args.annotations, args.validation_csv, args.seed, 1)
    available = hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "segmentation")
    if "selective_search_fast" in args.methods and not available:
        raise RuntimeError("Selective search requires opencv-contrib-python with ximgproc")
    args.output_dir.mkdir(parents=True, exist_ok=args.resume)
    completed = set()
    predictions_path = args.output_dir / "per_image.csv"
    if args.resume and predictions_path.exists():
        completed = set(pd.read_csv(predictions_path, dtype={"id": str}).set_index("id").index)
        mode = "a"
    else:
        mode = "x"
    cv2.setNumThreads(1)
    rows = []
    with predictions_path.open(mode, encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=["id", "user_id", "method", "candidate_count", "best_iou"])
        if mode == "x":
            writer.writeheader()
        for n, group in enumerate(validation[:args.limit], 1):
            name = group.image_id.iloc[0]
            if name in completed:
                continue
            image = cv2.imread(str(image_path(args.images, name)))
            if image is None:
                raise FileNotFoundError(f"Unreadable validation image: {name}")
            square_shapes = tuple(shape for shape in DETECTION_SHAPES if shape[0] == shape[1])
            for method in dict.fromkeys(args.methods):
                if method == "multi_scale_square":
                    boxes = sliding_proposals(image, 80, 1.25, square_shapes)
                elif method == "multi_scale_aspect":
                    boxes = sliding_proposals(image, 80, 1.25, DETECTION_SHAPES)
                elif method == "dense_multi_scale_aspect":
                    boxes = sliding_proposals(image, 40, 1.25, DETECTION_SHAPES)
                elif method == "edge_contours":
                    boxes = contour_boxes(image, "edge")
                elif method == "colour_contours":
                    boxes = contour_boxes(image, "colour")
                else:
                    search = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
                    search.setBaseImage(image)
                    search.switchToSelectiveSearchFast()
                    boxes = [(x, y, x + w, y + h) for x, y, w, h in search.process()]
                row = {"id": name, "user_id": group.user_id.iloc[0], "method": method,
                       "candidate_count": len(boxes), "best_iou": best_quality(image, group, boxes)}
                writer.writerow(row)
                rows.append(row)
            output.flush()
            if n % 25 == 0:
                print(f"Measured {n}/{args.limit} images", flush=True)
    result = (pd.read_csv(predictions_path).drop_duplicates(["id", "method"])
              if args.resume else pd.DataFrame(rows))
    summary = {}
    for method, group in result.groupby("method"):
        summary[method] = {"images": len(group), "mean_best_iou": float(group.best_iou.mean()),
                           "recall_0_50": float((group.best_iou >= .5).mean()),
                           "recall_0_75": float((group.best_iou >= .75).mean()),
                           "mean_candidates": float(group.candidate_count.mean())}
    report = {"metrics": summary, "validation_images": args.limit, "split_seed": args.seed,
              "selective_search": "evaluated" if "selective_search_fast" in args.methods else "not requested",
              "coarse_to_fine": "not evaluated; requires detector-scored seeds",
              "interpretation": "Best candidate IoU is an oracle upper bound, not a detection score."}
    (args.output_dir / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
