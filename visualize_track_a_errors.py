"""Save ground-truth/prediction overlays for high- and low-IoU validation cases."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import pandas as pd

from track_a_detector import DEFAULT_DATA_ROOT, image_path, to_xyxy, iou


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path, help="Validation CSV with id,x,y,w,h columns")
    parser.add_argument("--annotations", type=Path, default=DEFAULT_DATA_ROOT / "train.csv")
    parser.add_argument("--images", type=Path, default=DEFAULT_DATA_ROOT / "photos" / "train")
    parser.add_argument("--output-dir", type=Path, default=Path("validation_overlays"))
    parser.add_argument("--count", type=int, default=12, help="Number of worst and best cases to save")
    args = parser.parse_args()

    truth = pd.read_csv(args.annotations)
    pred = pd.read_csv(args.predictions)
    merged = truth.merge(pred, left_on="image_id", right_on="id", suffixes=("_gt", "_pred"), validate="one_to_one")
    rows = []
    for row in merged.itertuples(index=False):
        image = cv2.imread(str(image_path(args.images, str(row.image_id))))
        if image is None:
            continue
        height, width = image.shape[:2]
        gt = to_xyxy([row.x_gt, row.y_gt, row.w_gt, row.h_gt], width, height)
        box = to_xyxy([row.x_pred, row.y_pred, row.w_pred, row.h_pred], width, height)
        score = iou(gt, box)
        rows.append((score, row.image_id, image, gt, box))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    selected = [("worst", item) for item in sorted(rows, key=lambda r: r[0])[:args.count]]
    selected += [("best", item) for item in sorted(rows, key=lambda r: r[0], reverse=True)[:args.count]]
    for category, (score, image_id, image, gt, box) in selected:
        canvas = image.copy()
        cv2.rectangle(canvas, (gt[0], gt[1]), (gt[2], gt[3]), (0, 220, 0), 3)
        cv2.rectangle(canvas, (box[0], box[1]), (box[2], box[3]), (0, 0, 255), 3)
        cv2.putText(canvas, f"{category} IoU={score:.3f}  green=GT red=pred", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imwrite(str(args.output_dir / f"{category}_{score:.3f}_{Path(str(image_id)).stem}.jpg"), canvas)
    print(f"Saved {len(selected)} overlays from {len(rows)} matched validation images to {args.output_dir}")


if __name__ == "__main__":
    main()
