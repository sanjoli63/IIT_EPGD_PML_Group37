"""Create an IoU/error report for a Track A validation prediction CSV."""

import argparse
from pathlib import Path

import pandas as pd

from track_a_detector import DEFAULT_DATA_ROOT, iou, to_xyxy


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", help="Validation prediction CSV")
    parser.add_argument("--output", default="validation_error_analysis.csv")
    args = parser.parse_args()

    truth = pd.read_csv(DEFAULT_DATA_ROOT / "train.csv")
    pred = pd.read_csv(args.predictions)
    merged = truth.merge(pred, left_on="image_id", right_on="id", suffixes=("_truth", "_pred"))
    records = []
    for row in merged.itertuples(index=False):
        actual = to_xyxy([row.x_truth, row.y_truth, row.w_truth, row.h_truth], 1, 1)
        predicted = to_xyxy([row.x_pred, row.y_pred, row.w_pred, row.h_pred], 1, 1)
        # Use normalized coordinates directly for the IoU calculation.
        actual = (row.x_truth, row.y_truth, row.x_truth + row.w_truth, row.y_truth + row.h_truth)
        predicted = (row.x_pred, row.y_pred, row.x_pred + row.w_pred, row.y_pred + row.h_pred)
        score = iou(actual, predicted)
        size = row.w_truth * row.h_truth
        records.append({
            "image_id": row.image_id,
            "user_id": row.user_id,
            "iou": score,
            "truth_area": size,
            "truth_aspect": row.w_truth / max(row.h_truth, 1e-9),
            "prediction_area": row.w_pred * row.h_pred,
            "error_type": "missed_or_false_positive" if score < 0.1 else "poor_localization" if score < 0.5 else "acceptable",
        })
    report = pd.DataFrame(records).sort_values("iou")
    report.to_csv(args.output, index=False)
    print(f"Saved {len(report)} image-level error records to {args.output}")
    print(report.groupby("error_type").size().to_string())
    print(report.groupby(pd.cut(report["truth_area"], bins=[0, .01, .03, .08, 1.0])).iou.mean().to_string())


if __name__ == "__main__":
    main()
