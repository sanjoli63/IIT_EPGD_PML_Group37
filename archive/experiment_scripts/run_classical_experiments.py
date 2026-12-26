"""Compare permitted classical Track A proposal methods on one fixed validation set."""

import argparse
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd

from track_a_detector import DEFAULT_DATA_ROOT, detect, image_path, iou, tighten_box, to_xyxy


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="track_a_hog_linearsvc_validation.joblib")
    parser.add_argument("--limit", type=int, default=50, help="Number of fixed validation images")
    parser.add_argument("--output", default="classical_experiment_results.csv")
    parser.add_argument(
        "--methods",
        default="hsv_threshold,hsv_morphology,ycrcb_morphology,combined_morphology",
        help="Comma-separated methods; include hog_only or hog_plus_combined for expensive sliding-window tests",
    )
    args = parser.parse_args()

    train = pd.read_csv(DEFAULT_DATA_ROOT / "train.csv")
    previous = Path("validation_fast.csv")
    if previous.exists():
        ids = pd.read_csv(previous)["id"].astype(str).head(args.limit).tolist()
        truth = train[train.image_id.astype(str).isin(ids)].copy()
        truth["order"] = truth.image_id.astype(str).map({value: i for i, value in enumerate(ids)})
        truth = truth.sort_values("order")
    else:
        truth = train.head(args.limit).copy()

    model = joblib.load(args.model)
    all_methods = {
        "hog_only": (True, "none", True),
        "hsv_threshold": (False, "hsv", False),
        "hsv_morphology": (False, "hsv", True),
        "ycrcb_morphology": (False, "ycrcb", True),
        "combined_morphology": (False, "combined", True),
        "hog_plus_combined": (True, "combined", True),
    }
    methods = {name: all_methods[name] for name in args.methods.split(",") if name in all_methods}
    if not methods:
        raise ValueError("No valid methods selected")
    results = []
    image_dir = DEFAULT_DATA_ROOT / "photos" / "train"
    for name, (sliding, proposal, morphology) in methods.items():
        scores = []
        for row in truth.itertuples(index=False):
            img = cv2.imread(str(image_path(image_dir, str(row.image_id))))
            if img is None:
                continue
            predicted = detect(model, img, sliding, proposal, morphology)
            if predicted is None:
                scores.append(0.0)
                continue
            predicted = tighten_box(predicted, 0.833)
            actual = to_xyxy([row.x, row.y, row.w, row.h], img.shape[1], img.shape[0])
            scores.append(iou(predicted, actual))
        values = np.asarray(scores)
        result = {
            "method": name,
            "images": len(values),
            "mean_iou": float(values.mean()) if len(values) else 0.0,
            "iou_ge_0_50": float(np.mean(values >= 0.50)) if len(values) else 0.0,
            "iou_ge_0_75": float(np.mean(values >= 0.75)) if len(values) else 0.0,
        }
        results.append(result)
        print(result)
    pd.DataFrame(results).to_csv(args.output, index=False)
    print(f"Saved experiment results to {args.output}")


if __name__ == "__main__":
    main()
