"""Audit Track A predictions against Kaggle sample IDs and test images."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def audit(submission: Path, sample: Path, test_dir: Path | None = None) -> int:
    expected = pd.read_csv(sample)
    actual = pd.read_csv(submission)
    required = ["id", "x", "y", "w", "h"]
    errors: list[str] = []
    if list(actual.columns) != required:
        errors.append(f"columns must be exactly {required}; found {list(actual.columns)}")
    if list(expected.columns) != required:
        errors.append(f"sample submission columns unexpected: {list(expected.columns)}")

    actual_ids = actual["id"].astype(str) if "id" in actual else pd.Series([], dtype=str)
    expected_ids = expected["id"].astype(str)
    duplicate_ids = actual_ids[actual_ids.duplicated()].unique().tolist()
    missing_ids = sorted(set(expected_ids) - set(actual_ids))
    extra_ids = sorted(set(actual_ids) - set(expected_ids))
    if duplicate_ids:
        errors.append(f"duplicate IDs: {len(duplicate_ids)}")
    if missing_ids:
        errors.append(f"missing sample IDs: {len(missing_ids)}")
    if extra_ids:
        errors.append(f"unexpected IDs: {len(extra_ids)}")

    numeric = [c for c in required[1:] if c in actual]
    if len(numeric) == 4:
        coerced = actual[numeric].apply(pd.to_numeric, errors="coerce")
        values = coerced.to_numpy(dtype=float)
        nan_rows = ~np.isfinite(values).all(axis=1)
        if nan_rows.any():
            errors.append(f"NaN/inf rows: {int(nan_rows.sum())}")
        finite = np.isfinite(values).all(axis=1)
        valid = coerced.loc[finite]
        invalid = (valid["x"] < 0) | (valid["y"] < 0) | (valid["w"] <= 0) | (valid["h"] <= 0) | (valid["x"] + valid["w"] > 1.000001) | (valid["y"] + valid["h"] > 1.000001)
        if invalid.any():
            errors.append(f"invalid/out-of-range boxes: {int(invalid.sum())}")
        zero_area = (valid["w"] <= 0) | (valid["h"] <= 0)
        if zero_area.any():
            errors.append(f"zero-area boxes: {int(zero_area.sum())}")
            if "id" in actual:
                print("Zero-area IDs:", actual.loc[valid.index[zero_area], "id"].astype(str).tolist()[:20])
        if len(valid):
            areas = valid["w"] * valid["h"]
            print("Normalized box-area quantiles:", areas.quantile([0, .1, .5, .9, 1]).round(6).to_dict())
        # Coordinates consistently bounded by 0..1 are expected normalized xywh.
        if len(valid) and (valid["x"].max() > 1 or valid["y"].max() > 1 or valid["w"].max() > 1 or valid["h"].max() > 1):
            errors.append("coordinates appear not normalized to [0, 1]")

    if test_dir:
        test_ids = {p.stem for p in test_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}}
        absent = sorted(test_ids - set(actual_ids))
        phantom = sorted(set(actual_ids) - test_ids)
        if absent:
            errors.append(f"test-image IDs omitted: {len(absent)}")
        if phantom:
            errors.append(f"IDs without test image: {len(phantom)}")

    print(f"Prediction rows: {len(actual)}; expected: {len(expected)}")
    print(f"Unique IDs: {actual_ids.nunique()}; duplicate IDs: {len(duplicate_ids)}")
    print(f"Missing IDs: {len(missing_ids)}; extra IDs: {len(extra_ids)}")
    print(f"Columns: {list(actual.columns)}")
    if errors:
        for error in errors:
            print("FAIL:", error)
        return 1
    print("PASS: row count, IDs, columns, normalized box values and image coverage are valid")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("submission", type=Path)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--test-images", type=Path)
    args = parser.parse_args()
    raise SystemExit(audit(args.submission, args.sample, args.test_images))


if __name__ == "__main__":
    main()
