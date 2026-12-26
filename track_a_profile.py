"""Profile Track A inference stages on a fixed validation subset."""
from __future__ import annotations

import argparse
import json
import time
import tracemalloc
from pathlib import Path

import cv2
import joblib
import psutil

from evaluate_person_baseline import svm_candidates
from quality_ranking_experiment import load_split
from track_a_detector import DEFAULT_DATA_ROOT, image_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("person_disjoint_svm_baseline"))
    parser.add_argument("--images", type=Path, default=DEFAULT_DATA_ROOT / "photos" / "train")
    parser.add_argument("--annotations", type=Path, default=DEFAULT_DATA_ROOT / "train.csv")
    parser.add_argument("--validation-csv", type=Path, default=Path("quality_ranker_validation.csv"))
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--output", type=Path, default=Path("track_a_runtime_profile.json"))
    args = parser.parse_args()
    if not 1 <= args.limit <= 500:
        parser.error("limit must be 1..500")
    saved = joblib.load(args.model_dir / "svm.joblib")
    config = saved["config"]
    _, validation, _ = load_split(args.annotations, args.validation_csv, config["seed"], 1)
    process = psutil.Process()
    timings = []
    peak_rss = 0
    tracemalloc.start()
    cv2.setNumThreads(1)
    for number, group in enumerate(validation[:args.limit], 1):
        name = group.image_id.iloc[0]
        start_load = time.perf_counter()
        image = cv2.imread(str(image_path(args.images, name)))
        load_time = time.perf_counter() - start_load
        if image is None:
            raise FileNotFoundError(f"Unreadable image: {name}")
        start_candidates = time.perf_counter()
        boxes, scores = svm_candidates(image, saved["model"])
        candidate_time = time.perf_counter() - start_candidates
        timings.append({"image": name, "load_seconds": load_time,
                        "candidate_seconds": candidate_time,
                        "total_seconds": load_time + candidate_time,
                        "candidate_count": len(boxes),
                        "rss_mb": process.memory_info().rss / (1024**2)})
        peak_rss = max(peak_rss, process.memory_info().rss / (1024**2))
    _, tracemalloc_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    result = {"images": args.limit,
              "mean_load_seconds": float(sum(t["load_seconds"] for t in timings) / len(timings)),
              "median_load_seconds": float(sorted(t["load_seconds"] for t in timings)[len(timings)//2]),
              "mean_candidate_seconds": float(sum(t["candidate_seconds"] for t in timings) / len(timings)),
              "median_candidate_seconds": float(sorted(t["candidate_seconds"] for t in timings)[len(timings)//2]),
              "mean_total_seconds": float(sum(t["total_seconds"] for t in timings) / len(timings)),
              "p95_total_seconds": float(sorted(t["total_seconds"] for t in timings)[int(.95*(len(timings)-1))]),
              "mean_candidate_count": float(sum(t["candidate_count"] for t in timings) / len(timings)),
              "peak_rss_mb": peak_rss,
              "python_peak_traced_mb": tracemalloc_peak / (1024**2),
              "timings": timings}
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
