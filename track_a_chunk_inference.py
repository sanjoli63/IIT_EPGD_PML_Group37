"""Portable, checkpointed inference and submission merging for Track A."""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import hashlib
import json
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import track_a_detector

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
COLUMNS = ["id", "x", "y", "w", "h"]
_worker_model = None
_worker_mode = None
_worker_config = None
_worker_classifier = None
_worker_regressor = None
_thread_limits = None


def image_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Image directory not found: {directory}")
    files = sorted((p for p in directory.iterdir()
                    if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES),
                   key=lambda p: p.name)
    if not files:
        raise ValueError(f"No images found in {directory}")
    if len({p.stem for p in files}) != len(files):
        raise ValueError("Image IDs must be unique, even across different extensions")
    return files


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def stable_hash(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode("utf-8")).hexdigest()


def validate_prediction_frame(frame: pd.DataFrame, expected_ids: set[str] | None = None) -> None:
    if frame.columns.tolist() != COLUMNS:
        raise ValueError(f"Submission columns must be exactly {COLUMNS}")
    if frame["id"].isna().any() or frame["id"].astype(str).duplicated().any():
        raise ValueError("Submission contains missing or duplicate IDs")
    numeric = frame[["x", "y", "w", "h"]].apply(pd.to_numeric, errors="raise")
    values = numeric.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Submission contains non-finite coordinates")
    if ((numeric < 0).any().any() or (numeric[["w", "h"]] <= 0).any().any()
            or (numeric["x"] + numeric["w"] > 1.000001).any()
            or (numeric["y"] + numeric["h"] > 1.000001).any()):
        raise ValueError("Submission contains invalid normalized boxes")
    if expected_ids is not None:
        actual = set(frame.id.astype(str))
        if actual != expected_ids:
            raise ValueError(f"Missing IDs: {sorted(expected_ids - actual)[:5]}; "
                             f"unexpected IDs: {sorted(actual - expected_ids)[:5]}")


def _init_worker(model_path: str, config: dict, classifier_path: str | None = None,
                 regressor_path: str | None = None) -> None:
    global _worker_model, _worker_mode, _worker_config, _worker_classifier, _worker_regressor, _thread_limits
    cv2.setNumThreads(1)
    _thread_limits = threadpool_limits(limits=1)
    artifact = joblib.load(model_path)
    if not isinstance(artifact, dict) or "model" not in artifact or "config" not in artifact:
        raise ValueError("Model must contain the trained model and feature configuration")
    _worker_model = artifact["model"]
    _worker_mode = artifact["config"].get("feature_mode")
    if _worker_mode not in ("hog", "rich"):
        raise ValueError(f"Unsupported model feature mode: {_worker_mode}")
    _worker_config = config
    _worker_classifier = _worker_regressor = None
    if classifier_path is not None and regressor_path is not None:
        if _worker_mode != "hog" or "train_users" not in artifact:
            raise ValueError("Classical ranking requires the documented HOG baseline and training-person provenance")
        classifier = joblib.load(classifier_path)
        regressor = joblib.load(regressor_path)
        baseline_hash = digest(Path(model_path))
        for name, saved in (("classifier", classifier), ("regressor", regressor)):
            if (not isinstance(saved, dict) or "model" not in saved or "train_users" not in saved
                    or saved.get("config", {}).get("baseline_sha256") != baseline_hash):
                raise ValueError(f"Incompatible {name}: baseline model or provenance does not match")
        people = set(artifact["train_users"])
        if set(classifier["train_users"]) != people or not set(regressor["train_users"]).issubset(people):
            raise ValueError("Classifier or regressor training people do not match the baseline provenance")
        _worker_classifier = classifier["model"]
        _worker_regressor = regressor["model"]


def _predict_image(path: Path) -> dict:
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"Unreadable image: {path}")
    if _worker_classifier is not None:
        box = track_a_detector.detect_classical(
            image, _worker_model, _worker_classifier, _worker_regressor,
            stride=_worker_config["stride"], pyramid=_worker_config["pyramid"],
            top_k=_worker_config["top_k"])
    else:
        box = track_a_detector.detect(
            _worker_model, image, feature_mode=_worker_mode, stride=_worker_config["stride"],
            pyramid_scale=_worker_config["pyramid"], refine=False, regressor=None,
            quality_regressor=None, use_quality_ranking=False)
    if box is None:
        raise ValueError(f"No candidate box generated for {path}")
    if _worker_config["box_shrink"] < 1:
        box = track_a_detector.tighten_box(box, _worker_config["box_shrink"])
    height, width = image.shape[:2]
    return {"id": path.stem, "x": box[0] / width, "y": box[1] / height,
            "w": (box[2] - box[0]) / width, "h": (box[3] - box[1]) / height}


def infer_chunk(model_path: Path, test_dir: Path, output: Path, chunk_index: int,
                chunk_size: int, checkpoint_every: int, stride: int, pyramid: float,
                config_name: str = "default", annotations: Path | None = None,
                *, workers: int = 1, resume: bool = False, box_shrink: float = 1.0,
                classifier_path: Path | None = None, regressor_path: Path | None = None,
                top_k: int = 100) -> dict:
    if chunk_index < 0 or chunk_size < 1 or checkpoint_every < 1 or stride < 1 or workers < 1 or top_k < 1:
        raise ValueError("Chunk index must be non-negative; sizes, stride and workers must be positive")
    if not np.isfinite(pyramid) or pyramid <= 1 or not 0 < box_shrink <= 1:
        raise ValueError("Pyramid must be > 1 and box shrink must be in (0, 1]")
    if annotations is not None:
        raise ValueError("This inference utility does not evaluate annotations; use a validation script")
    if (classifier_path is None) != (regressor_path is None):
        raise ValueError("Provide both classifier and regressor, or neither")
    if classifier_path is not None and box_shrink != 1.0:
        raise ValueError("The evaluated classifier/regressor pipeline requires box_shrink=1.0")
    files = image_files(test_dir)
    selected = files[chunk_index * chunk_size:(chunk_index + 1) * chunk_size]
    if not selected:
        raise ValueError(f"Chunk {chunk_index} is outside the test set")
    expected = {p.stem for p in selected}
    config = {"stride": stride, "pyramid": pyramid, "box_shrink": box_shrink,
              "pipeline": "hard_negative_regressed" if classifier_path is not None else "svm",
              "top_k": top_k, "name": config_name}
    run_signature = stable_hash({"model": digest(model_path), "config": config,
                                 "classifier": digest(classifier_path) if classifier_path is not None else None,
                                 "regressor": digest(regressor_path) if regressor_path is not None else None,
                                 "detector_source": digest(Path(track_a_detector.__file__)),
                                 "inference_source": digest(Path(__file__)),
                                 "images": [p.name for p in files]})
    signature = stable_hash({"run": run_signature, "chunk": chunk_index, "size": chunk_size})
    output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = output.with_name(output.name + ".checkpoint.json")
    report_path = output.with_name(output.name + ".meta.json")
    legacy = output.with_name(output.name + ".partial.csv")
    if legacy.exists():
        raise ValueError(f"Legacy checkpoint {legacy} needs manual inspection before resuming")
    rows = []
    if output.exists():
        if not resume or not report_path.is_file():
            raise FileExistsError(f"Output already exists or lacks metadata: {output}")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report.get("signature") != signature:
            raise ValueError("Existing output was produced by a different model, source or input set")
        if report.get("output_sha256") != digest(output):
            raise ValueError("Existing output does not match its metadata")
        validate_prediction_frame(pd.read_csv(output, dtype={"id": str}), expected)
        return report
    if checkpoint.exists():
        if not resume:
            raise FileExistsError(f"Checkpoint exists; use --resume: {checkpoint}")
        state = json.loads(checkpoint.read_text(encoding="utf-8"))
        if state.get("signature") != signature or state.get("expected_count") != len(selected):
            raise ValueError("Checkpoint does not match model, source, chunk, or image set")
        rows = state["rows"]
        if rows:
            validate_prediction_frame(pd.DataFrame(rows, columns=COLUMNS))
            if not set(row["id"] for row in rows).issubset(expected):
                raise ValueError("Checkpoint contains unexpected image IDs")
    elif resume:
        print("No checkpoint found; starting chunk from the beginning.", flush=True)
    completed = {row["id"] for row in rows}

    def save_checkpoint() -> None:
        atomic_json(checkpoint, {"signature": signature, "expected_count": len(selected), "rows": rows})

    remaining = [p for p in selected if p.stem not in completed]
    start = time.perf_counter()
    worker_args = (str(model_path), config,
                   str(classifier_path) if classifier_path is not None else None,
                   str(regressor_path) if regressor_path is not None else None)
    try:
        if workers == 1:
            _init_worker(*worker_args)
            for path in remaining:
                rows.append(_predict_image(path))
                if len(rows) % checkpoint_every == 0:
                    save_checkpoint()
                    print(f"Chunk {chunk_index}: {len(rows)}/{len(selected)}", flush=True)
        else:
            with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                     initargs=worker_args) as executor:
                paths = iter(remaining)
                pending = {}
                for _ in range(workers * 2):
                    path = next(paths, None)
                    if path is not None:
                        pending[executor.submit(_predict_image, path)] = path
                while pending:
                    done, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        pending.pop(future)
                        rows.append(future.result())
                        if len(rows) % checkpoint_every == 0:
                            save_checkpoint()
                            print(f"Chunk {chunk_index}: {len(rows)}/{len(selected)}", flush=True)
                        path = next(paths, None)
                        if path is not None:
                            pending[executor.submit(_predict_image, path)] = path
    except Exception:
        save_checkpoint()
        raise
    frame = pd.DataFrame(rows, columns=COLUMNS)
    validate_prediction_frame(frame, expected)
    order = {p.stem: i for i, p in enumerate(selected)}
    frame = frame.sort_values("id", key=lambda ids: ids.map(order))
    save_checkpoint()
    temporary = output.with_name(output.name + ".tmp")
    frame.to_csv(temporary, index=False)
    report = {"signature": signature, "run_signature": run_signature, "chunk_index": chunk_index,
              "chunk_size": chunk_size, "images_expected": len(selected), "images_written": len(frame),
              "model_sha256": digest(model_path), "output_sha256": digest(temporary),
              "classifier_sha256": digest(classifier_path) if classifier_path is not None else None,
              "regressor_sha256": digest(regressor_path) if regressor_path is not None else None,
              "elapsed_seconds_this_run": time.perf_counter() - start}
    atomic_json(report_path, report)
    temporary.replace(output)
    checkpoint.unlink(missing_ok=True)
    return report


def merge_chunks(chunk_paths: list[Path], expected_test_dir: Path, output: Path,
                 sample_submission: Path | None = None) -> Path:
    expected = {p.stem for p in image_files(expected_test_dir)}
    frames, signatures = [], set()
    for path in chunk_paths:
        meta = path.with_name(path.name + ".meta.json")
        if not meta.is_file():
            raise FileNotFoundError(f"Missing chunk metadata: {meta}")
        report = json.loads(meta.read_text(encoding="utf-8"))
        if report.get("output_sha256") != digest(path):
            raise ValueError(f"Chunk content does not match metadata: {path}")
        signatures.add(report["run_signature"])
        frame = pd.read_csv(path, dtype={"id": str})
        validate_prediction_frame(frame)
        if len(frame) != report["images_expected"] or len(frame) != report["images_written"]:
            raise ValueError(f"Incomplete chunk: {path}")
        frames.append(frame)
    if not frames or len(signatures) != 1:
        raise ValueError("Chunks must be non-empty and use the same model and configuration")
    merged = pd.concat(frames, ignore_index=True)
    validate_prediction_frame(merged, expected)
    if sample_submission is not None:
        sample = pd.read_csv(sample_submission, dtype={"id": str})
        if sample.columns.tolist() != COLUMNS or sample["id"].isna().any() or sample["id"].duplicated().any():
            raise ValueError("Sample submission must contain the expected columns and unique nonempty IDs")
        sample_ids = sample["id"].tolist()
        if set(sample_ids) != expected:
            raise ValueError("Sample submission IDs do not match test image IDs")
    else:
        sample_ids = [p.stem for p in image_files(expected_test_dir)]
    order = {image_id: i for i, image_id in enumerate(sample_ids)}
    merged = merged.sort_values("id", key=lambda ids: ids.map(order))
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    merged.to_csv(temporary, index=False)
    temporary.replace(output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    infer = sub.add_parser("infer")
    merge = sub.add_parser("merge")
    infer.add_argument("--model", type=Path, required=True)
    infer.add_argument("--classifier", type=Path)
    infer.add_argument("--regressor", type=Path)
    infer.add_argument("--top-k", type=int, default=100)
    infer.add_argument("--test-dir", type=Path, required=True)
    infer.add_argument("--output", type=Path, required=True)
    infer.add_argument("--chunk-index", type=int, default=0)
    infer.add_argument("--chunk-size", type=int, default=1000)
    infer.add_argument("--checkpoint-every", type=int, default=100)
    infer.add_argument("--stride", type=int, default=80)
    infer.add_argument("--pyramid", type=float, default=1.25)
    infer.add_argument("--box-shrink", type=float, default=1.0)
    infer.add_argument("--workers", type=int, default=1)
    infer.add_argument("--resume", action="store_true")
    merge.add_argument("--chunks", nargs="+", type=Path, required=True)
    merge.add_argument("--test-dir", type=Path, required=True)
    merge.add_argument("--output", type=Path, required=True)
    merge.add_argument("--sample-submission", type=Path)
    args = parser.parse_args()
    if args.command == "infer":
        print(json.dumps(infer_chunk(args.model, args.test_dir, args.output, args.chunk_index,
                                   args.chunk_size, args.checkpoint_every, args.stride, args.pyramid,
                                   workers=args.workers, resume=args.resume,
                                   box_shrink=args.box_shrink, classifier_path=args.classifier,
                                   regressor_path=args.regressor, top_k=args.top_k), indent=2))
    else:
        print(f"Merged validated submission: {merge_chunks(args.chunks, args.test_dir, args.output, args.sample_submission)}")


if __name__ == "__main__":
    main()
