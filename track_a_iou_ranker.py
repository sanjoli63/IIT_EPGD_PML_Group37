"""Train/evaluate classical grouped candidate-IoU and pairwise rankers."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (ExtraTreesRegressor, GradientBoostingRegressor,
                              HistGradientBoostingRegressor, RandomForestRegressor)
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from quality_ranking_experiment import boxes_and_quality, load_split
from track_a_detector import DEFAULT_DATA_ROOT, DETECTION_SHAPES, feature, image_path
from train_track_a_box_regressor import apply_delta
from train_track_a_hard_negative import classifier_feature

FEATURE_VERSION = "rich-hog-lbp-hsv-ycrcb-edge-geometry-source-v1"


def candidate_pool(image, stride=40, pyramid=1.25, max_selective=0):
    h0, w0 = image.shape[:2]
    sources = {}
    scale = 1.0
    while True:
        resized = image if scale == 1 else cv2.resize(
            image, None, fx=1 / scale, fy=1 / scale, interpolation=cv2.INTER_AREA)
        h, w = resized.shape[:2]
        if min(h, w) < min(min(shape) for shape in DETECTION_SHAPES):
            break
        for bw, bh in DETECTION_SHAPES:
            for y in range(0, h - bh + 1, stride):
                for x in range(0, w - bw + 1, stride):
                    box = (int(x * w0 / w), int(y * h0 / h),
                           int((x + bw) * w0 / w), int((y + bh) * h0 / h))
                    sources[box] = sources.get(box, 0) | 1
        scale *= pyramid
    if not hasattr(cv2, "ximgproc") or not hasattr(cv2.ximgproc, "segmentation"):
        raise RuntimeError("Selective search needs OpenCV contrib ximgproc; install requirements_track_a.txt")
    search = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
    search.setBaseImage(image)
    search.switchToSelectiveSearchFast()
    proposals = search.process()
    if max_selective:
        proposals = proposals[:max_selective]
    for x, y, w, h in proposals:
        box = (int(x), int(y), int(x + w), int(y + h))
        if box[2] > box[0] and box[3] > box[1]:
            sources[box] = sources.get(box, 0) | 2
    boxes = np.asarray(list(sources), dtype=np.int32)
    source_flags = np.asarray([[bool(sources[b] & 1), bool(sources[b] & 2)] for b in sources],
                              dtype=np.float32)
    return boxes, source_flags


def extract_features(image, boxes, source_flags, svm):
    height, width = image.shape[:2]
    rich_vectors = []
    for x1, y1, x2, y2 in boxes:
        crop = image[y1:y2, x1:x2]
        rich_vectors.append(feature(crop, "rich").astype(np.float32))
    rich_vectors = np.asarray(rich_vectors, dtype=np.float32)
    if rich_vectors.shape[1] < 1764:
        raise ValueError("Rich feature vector does not include the expected HOG descriptor")
    confidence = svm.decision_function(rich_vectors[:, :1764])
    values = []
    for index, (x1, y1, x2, y2) in enumerate(boxes):
        w, h = x2 - x1, y2 - y1
        geometry = np.asarray([
            confidence[index], x1 / width, y1 / height, w / width, h / height,
            w / h, w * h / (width * height), (x1 + x2) / (2 * width),
            (y1 + y2) / (2 * height)
        ], dtype=np.float32)
        values.append(np.concatenate((rich_vectors[index], geometry, source_flags[index])))
    return np.asarray(values, dtype=np.float32)


def training_sample_indices(quality, overlaps, scores, rng, per_image=64):
    high = np.flatnonzero(quality >= .5)
    medium = np.flatnonzero((quality >= .15) & (quality < .5))
    hard = np.flatnonzero((quality < .05) & ~overlaps)
    borderline = np.flatnonzero((quality >= .05) & (quality < .15))
    def choose(indices, limit, sort_by_score=False):
        if sort_by_score:
            return indices[np.argsort(scores[indices], kind="stable")[-limit:]].tolist()
        return rng.sample(indices.tolist(), min(limit, len(indices)))
    selected = choose(high, 16) + choose(medium, 16) + choose(hard, 24, True)
    selected += choose(borderline, 8)
    selected = list(dict.fromkeys(selected))
    if len(selected) < min(per_image, len(quality)):
        remaining = np.setdiff1d(np.arange(len(quality)), np.asarray(selected, dtype=int))
        selected += rng.sample(remaining.tolist(), min(per_image - len(selected), len(remaining)))
    return np.asarray(selected, dtype=int)


def model_set(seed):
    return {
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            max_iter=80, max_leaf_nodes=15, l2_regularization=1.0, random_state=seed),
        "extra_trees": ExtraTreesRegressor(
            n_estimators=80, min_samples_leaf=3, max_features=.5, n_jobs=-1, random_state=seed),
        "random_forest": RandomForestRegressor(
            n_estimators=80, min_samples_leaf=3, max_features=.5, n_jobs=-1, random_state=seed),
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=80, max_depth=2, min_samples_leaf=4, random_state=seed),
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
    }


def fit_pairwise(X, y, image_groups, seed):
    scaler = StandardScaler()
    scaled = scaler.fit_transform(X)
    differences, labels, weights = [], [], []
    rng = random.Random(seed)
    for group in np.unique(image_groups):
        indices = np.flatnonzero(image_groups == group)
        high = indices[y[indices] >= .5]
        low = indices[y[indices] <= .05]
        if not len(high) or not len(low):
            continue
        if len(high) > 8:
            high = np.asarray(rng.sample(high.tolist(), 8))
        if len(low) > 8:
            low = np.asarray(rng.sample(low.tolist(), 8))
        pairs = [scaled[a] - scaled[b] for a in high for b in low]
        if pairs:
            differences.extend(pairs)
            differences.extend(-pair for pair in pairs)
            labels.extend([1] * len(pairs))
            labels.extend([-1] * len(pairs))
            weights.extend([1.0 / len(pairs)] * (2 * len(pairs)))
    if not differences:
        raise ValueError("No within-image high/low candidate pairs; need both IoU >= .50 and <= .05")
    model = LinearSVC(C=.05, class_weight=None, max_iter=5000, random_state=seed)
    model.fit(np.asarray(differences, dtype=np.float32),
              np.asarray(labels, dtype=np.int8),
              sample_weight=np.asarray(weights, dtype=np.float32))
    return scaler, model, len(differences)


def fuse_boxes(boxes, scores, image_shape, overlap_threshold=None):
    order = np.argsort(scores)[-min(5, len(scores)):]
    selected = boxes[order]
    weights = np.maximum(np.asarray(scores)[order], 0)
    if weights.sum() <= 1e-12:
        weights = np.ones(len(order), dtype=float)
    if overlap_threshold is not None and len(order) > 1:
        anchor = selected[-1]
        keep = []
        for index, box in enumerate(selected):
            intersection = np.maximum(0, np.minimum(box[2:], anchor[2:]) -
                                      np.maximum(box[:2], anchor[:2]))
            inter_area = float(intersection[0] * intersection[1])
            area_a = float((box[2]-box[0]) * (box[3]-box[1]))
            area_b = float((anchor[2]-anchor[0]) * (anchor[3]-anchor[1]))
            overlap = inter_area / max(1e-12, area_a + area_b - inter_area)
            if overlap >= overlap_threshold:
                keep.append(index)
        if keep:
            selected, weights = selected[keep], weights[keep]
    fused = np.average(selected.astype(float), axis=0, weights=weights)
    height, width = image_shape[:2]
    x1, y1 = max(0, int(fused[0])), max(0, int(fused[1]))
    x2, y2 = min(width, int(fused[2])), min(height, int(fused[3]))
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Candidate fusion produced an invalid box")
    return (x1, y1, x2, y2)


def train(args):
    baseline_path = args.baseline_dir / "svm.joblib"
    baseline = joblib.load(baseline_path)
    baseline_hash = hashlib.sha256(baseline_path.read_bytes()).hexdigest()
    config = baseline["config"]
    if config["annotation_sha256"] != hashlib.sha256(args.annotations.read_bytes()).hexdigest():
        raise ValueError("Annotations do not match the documented baseline")
    if config["validation_csv_sha256"] != hashlib.sha256(args.validation_csv.read_bytes()).hexdigest():
        raise ValueError("Validation CSV does not match the documented baseline")
    train_images = pd.read_csv(args.baseline_dir / "svm_train_images.csv", dtype=str)
    train_users = set(baseline["train_users"])
    heldout = set(pd.read_csv(args.baseline_dir / "heldout_users.csv", dtype=str).user_id)
    if train_users & heldout or not set(train_images.user_id).issubset(train_users):
        raise ValueError("Invalid person-level training manifest")
    if args.train_images > len(train_images):
        raise ValueError("Requested more ranker-training images than baseline training manifest")
    train_images = train_images.iloc[:args.train_images]
    table = pd.read_csv(args.annotations, dtype={"image_id": str, "user_id": str})
    groups = {name: group for name, group in
              table[table.image_id.isin(set(train_images.image_id))].groupby("image_id", sort=False)}
    rng = random.Random(config["seed"])
    checkpoint_path = args.checkpoint or args.output.with_name(args.output.stem + "_mining_checkpoint.npz")
    feature_rows, target_rows, image_rows, person_rows = [], [], [], []
    box_rows, source_rows = [], []
    candidate_counts = {"high": 0, "medium": 0, "hard_negative": 0}
    mined_images = set()
    if args.resume and checkpoint_path.exists():
        saved = np.load(checkpoint_path, allow_pickle=True)
        feature_rows = list(saved["features"])
        target_rows = list(saved["iou"])
        image_rows = list(saved["image_ids"])
        person_rows = list(saved["person_ids"])
        box_rows = list(saved["boxes"])
        source_rows = list(saved["source_flags"])
        candidate_counts = {k: int(v) for k, v in zip(("high", "medium", "hard_negative"), saved["candidate_counts"])}
        mined_images = set(image_rows)
        print(f"Resuming mining: {len(mined_images)} images already processed, {len(target_rows)} samples", flush=True)
    cv2.setNumThreads(1)
    remaining = [row for row in train_images.itertuples(index=False) if row.image_id not in mined_images]
    processed = len(mined_images)
    for row in remaining:
        group = groups.get(row.image_id)
        if group is None or set(group.user_id) != {row.user_id} or row.user_id in heldout:
            raise ValueError(f"Training image/person mismatch or leakage: {row.image_id}")
        image = cv2.imread(str(image_path(args.images, row.image_id)))
        if image is None:
            raise FileNotFoundError(f"Unreadable training image: {row.image_id}")
        boxes, source_flags = candidate_pool(image)
        _, quality, overlaps = boxes_and_quality(image, group, boxes)
        # SVM scores are needed only for choosing difficult training negatives.
        # They are also included in the feature vector for selected examples.
        feature_cache = []
        for x1, y1, x2, y2 in boxes:
            vec = feature(image[y1:y2, x1:x2], "rich")
            feature_cache.append(vec)
        feature_cache = np.asarray(feature_cache, dtype=np.float32)
        scores = baseline["model"].decision_function(feature_cache[:, :1764])
        chosen = training_sample_indices(quality, overlaps, scores, rng, args.candidates_per_image)
        for label, mask in (("high", quality >= .5),
                            ("medium", (quality >= .15) & (quality < .5)),
                            ("hard_negative", (quality < .05) & ~overlaps)):
            candidate_counts[label] += int(np.isin(chosen, np.flatnonzero(mask)).sum())
        for index in chosen:
            x1, y1, x2, y2 = boxes[index]
            rich = feature_cache[index]
            geometry = np.asarray([
                scores[index], x1 / image.shape[1], y1 / image.shape[0],
                (x2-x1) / image.shape[1], (y2-y1) / image.shape[0],
                (x2-x1) / (y2-y1), (x2-x1)*(y2-y1)/(image.shape[0]*image.shape[1]),
                (x1+x2)/(2*image.shape[1]), (y1+y2)/(2*image.shape[0])
            ], dtype=np.float32)
            feature_rows.append(np.concatenate((rich.astype(np.float32), geometry,
                                                source_flags[index])))
            target_rows.append(float(quality[index]))
            image_rows.append(row.image_id)
            person_rows.append(row.user_id)
            box_rows.append(boxes[index])
            source_rows.append(source_flags[index])
        processed += 1
        if processed % args.checkpoint_every == 0 or processed == len(train_images):
            np.savez_compressed(checkpoint_path,
                                features=np.asarray(feature_rows, dtype=np.float32),
                                iou=np.asarray(target_rows, dtype=np.float64),
                                image_ids=np.asarray(image_rows), person_ids=np.asarray(person_rows),
                                boxes=np.asarray(box_rows, dtype=np.int32),
                                source_flags=np.asarray(source_rows, dtype=np.float32),
                                candidate_counts=np.asarray([candidate_counts["high"],
                                                             candidate_counts["medium"],
                                                             candidate_counts["hard_negative"]]))
            print(f"Mined {processed}/{len(train_images)} images; samples={len(target_rows)} (checkpoint saved)", flush=True)
    X, y, image_ids = np.asarray(feature_rows, dtype=np.float32), np.asarray(target_rows), np.asarray(image_rows)
    if not all(candidate_counts.values()):
        raise ValueError(f"Training set must contain high, medium and hard-negative examples: {candidate_counts}")
    regressors = model_set(config["seed"])
    with threadpool_limits(limits=1):
        for name, estimator in regressors.items():
            estimator.fit(X, y)
            print(f"Fitted {name}", flush=True)
    pair_scaler, pairwise, pair_count = fit_pairwise(X, y, image_ids, config["seed"])
    manifest_users = sorted(set(train_images.user_id))
    dataset_path = args.output.with_name(args.output.stem + "_dataset.npz")
    np.savez_compressed(dataset_path, features=X, iou=y, image_ids=np.asarray(image_rows),
                        person_ids=np.asarray(person_rows), boxes=np.asarray(box_rows, dtype=np.int32),
                        source_flags=np.asarray(source_rows, dtype=np.float32))
    output = {"feature_version": FEATURE_VERSION, "feature_dim": X.shape[1],
              "regressors": regressors, "pair_scaler": pair_scaler, "pairwise": pairwise,
              "svm_sha256": baseline_hash, "feature_mode": config["feature_mode"],
              "seed": config["seed"], "train_users": manifest_users,
              "train_images": list(train_images.image_id), "sample_counts": candidate_counts,
              "pair_count": pair_count, "stride": 40, "pyramid": 1.25,
              "candidate_sources": ["dense_multiscale", "selective_search_fast"]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(output, args.output)
    args.output.with_suffix(".json").write_text(json.dumps({
        "feature_version": FEATURE_VERSION, "feature_dim": int(X.shape[1]),
        "samples": int(len(y)), "training_images": int(len(train_images)),
        "training_people": len(manifest_users), "pair_count": pair_count,
        "sample_counts": candidate_counts, "svm_sha256": baseline_hash,
        "seed": config["seed"], "candidate_dataset": str(dataset_path)}, indent=2), encoding="utf-8")
    print(f"Saved rankers to {args.output}", flush=True)


def summary_metrics(rows, score_key="iou"):
    frame = pd.DataFrame(rows)
    report = {}
    for method, group in frame.groupby("method"):
        report[method] = {
            "images": int(group.id.nunique()),
            "mean_iou": float(group[score_key].mean()),
            "iou_ge_0_50": float((group[score_key] >= .5).mean()),
            "iou_ge_0_75": float((group[score_key] >= .75).mean()),
            "mean_candidate_recall_iou": float(group.oracle_iou.mean()),
            "candidate_recall_0_50": float((group.oracle_iou >= .5).mean()),
            "candidate_recall_0_75": float((group.oracle_iou >= .75).mean()),
            "mean_regret": float((group.oracle_iou - group[score_key]).mean()),
            "mean_top5_ranked_oracle_iou": float(group.top5_ranked_oracle_iou.mean()),
            "mean_inference_seconds": float(group.inference_seconds.mean()),
            "no_annotated_hand_overlap": float((~group.overlaps_hand).mean()),
        }
        people = group.groupby("user_id")[score_key].mean()
        report[method]["person_macro_mean_iou"] = float(people.mean())
        report[method]["people"] = int(len(people))
    return report


def evaluate(args):
    baseline_path = args.baseline_dir / "svm.joblib"
    baseline = joblib.load(baseline_path)
    rankers = joblib.load(args.rankers)
    if rankers["feature_version"] != FEATURE_VERSION:
        raise ValueError("Ranker feature version is incompatible")
    if rankers["svm_sha256"] != hashlib.sha256(baseline_path.read_bytes()).hexdigest():
        raise ValueError("Ranker and SVM artifacts are incompatible")
    config = baseline["config"]
    if config["validation_csv_sha256"] != hashlib.sha256(args.validation_csv.read_bytes()).hexdigest():
        raise ValueError("Validation IDs do not match the ranker split")
    train_users = set(rankers["train_users"])
    _, validation, heldout = load_split(args.annotations, args.validation_csv, config["seed"], 1)
    if train_users & heldout:
        raise ValueError("Ranker training people overlap held-out people")
    args.output_dir.mkdir(parents=True, exist_ok=args.resume)
    path = args.output_dir / "predictions.csv"
    completed = set(pd.read_csv(path, dtype={"id": str}).id) if args.resume and path.exists() else set()
    mode = "a" if args.resume and path.exists() else "x"
    rows = []
    cv2.setNumThreads(1)
    with path.open(mode, encoding="utf-8", newline="") as handle:
        fields = ["id", "user_id", "method", "iou", "oracle_iou", "top5_ranked_oracle_iou",
                  "regret", "overlaps_hand", "inference_seconds", "x1", "y1", "x2", "y2"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        if mode == "x":
            writer.writeheader()
        with threadpool_limits(limits=1):
            for n, group in enumerate(validation, 1):
                name = group.image_id.iloc[0]
                if name in completed:
                    continue
                start = time.perf_counter()
                image = cv2.imread(str(image_path(args.images, name)))
                if image is None:
                    raise FileNotFoundError(f"Unreadable validation image: {name}")
                boxes, sources = candidate_pool(image)
                vectors = extract_features(image, boxes, sources, baseline["model"])
                if vectors.shape[1] != rankers["feature_dim"]:
                    raise ValueError(f"Feature dimension mismatch: expected {rankers['feature_dim']}, got {vectors.shape[1]}")
                # Ground truth enters evaluation metrics only, never feature
                # extraction, ranking, or selected-box inference.
                _, quality, overlaps = boxes_and_quality(image, group, boxes)
                oracle = float(quality.max())
                svm_scores = vectors[:, -11]
                method_scores = {"svm": svm_scores}
                predicted = {}
                for model_name, model in rankers["regressors"].items():
                    predicted[model_name] = model.predict(vectors)
                    method_scores[model_name] = predicted[model_name]
                pair_scores = rankers["pairwise"].decision_function(
                    rankers["pair_scaler"].transform(vectors))
                method_scores["pairwise"] = pair_scores
                svm_norm = (svm_scores - svm_scores.mean()) / max(float(svm_scores.std()), 1e-8)
                for model_name, scores in predicted.items():
                    scores = np.clip(scores, 0, 1)
                    predicted[model_name] = scores
                    method_scores[model_name] = scores
                    score_norm = (scores - scores.mean()) / max(float(scores.std()), 1e-8)
                    method_scores[f"{model_name}_combined"] = score_norm + svm_norm
                elapsed = time.perf_counter() - start
                for method, scores in method_scores.items():
                    order = np.argsort(scores)
                    index = int(order[-1])
                    top5_oracle = float(quality[order[-min(5, len(order)):]].max())
                    row = {"id": name, "user_id": group.user_id.iloc[0], "method": method,
                           "iou": float(quality[index]), "oracle_iou": oracle,
                           "top5_ranked_oracle_iou": top5_oracle,
                           "regret": oracle-float(quality[index]),
                           "overlaps_hand": bool(overlaps[index]),
                           "inference_seconds": elapsed,
                           **dict(zip(("x1", "y1", "x2", "y2"), map(int, boxes[index])))}
                    rows.append(row)
                    writer.writerow(row)
                for method, scores in {**predicted, "pairwise": pair_scores}.items():
                    for suffix, threshold in (("box_voting", None), ("weighted_box_fusion", .3)):
                        box = fuse_boxes(boxes, scores, image.shape, threshold)
                        _, fused_quality, fused_overlap = boxes_and_quality(
                            image, group, np.asarray([box]))
                        method_name = f"{method}_{suffix}"
                        ordered = np.argsort(scores)
                        fused_row = {"id": name, "user_id": group.user_id.iloc[0],
                                     "method": method_name, "iou": float(fused_quality[0]),
                                     "oracle_iou": oracle,
                                     "top5_ranked_oracle_iou": float(quality[ordered[-min(5, len(ordered)):]].max()),
                                     "regret": oracle-float(fused_quality[0]),
                                     "overlaps_hand": bool(fused_overlap[0]),
                                     "inference_seconds": elapsed,
                                     **dict(zip(("x1", "y1", "x2", "y2"), map(int, box)))}
                        rows.append(fused_row)
                        writer.writerow(fused_row)
                handle.flush()
                if n % 10 == 0:
                    print(f"Ranked {n}/{len(validation)} images", flush=True)
    result = pd.read_csv(path).drop_duplicates(["id", "method"])
    report = {"metrics": summary_metrics(result.to_dict("records")),
              "validation_images": int(result.id.nunique()),
              "training_people": len(train_users), "heldout_people": len(heldout),
              "candidate_sources": rankers["candidate_sources"],
              "face_false_positive_rate": "unavailable without face/background labels",
              "note": "Candidate oracle is an upper bound only; selected detections use image features without ground truth."}
    (args.output_dir / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train_parser = sub.add_parser("train")
    eval_parser = sub.add_parser("evaluate")
    for p in (train_parser, eval_parser):
        p.add_argument("--baseline-dir", type=Path, required=True)
        p.add_argument("--annotations", type=Path, default=DEFAULT_DATA_ROOT / "train.csv")
        p.add_argument("--images", type=Path, default=DEFAULT_DATA_ROOT / "photos" / "train")
        p.add_argument("--validation-csv", type=Path, default=Path("quality_ranker_validation.csv"))
    train_parser.add_argument("--output", type=Path, required=True)
    train_parser.add_argument("--train-images", type=int, default=100)
    train_parser.add_argument("--candidates-per-image", type=int, default=64)
    train_parser.add_argument("--checkpoint", type=Path, default=None,
                              help="Mining checkpoint path; defaults next to --output")
    train_parser.add_argument("--checkpoint-every", type=int, default=10,
                              help="Save the mining checkpoint after this many newly processed images")
    train_parser.add_argument("--resume", action="store_true",
                              help="Resume mining from an existing checkpoint")
    eval_parser.add_argument("--rankers", type=Path, required=True)
    eval_parser.add_argument("--output-dir", type=Path, required=True)
    eval_parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.command == "train":
        if args.train_images < 1 or args.candidates_per_image < 1 or args.checkpoint_every < 1:
            parser.error("train-images, candidates-per-image, and checkpoint-every must be positive")
        train(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
