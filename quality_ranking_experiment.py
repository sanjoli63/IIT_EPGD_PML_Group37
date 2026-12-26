"""Compare a separate localization ranker against a frozen Track A SVM."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits

from track_a_detector import DEFAULT_DATA_ROOT, DETECTION_SHAPES, feature, image_path, to_xyxy


def load_split(annotations: Path, validation_csv: Path, seed: int, train_limit=None):
    table = pd.read_csv(annotations, dtype={"image_id": str, "user_id": str})
    required = {"image_id", "user_id", "x", "y", "w", "h"}
    if not required.issubset(table.columns) or table[list(required)].isna().any().any():
        raise ValueError("Annotations must contain non-null image IDs, person IDs, and hand boxes")
    if (table.groupby("image_id")["user_id"].nunique() != 1).any():
        raise ValueError("Each image must have exactly one person ID")
    ids = pd.read_csv(validation_csv, dtype={"id": str})["id"]
    if len(ids) != 500 or ids.isna().any() or ids.duplicated().any():
        raise ValueError("Validation CSV must contain exactly 500 distinct image IDs")
    images = table.drop_duplicates("image_id")
    if not set(ids).issubset(set(images.image_id)):
        raise ValueError("Some validation images are absent from annotations")
    people = sorted(table.user_id.unique())
    random.Random(seed).shuffle(people)
    heldout = set(people[:max(1, int(len(people) * .2))])
    train_ids = images.loc[~images.user_id.isin(heldout), "image_id"].tolist()
    random.Random(seed).shuffle(train_ids)
    if not train_ids:
        raise ValueError("No training images remain after holding out people")
    if train_limit is not None:
        if len(train_ids) < train_limit:
            raise ValueError("Fewer training images are available than requested")
        train_ids = train_ids[:train_limit]
    selected = table[table.image_id.isin(set(train_ids) | set(ids))]
    grouped = {name: group for name, group in selected.groupby("image_id", sort=False)}
    validation = [grouped[name] for name in ids]
    if not all(group.user_id.iloc[0] in heldout for group in validation):
        raise ValueError("Validation IDs are not all in the configured held-out person split")
    train = [grouped[name] for name in train_ids]
    return train, validation, heldout


def boxes_and_quality(image, group, boxes):
    height, width = image.shape[:2]
    truths = np.asarray([to_xyxy([r.x, r.y, r.w, r.h], width, height)
                         for r in group.itertuples(index=False)], dtype=np.int32)
    if np.any(truths[:, 2:] <= truths[:, :2]):
        raise ValueError(f"Invalid hand annotation for {group.image_id.iloc[0]}")
    top_left = np.maximum(boxes[:, None, :2], truths[None, :, :2])
    bottom_right = np.minimum(boxes[:, None, 2:], truths[None, :, 2:])
    intersection = np.prod(np.maximum(bottom_right - top_left, 0), axis=2)
    box_area = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
    truth_area = np.prod(truths[:, 2:] - truths[:, :2], axis=1)
    overlaps = intersection / (box_area[:, None] + truth_area[None, :] - intersection)
    return truths, overlaps.max(axis=1), intersection.max(axis=1) > 0


def candidates(image, svm, mode, stride, pyramid):
    height, width = image.shape[:2]
    all_boxes, all_scores, all_vectors = [], [], []
    scale = 1.0
    while True:
        resized = image if scale == 1 else cv2.resize(
            image, None, fx=1 / scale, fy=1 / scale, interpolation=cv2.INTER_AREA)
        h, w = resized.shape[:2]
        if min(h, w) < min(min(shape) for shape in DETECTION_SHAPES):
            break
        boxes, svm_vectors, rich_vectors = [], [], []
        for bw, bh in DETECTION_SHAPES:
            for y in range(0, h - bh + 1, stride):
                for x in range(0, w - bw + 1, stride):
                    crop = resized[y:y + bh, x:x + bw]
                    rich = feature(crop, "rich")
                    svm_vector = rich if mode == "rich" else feature(crop, mode)
                    boxes.append((int(x * width / w), int(y * height / h),
                                  int((x + bw) * width / w), int((y + bh) * height / h)))
                    svm_vectors.append(svm_vector)
                    rich_vectors.append(rich)
        if boxes:
            all_boxes.extend(boxes)
            all_scores.extend(svm.decision_function(np.asarray(svm_vectors)))
            all_vectors.extend(rich_vectors)
        scale *= pyramid
    if not all_boxes:
        raise ValueError("Image is too small to produce any detector candidates")
    return np.asarray(all_boxes, dtype=np.int32), np.asarray(all_scores), np.asarray(all_vectors)


def rank_features(vectors, boxes, scores, image_shape):
    h, w = image_shape[:2]
    x1, y1, x2, y2 = boxes.T.astype(float)
    bw, bh = x2 - x1, y2 - y1
    geometry = np.column_stack((scores, x1 / w, y1 / h, bw / w, bh / h, bw / bh,
                                bw * bh / (w * h), (x1 + x2) / (2 * w),
                                (y1 + y2) / (2 * h)))
    return np.hstack((vectors, geometry))


def select_training_candidates(scores, quality, overlaps, rng):
    hard = np.flatnonzero(~overlaps)
    hard = hard[np.argsort(scores[hard], kind="stable")[-20:]]
    high = np.flatnonzero(quality >= .5)
    medium = np.flatnonzero((quality >= .1) & (quality < .5))
    high = rng.sample(high.tolist(), min(8, len(high)))
    medium = rng.sample(medium.tolist(), min(8, len(medium)))
    return np.concatenate((hard, np.asarray(high, dtype=int), np.asarray(medium, dtype=int)))


def select_candidates(scores, estimates):
    spread = float(np.ptp(scores))
    normalized = (scores - scores.min()) / spread if spread else np.zeros_like(scores)
    return {"svm": int(np.argmax(scores)),
            "quality": int(np.argmax(estimates)),
            "combined": int(np.argmax(estimates + .1 * normalized))}


def save_overlay(image, truths, boxes, chosen, quality, path):
    panels = []
    for label, index in chosen.items():
        panel = image.copy()
        for truth in truths:
            cv2.rectangle(panel, tuple(truth[:2]), tuple(truth[2:]), (0, 255, 0), 2)
        box = boxes[index]
        cv2.rectangle(panel, tuple(box[:2]), tuple(box[2:]), (0, 0, 255), 2)
        cv2.putText(panel, f"{label} IoU={quality[index]:.2f} green=hand red=selected",
                    (8, 24), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 2)
        panels.append(panel)
    if not cv2.imwrite(str(path), np.hstack(panels)):
        raise OSError(f"Could not write overlay: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--validation-csv", type=Path, required=True)
    parser.add_argument("--svm-train-users", type=Path,
                        help="CSV with user_id column documenting the frozen SVM's training people")
    parser.add_argument("--annotations", type=Path, default=DEFAULT_DATA_ROOT / "train.csv")
    parser.add_argument("--images", type=Path, default=DEFAULT_DATA_ROOT / "photos" / "train")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="New directory for outputs; existing directories are not overwritten")
    parser.add_argument("--train-images", type=int, default=100)
    parser.add_argument("--validation-limit", type=int, default=500,
                        help="Pilot size only; model retention requires all 500")
    parser.add_argument("--stride", type=int, default=80)
    parser.add_argument("--pyramid", type=float, default=1.25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.train_images < 1 or not 1 <= args.validation_limit <= 500 or args.stride < 1 or args.pyramid <= 1:
        parser.error("train-images and stride must be positive, pyramid > 1, and validation-limit 1..500")
    digest = hashlib.sha256(args.model.read_bytes()).hexdigest()
    artifact = joblib.load(args.model)
    if not isinstance(artifact, dict) or "model" not in artifact or "config" not in artifact:
        raise ValueError("The frozen SVM must have its feature configuration metadata")
    svm, config = artifact["model"], artifact["config"]
    mode = config.get("feature_mode")
    if mode not in ("hog", "rich"):
        raise ValueError(f"Unsupported SVM feature mode: {mode}")
    if config.get("seed") != args.seed:
        raise ValueError("Model training seed does not match the requested person split")
    train, validation, heldout = load_split(args.annotations, args.validation_csv, args.seed,
                                           args.train_images)
    provenance = "not recorded; original validation split assumed"
    if args.svm_train_users:
        svm_users = pd.read_csv(args.svm_train_users, dtype={"user_id": str})["user_id"]
        if svm_users.empty or svm_users.isna().any():
            raise ValueError("SVM training-person manifest must contain non-null user IDs")
        if set(svm_users) & heldout:
            raise ValueError("SVM training-person manifest overlaps the held-out people")
        provenance = "provided training-person manifest has no held-out people"
    args.output_dir.mkdir(parents=True, exist_ok=False)
    overlay_dir = args.output_dir / "overlays"
    overlay_dir.mkdir()
    print(f"SVM person provenance: {provenance}", flush=True)
    print(f"Training on {len(train)} images; evaluating {args.validation_limit}/500 held-out images", flush=True)
    rng = random.Random(args.seed)
    features, targets = [], []
    counts = {"hard_negative": 0, "medium": 0, "high": 0}
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1):
        for number, group in enumerate(train, 1):
            name = group.image_id.iloc[0]
            image = cv2.imread(str(image_path(args.images, name)))
            if image is None:
                raise FileNotFoundError(f"Unreadable training image: {name}")
            boxes, scores, vectors = candidates(image, svm, mode, args.stride, args.pyramid)
            _, quality, overlaps = boxes_and_quality(image, group, boxes)
            chosen = select_training_candidates(scores, quality, overlaps, rng)
            features.append(rank_features(vectors[chosen], boxes[chosen], scores[chosen], image.shape))
            targets.append(quality[chosen])
            counts["hard_negative"] += int((~overlaps[chosen]).sum())
            counts["medium"] += int(((quality[chosen] >= .1) & (quality[chosen] < .5)).sum())
            counts["high"] += int((quality[chosen] >= .5).sum())
            if number % 10 == 0:
                print(f"Mined {number}/{len(train)} images", flush=True)
        if not all(counts.values()):
            raise ValueError(f"Training requires hard negatives, medium, and high IoU candidates: {counts}")
        ranker = ExtraTreesRegressor(n_estimators=60, min_samples_leaf=4, max_features=.25,
                                    n_jobs=1, random_state=args.seed)
        ranker.fit(np.vstack(features), np.concatenate(targets))
        rows = []
        output = args.output_dir / "predictions.csv"
        with output.open("x", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["id", "user_id", "method", "iou",
                                                        "oracle_iou", "overlaps_hand", "x1", "y1", "x2", "y2"])
            writer.writeheader()
            for number, group in enumerate(validation[:args.validation_limit], 1):
                name = group.image_id.iloc[0]
                image = cv2.imread(str(image_path(args.images, name)))
                if image is None:
                    raise FileNotFoundError(f"Unreadable validation image: {name}")
                boxes, scores, vectors = candidates(image, svm, mode, args.stride, args.pyramid)
                truths, quality, overlaps = boxes_and_quality(image, group, boxes)
                estimates = ranker.predict(rank_features(vectors, boxes, scores, image.shape))
                chosen = select_candidates(scores, estimates)
                for method, index in chosen.items():
                    row = {"id": name, "user_id": group.user_id.iloc[0], "method": method,
                           "iou": float(quality[index]), "oracle_iou": float(quality.max()),
                           "overlaps_hand": bool(overlaps[index]),
                           **dict(zip(("x1", "y1", "x2", "y2"), map(int, boxes[index])))}
                    rows.append(row)
                    writer.writerow(row)
                handle.flush()
                if number <= 30:
                    save_overlay(image, truths, boxes, chosen, quality, overlay_dir / f"{number:03d}_{name}.jpg")
                if number % 10 == 0:
                    print(f"Evaluated {number}/{args.validation_limit}", flush=True)
    if hashlib.sha256(args.model.read_bytes()).hexdigest() != digest:
        raise RuntimeError("Frozen SVM file changed during the experiment")
    results = pd.DataFrame(rows)
    summary = {}
    for method, group in results.groupby("method"):
        summary[method] = {"images": len(group), "mean_iou": float(group.iou.mean()),
                           "iou_ge_0_50": float((group.iou >= .5).mean()),
                           "iou_ge_0_75": float((group.iou >= .75).mean()),
                           "candidate_recall_0_50": float((group.oracle_iou >= .5).mean()),
                           "candidate_recall_0_75": float((group.oracle_iou >= .75).mean()),
                           "no_annotated_hand_overlap": float((~group.overlaps_hand).mean()),
                           "iou_below_0_10": float((group.iou < .1).mean())}
    winner = max(("svm", "quality", "combined"), key=lambda name: summary[name]["mean_iou"])
    retained = args.validation_limit == 500 and winner != "svm" and args.svm_train_users is not None
    report = {"metrics": summary, "sample_counts": counts, "winner": winner,
              "ranker_retained": retained, "model_sha256": digest,
              "training_images": len(train), "validation_images": args.validation_limit,
              "heldout_people": len(heldout),
              "svm_person_provenance": provenance,
              "face_background_frequency": "unavailable: face/background labels are not provided",
              "selection_caveat": "The reported validation set is also used to choose the winner; "
                                  "confirm the selected method on additional held-out people."}
    if retained:
        joblib.dump({"ranker": ranker, "svm_sha256": digest, "feature_mode": mode,
                     "stride": args.stride, "pyramid": args.pyramid, "method": winner,
                     "train_users": sorted({g.user_id.iloc[0] for g in train})},
                    args.output_dir / "quality_ranker.joblib")
    (args.output_dir / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
