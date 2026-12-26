"""Classical Track A hand detector for the HaGRID competition.

Pipeline: annotated hand crops + random background windows -> HOG -> LinearSVC
-> image-pyramid sliding window -> NMS -> submission CSV.

The loader accepts a HaGRID-style JSON mapping image names to records containing
``bboxes`` and optionally ``user_id``. Bounding boxes may be normalized
``[x, y, width, height]`` or pixel coordinates in that same format.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
import pandas as pd
from skimage.feature import hog, local_binary_pattern
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.ensemble import ExtraTreesRegressor

WINDOW = 64
DETECTION_SHAPES = ((48, 48), (64, 64), (80, 80), (96, 96), (128, 128),
                    (64, 96), (96, 64), (80, 112), (112, 80), (48, 80), (80, 48))
STRIDE = 80
PYRAMID_SCALE = 1.25
MARGIN = 0.10
MODEL_SCHEMA = 4
FEATURE_CONFIGS = {
    "hog": {"window": 64, "orientations": 9, "pixels_per_cell": 8, "cells_per_block": 2},
    "rich": {"window": 64, "orientations": 9, "pixels_per_cell": 8, "cells_per_block": 2,
             "lbp": "uniform-8-1", "colour_histograms": "hsv-ycrcb-16", "edge_histogram": 9},
}
DEFAULT_DATA_ROOT = Path.home() / ".cache" / "kagglehub" / "competitions" / "e-pgd-pml-fall-2026_a" / "track_a_data"



def read_annotations(path: Path) -> list[dict[str, Any]]:
    """Read the Track A CSV annotations into one record per image."""
    table = pd.read_csv(path)
    required = {"image_id", "x", "y", "w", "h"}
    missing = required.difference(table.columns)
    if missing:
        raise ValueError(f"Missing columns in {path}: {sorted(missing)}")
    return [
        {
            "name": str(row.image_id),
            "bboxes": [[row.x, row.y, row.w, row.h]],
            "user_id": getattr(row, "user_id", row.image_id),
        }
        for row in table.itertuples(index=False)
    ]


def image_path(image_dir: Path, name: str) -> Path:
    p = image_dir / name
    if p.exists():
        return p
    for suffix in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"):
        q = image_dir / (name + suffix)
        if q.exists():
            return q
    return p


def to_xyxy(box: list[float], width: int, height: int) -> tuple[int, int, int, int]:
    x, y, a, b = map(float, box[:4]) 
    if max(abs(x), abs(y), abs(a), abs(b)) <= 1.5:
        x, a = x * width, a * width
        y, b = y * height, b * height
    # HaGRID stores boxes as x, y, width, height.
    x2, y2 = x + a, y + b
    return (max(0, int(x)), max(0, int(y)), min(width, int(x2)), min(height, int(y2)))


def crop_with_margin(image: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    x1, y1 = max(0, int(x1 - MARGIN * w)), max(0, int(y1 - MARGIN * h))
    x2, y2 = min(image.shape[1], int(x2 + MARGIN * w)), min(image.shape[0], int(y2 + MARGIN * h))
    return image[y1:y2, x1:x2]


def feature(crop: np.ndarray, mode: str = "hog") -> np.ndarray:
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (WINDOW, WINDOW), interpolation=cv2.INTER_AREA)
    hog_features = hog(gray, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), block_norm="L2-Hys")
    if mode == "hog":
        return hog_features

    # Compact complementary descriptors. They are computed from the same
    # normalized crop during training and inference.
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    lbp_hist, _ = np.histogram(lbp, bins=np.arange(0, 11), range=(0, 10), density=True)

    colour = cv2.resize(crop, (WINDOW, WINDOW), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(colour, cv2.COLOR_BGR2HSV)
    ycrcb = cv2.cvtColor(colour, cv2.COLOR_BGR2YCrCb)
    colour_features = []
    for channel, upper in [(hsv[:, :, 0], 180), (hsv[:, :, 1], 256), (hsv[:, :, 2], 256),
                           (ycrcb[:, :, 0], 256), (ycrcb[:, :, 1], 256), (ycrcb[:, :, 2], 256)]:
        hist, _ = np.histogram(channel, bins=16, range=(0, upper), density=True)
        colour_features.extend(hist)

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude, angle = cv2.cartToPolar(gx, gy, angleInDegrees=False)
    edge_hist, _ = np.histogram(angle, bins=9, range=(0, 2 * np.pi), weights=magnitude)
    edge_hist = edge_hist / max(float(edge_hist.sum()), 1e-6)
    edge_statistics = np.array([float(magnitude.mean()), float(magnitude.std()), float((magnitude > 40).mean())])
    return np.concatenate([hog_features, lbp_hist, np.asarray(colour_features), edge_hist, edge_statistics])


def iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return inter / max(1e-12, area_a + area_b - inter)


def truth_coverage(candidate: tuple[int, int, int, int], truth: tuple[int, int, int, int]) -> float:
    x1, y1 = max(candidate[0], truth[0]), max(candidate[1], truth[1])
    x2, y2 = min(candidate[2], truth[2]), min(candidate[3], truth[3])
    intersection = max(0, x2-x1) * max(0, y2-y1)
    truth_area = max(1, truth[2]-truth[0]) * max(1, truth[3]-truth[1])
    return intersection / truth_area


def random_negative(image: np.ndarray, truth: tuple[int, int, int, int], rng: random.Random) -> np.ndarray | None:
    h, w = image.shape[:2]
    for _ in range(100):
        side = rng.randint(max(32, WINDOW // 2), max(WINDOW, min(h, w)))
        x = rng.randint(0, max(0, w - side))
        y = rng.randint(0, max(0, h - side))
        box = (x, y, x + side, y + side)
        if iou(box, truth) < 0.1 and truth_coverage(box, truth) < 0.05:
            return image[y:y + side, x:x + side]
    return None


def collect_hard_negative_features(model: LinearSVC, image: np.ndarray, truth: tuple[int, int, int, int], limit: int = 5, feature_mode: str = "hog") -> list[np.ndarray]:
    """Find high-scoring background windows and return them as difficult negatives."""
    max_side = 640
    scale = min(1.0, max_side / max(image.shape[:2]))
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image
    small_truth = tuple(int(value * scale) for value in truth)
    candidates = []
    for box_width, box_height in DETECTION_SHAPES:
        for y in range(0, max(0, small.shape[0] - box_height + 1), 32):
            for x in range(0, max(0, small.shape[1] - box_width + 1), 32):
                box = (x, y, x + box_width, y + box_height)
                if iou(box, small_truth) < 0.1 and truth_coverage(box, small_truth) < 0.05:
                    candidates.append((feature(small[y:y + box_height, x:x + box_width], feature_mode), box))
    if not candidates:
        return []
    values = model.decision_function(np.asarray([item[0] for item in candidates]))
    hard = [(float(score), item[0]) for score, item in zip(values, candidates) if score > 0]
    hard.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in hard[:limit]]


def model_config(args: argparse.Namespace) -> dict[str, Any]:
    return {"schema": MODEL_SCHEMA, "architecture": "hog-linear-svm-quality-ranker-box-regression-v2",
            "feature_mode": args.feature_mode,
            "feature_config": FEATURE_CONFIGS[args.feature_mode],
            "detection_shapes": DETECTION_SHAPES, "window": WINDOW, "margin": MARGIN,
            "regressor_config": {"kind": "ExtraTreesRegressor", "n_estimators": 40,
                                 "min_samples_leaf": 3, "max_features": 0.8},
            "ranker_config": {"kind": "ExtraTreesRegressor", "n_estimators": 40,
                              "min_samples_leaf": 5, "max_features": 0.35,
                              "proposal_top_k": args.ranking_candidates},
            "C": args.C,
            "negative_ratio": args.negatives_per_image, "seed": args.seed,
            "max_train_images": args.max_train_images, "hard_negative_images": args.hard_negative_images,
            "hard_negatives_per_image": args.hard_negatives_per_image,
            "regression_samples_per_image": args.regression_samples_per_image,
            "quality_hard_negative_images": args.quality_hard_negative_images,
            "stride": args.stride, "pyramid_scale": args.pyramid_scale}


def cache_path(path: str, config: dict[str, Any]) -> Path:
    digest = hashlib.sha256(repr(sorted(config.items())).encode()).hexdigest()[:12]
    target = Path(path)
    return target.with_name(f"{target.stem}_{config['feature_mode']}_{digest}{target.suffix}")


def train(args: argparse.Namespace, records: list[dict[str, Any]] | None = None) -> tuple[Any, list[dict[str, Any]]]:
    records = records if records is not None else read_annotations(Path(args.annotations))
    rng = random.Random(args.seed)
    records = list(records)
    rng.shuffle(records)
    features, labels = [], []
    regression_features, regression_targets = [], []
    quality_features, quality_targets = [], []
    for rec in records[: args.max_train_images or None]:
        img = cv2.imread(str(image_path(Path(args.images), rec["name"])))
        if img is None or not rec["bboxes"]:
            continue
        truth = to_xyxy(rec["bboxes"][0], img.shape[1], img.shape[0])
        positive = crop_with_margin(img, truth)
        positive_vector = feature(positive, args.feature_mode)
        features.append(positive_vector); labels.append(1)
        quality_features.append(positive_vector); quality_targets.append(0.69)
        tx1, ty1, tx2, ty2 = truth
        tw, th = tx2 - tx1, ty2 - ty1
        tcx, tcy = (tx1 + tx2) / 2, (ty1 + ty2) / 2
        for _ in range(args.regression_samples_per_image):
            # Keep jitter in the range of plausible detector proposals; extreme
            # off-target samples teach an unstable mean correction.
            pw = max(24, int(tw * rng.uniform(.78, 1.28)))
            ph = max(24, int(th * rng.uniform(.78, 1.28)))
            pcx, pcy = tcx + rng.uniform(-.22, .22) * tw, tcy + rng.uniform(-.22, .22) * th
            px1, py1 = max(0, int(pcx-pw/2)), max(0, int(pcy-ph/2))
            px2, py2 = min(img.shape[1], int(pcx+pw/2)), min(img.shape[0], int(pcy+ph/2))
            pw, ph = px2-px1, py2-py1
            if pw < 16 or ph < 16:
                continue
            pcx, pcy = (px1+px2)/2, (py1+py2)/2
            proposal_vector = feature(img[py1:py2, px1:px2], args.feature_mode)
            regression_features.append(proposal_vector)
            regression_targets.append([(tcx-pcx)/pw, (tcy-pcy)/ph, np.log(tw/pw), np.log(th/ph)])
            if _ < 4:
                quality_features.append(proposal_vector)
                quality_targets.append(iou((px1, py1, px2, py2), truth))
        for _ in range(args.negatives_per_image):
            negative = random_negative(img, truth, rng)
            if negative is not None:
                negative_vector = feature(negative, args.feature_mode)
                features.append(negative_vector); labels.append(0)
                quality_features.append(negative_vector); quality_targets.append(0.0)
    if not features:
        raise RuntimeError("No training images found. Check --images and --annotations.")
    model = make_pipeline(
        StandardScaler(),
        LinearSVC(C=args.C, class_weight="balanced", max_iter=5000, random_state=args.seed),
    )
    model.fit(np.asarray(features), labels)
    if regression_features:
        model.box_regressor = ExtraTreesRegressor(n_estimators=40, min_samples_leaf=3,
                                                  max_features=.8, n_jobs=-1,
                                                  random_state=args.seed)
        model.box_regressor.fit(np.asarray(regression_features), np.asarray(regression_targets))
        print(f"Box regressor trained on {len(regression_features)} jittered proposals", flush=True)
    else:
        model.box_regressor = None
    if args.hard_negative_images > 0:
        hard_features = []
        for rec in records[:args.hard_negative_images]:
            img = cv2.imread(str(image_path(Path(args.images), rec["name"])))
            if img is None or not rec["bboxes"]:
                continue
            truth = to_xyxy(rec["bboxes"][0], img.shape[1], img.shape[0])
            hard_features.extend(collect_hard_negative_features(model, img, truth, args.hard_negatives_per_image, args.feature_mode))
        if hard_features:
            features.extend(hard_features)
            labels.extend([0] * len(hard_features))
            quality_features.extend(hard_features)
            quality_targets.extend([0.0] * len(hard_features))
            model.fit(np.asarray(features), labels)
            print(f"Hard-negative mining added {len(hard_features)} difficult background windows", flush=True)
    quality_hard_features = []
    if args.quality_hard_negative_images > 0:
        for rec in records[:args.quality_hard_negative_images]:
            img = cv2.imread(str(image_path(Path(args.images), rec["name"])))
            if img is None or not rec["bboxes"]:
                continue
            truth = to_xyxy(rec["bboxes"][0], img.shape[1], img.shape[0])
            quality_hard_features.extend(collect_hard_negative_features(
                model, img, truth, args.hard_negatives_per_image, args.feature_mode))
        if quality_hard_features:
            quality_features.extend(quality_hard_features)
            quality_targets.extend([0.0] * len(quality_hard_features))
            print(f"Quality ranker added {len(quality_hard_features)} mined background/person proposals", flush=True)
    model.quality_regressor = ExtraTreesRegressor(n_estimators=40, min_samples_leaf=5,
                                                   max_features=.35, n_jobs=-1,
                                                   random_state=args.seed)
    model.quality_regressor.fit(np.asarray(quality_features), np.asarray(quality_targets))
    print(f"Proposal-quality ranker trained on {len(quality_features)} proposals", flush=True)
    joblib.dump({"schema": MODEL_SCHEMA, "config": model_config(args), "model": model,
                 "regressor": model.box_regressor,
                 "quality_regressor": model.quality_regressor}, args.model)
    return model, records


def nms(detections: list[tuple[tuple[int, int, int, int], float]], threshold: float = 0.3):
    detections = sorted(detections, key=lambda x: x[1], reverse=True)
    kept = []
    for box, score in detections:
        if all(iou(box, old_box) < threshold for old_box, _ in kept):
            kept.append((box, score))
    return kept


def colour_proposals(
    model: LinearSVC,
    image: np.ndarray,
    method: str = "combined",
    morphology: bool = True,
    feature_mode: str = "hog",
) -> list[tuple[tuple[int, int, int, int], float]]:
    """Generate classical skin-colour/contour proposals for small or off-grid hands."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    h, s, v = cv2.split(hsv)
    _, cr, cb = cv2.split(ycrcb)
    hsv_skin = (((h < 25) | (h > 160)) & (s > 20) & (s < 230) & (v > 35))
    ycrcb_skin = (cr > 125) & (cr < 190) & (cb > 70) & (cb < 145)
    if method == "hsv":
        mask = np.uint8(hsv_skin * 255)
    elif method == "ycrcb":
        mask = np.uint8(ycrcb_skin * 255)
    else:
        mask = np.uint8((hsv_skin & ycrcb_skin) * 255)
    if morphology:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    image_area = image.shape[0] * image.shape[1]
    proposals = []
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)
        area = width * height
        aspect = width / max(1, height)
        if area < image_area * 0.001 or area > image_area * 0.35 or not 0.20 < aspect < 4.0:
            continue
        margin_x, margin_y = int(width * 0.08), int(height * 0.08)
        x1, y1 = max(0, x - margin_x), max(0, y - margin_y)
        x2, y2 = min(image.shape[1], x + width + margin_x), min(image.shape[0], y + height + margin_y)
        score = float(model.decision_function([feature(image[y1:y2, x1:x2], feature_mode)])[0])
        if score > -1.0:
            proposals.append(((x1, y1, x2, y2), score + 0.15))
    return proposals


def tighten_box(box: tuple[int, int, int, int], factor: float) -> tuple[int, int, int, int]:
    """Remove the training crop margin before writing the predicted box."""
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    width, height = (x2 - x1) * factor, (y2 - y1) * factor
    return (
        max(0, int(cx - width / 2)),
        max(0, int(cy - height / 2)),
        int(cx + width / 2),
        int(cy + height / 2),
    )


def refine_box(model: LinearSVC, image: np.ndarray, box: tuple[int, int, int, int], feature_mode: str = "hog") -> tuple[int, int, int, int]:
    """Locally optimize a candidate's position and dimensions using HOG score."""
    x1, y1, x2, y2 = box
    base_width, base_height = x2 - x1, y2 - y1
    best_box, best_score = box, -np.inf
    for width_scale in (0.85, 1.0, 1.15):
        for height_scale in (0.85, 1.0, 1.15):
            width = max(WINDOW, int(base_width * width_scale))
            height = max(WINDOW, int(base_height * height_scale))
            for dx in (-0.10, 0.0, 0.10):
                for dy in (-0.10, 0.0, 0.10):
                    cx = (x1 + x2) / 2 + dx * base_width
                    cy = (y1 + y2) / 2 + dy * base_height
                    nx1, ny1 = max(0, int(cx - width / 2)), max(0, int(cy - height / 2))
                    nx2 = min(image.shape[1], nx1 + width)
                    ny2 = min(image.shape[0], ny1 + height)
                    candidate = image[ny1:ny2, nx1:nx2]
                    if candidate.size == 0:
                        continue
                    score = float(model.decision_function([feature(candidate, feature_mode)])[0])
                    if score > best_score:
                        best_box, best_score = (nx1, ny1, nx2, ny2), score
    return best_box


def svm_candidates(image: np.ndarray, model: Any, stride: int = 80, pyramid: float = 1.25):
    height, width = image.shape[:2]
    all_boxes, all_scores = [], []
    scale = 1.0
    while True:
        resized = image if scale == 1 else cv2.resize(
            image, None, fx=1 / scale, fy=1 / scale, interpolation=cv2.INTER_AREA)
        h, w = resized.shape[:2]
        if min(h, w) < min(min(shape) for shape in DETECTION_SHAPES):
            break
        boxes, vectors = [], []
        for bw, bh in DETECTION_SHAPES:
            for y in range(0, h - bh + 1, stride):
                for x in range(0, w - bw + 1, stride):
                    boxes.append((int(x * width / w), int(y * height / h),
                                  int((x + bw) * width / w), int((y + bh) * height / h)))
                    vectors.append(feature(resized[y:y + bh, x:x + bw], "hog"))
        if boxes:
            all_boxes.extend(boxes)
            all_scores.extend(model.decision_function(np.asarray(vectors)))
        scale *= pyramid
    if not all_boxes:
        raise ValueError("Image is too small to produce candidate boxes")
    return np.asarray(all_boxes, dtype=np.int32), np.asarray(all_scores)


def classifier_feature(crop: np.ndarray) -> np.ndarray:
    rich = feature(crop, "rich")
    gray = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (64, 64))
    edges = cv2.Canny(gray, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        shape = [0., 0., 0.]
    else:
        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        perimeter = cv2.arcLength(largest, True)
        hull = cv2.contourArea(cv2.convexHull(largest))
        shape = [area / 4096, area / hull if hull else 0.,
                 4 * np.pi * area / (perimeter * perimeter) if perimeter else 0.]
    return np.concatenate((rich, shape))


def apply_delta(box, delta, image_shape):
    h, w = image_shape[:2]
    x1, y1, x2, y2 = map(float, box)
    bw, bh = x2 - x1, y2 - y1
    dx, dy = np.clip(delta[:2], -.6, .6)
    dw, dh = np.clip(delta[2:], -.7, .7)
    cx, cy = (x1 + x2) / 2 + dx * bw, (y1 + y2) / 2 + dy * bh
    nw, nh = bw * np.exp(dw), bh * np.exp(dh)
    result = (max(0, min(w - 1, int(cx - nw / 2))),
              max(0, min(h - 1, int(cy - nh / 2))),
              max(1, min(w, int(cx + nw / 2))),
              max(1, min(h, int(cy + nh / 2))))
    if result[2] <= result[0] or result[3] <= result[1]:
        raise ValueError(f"Regression produced invalid box: {result}")
    return result


def detect_classical(image: np.ndarray, svm: Any, classifier: Any, regressor: Any,
                     stride: int = 80, pyramid: float = 1.25, top_k: int = 100):
    if stride < 1 or not np.isfinite(pyramid) or pyramid <= 1 or top_k < 1:
        raise ValueError("Stride and top_k must be positive and pyramid must be greater than 1")
    boxes, scores = svm_candidates(image, svm, stride, pyramid)
    top = np.argsort(scores, kind="stable")[-top_k:]
    vectors = np.asarray([classifier_feature(image[y1:y2, x1:x2])
                          for x1, y1, x2, y2 in boxes[top]])
    selected = int(np.argmax(classifier.decision_function(vectors)))
    delta = regressor.predict(vectors[selected:selected + 1])[0]
    return apply_delta(boxes[top[selected]], delta, image.shape)


def regress_candidates(regressor: Any, image: np.ndarray, detections: list[tuple[tuple[int,int,int,int],float]], feature_mode: str, top_k: int = 20):
    if regressor is None or not detections:
        return detections
    ranked = sorted(detections, key=lambda item: item[1], reverse=True)[:top_k]
    vectors = [feature(image[y1:y2, x1:x2], feature_mode) for (x1,y1,x2,y2),_ in ranked]
    corrections = regressor.predict(np.asarray(vectors))
    result = []
    for ((x1,y1,x2,y2),score),(dx,dy,dw,dh) in zip(ranked, corrections):
        w,h=x2-x1,y2-y1
        cx=(x1+x2)/2+float(np.clip(dx,-.6,.6))*w
        cy=(y1+y2)/2+float(np.clip(dy,-.6,.6))*h
        nw=w*float(np.exp(np.clip(dw,-.7,.7))); nh=h*float(np.exp(np.clip(dh,-.7,.7)))
        bx1=max(0,int(cx-nw/2)); by1=max(0,int(cy-nh/2))
        bx2=min(image.shape[1],int(cx+nw/2)); by2=min(image.shape[0],int(cy+nh/2))
        if bx2>bx1 and by2>by1: result.append(((bx1,by1,bx2,by2),score))
    return result or ranked


def detect(
    model: LinearSVC,
    image: np.ndarray,
    include_sliding: bool = True,
    proposal_method: str = "none",
    use_morphology: bool = True,
    feature_mode: str = "hog",
    stride: int = STRIDE,
    pyramid_scale: float = PYRAMID_SCALE,
    refine: bool = True,
    regressor: Any = None,
    quality_regressor: Any = None,
    ranking_candidates: int = 100,
    use_quality_ranking: bool = True,
) -> tuple[int, int, int, int] | None:
    detections = []
    fallback_detection = None
    candidate_pool: list[tuple[tuple[int, int, int, int], float]] = []
    direct_svm = (proposal_method == "none" and regressor is None
                  and (not use_quality_ranking or quality_regressor is None))
    scale = 1.0
    while include_sliding:
        resized = cv2.resize(image, None, fx=1 / scale, fy=1 / scale, interpolation=cv2.INTER_AREA) if scale != 1 else image
        h, w = resized.shape[:2]
        if h < min(min(shape) for shape in DETECTION_SHAPES) or w < min(min(shape) for shape in DETECTION_SHAPES):
            break
        batch, boxes = [], []
        for box_width, box_height in DETECTION_SHAPES:
            if h < box_height or w < box_width:
                continue
            for y in range(0, h - box_height + 1, stride):
                for x in range(0, w - box_width + 1, stride):
                    boxes.append((x, y, x + box_width, y + box_height))
                    batch.append(feature(resized[y:y + box_height, x:x + box_width], feature_mode))
        if not batch:
            break
        scores = model.decision_function(np.asarray(batch))
        scale_x = image.shape[1] / w
        scale_y = image.shape[0] / h
        best_index = int(np.argmax(scores))
        best_local = boxes[best_index]
        candidate = (int(best_local[0]*scale_x), int(best_local[1]*scale_y),
                     int(best_local[2]*scale_x), int(best_local[3]*scale_y))
        if fallback_detection is None or float(scores[best_index]) > fallback_detection[1]:
            fallback_detection = (candidate, float(scores[best_index]))
        if direct_svm:
            scale *= pyramid_scale
            continue
        top_indices = np.argsort(scores)[-max(1, ranking_candidates):]
        for index in top_indices:
            box = boxes[int(index)]
            candidate_pool.append(((int(box[0]*scale_x), int(box[1]*scale_y),
                                    int(box[2]*scale_x), int(box[3]*scale_y)), float(scores[index])))
        for box, score in zip(boxes, scores):
            if score > 0:
                detections.append(((int(box[0] * scale_x), int(box[1] * scale_y), int(box[2] * scale_x), int(box[3] * scale_y)), float(score)))
        scale *= pyramid_scale
    if direct_svm:
        if fallback_detection is None:
            return None
        box = fallback_detection[0]
        return refine_box(model, image, box, feature_mode) if refine else box
    if proposal_method != "none":
        colour = colour_proposals(model, image, proposal_method, use_morphology, feature_mode)
        detections.extend(colour)
        candidate_pool.extend(colour)
    if not detections and fallback_detection is not None:
        detections.append(fallback_detection)
    if use_quality_ranking and quality_regressor is not None and candidate_pool:
        unique = {}
        for box, score in candidate_pool:
            unique[box] = max(score, unique.get(box, -np.inf))
        top = sorted(((box, score) for box, score in unique.items()),
                     key=lambda item: item[1], reverse=True)[:max(1, ranking_candidates)]
        vectors = [feature(image[y1:y2, x1:x2], feature_mode) for (x1,y1,x2,y2), _ in top]
        predicted_quality = quality_regressor.predict(np.asarray(vectors))
        selected_index = max(range(len(top)), key=lambda index: (float(predicted_quality[index]), top[index][1]))
        detections = [top[selected_index]]
    detections = regress_candidates(regressor, image, detections, feature_mode)
    kept = nms(detections)
    if not kept:
        return None
    return refine_box(model, image, kept[0][0], feature_mode) if refine else kept[0][0]


def run(args: argparse.Namespace) -> None:
    validation_mode = args.validation
    feature_mode = args.feature_mode
    if validation_mode:
        all_records = read_annotations(Path(args.annotations))
        users = sorted({str(record["user_id"]) for record in all_records})
        random.Random(args.seed).shuffle(users)
        validation_user_count = max(1, int(len(users) * args.validation_fraction))
        validation_users = set(users[:validation_user_count])
        train_records = [record for record in all_records if str(record["user_id"]) not in validation_users]
        records = [record for record in all_records if str(record["user_id"]) in validation_users]
        split_rng = random.Random(args.seed + 1)
        split_rng.shuffle(train_records)
        split_rng.shuffle(records)
        if args.max_validation_images:
            records = records[:args.max_validation_images]
        validation_config = model_config(args)
        validation_config["validation_fraction"] = args.validation_fraction
        validation_config["split_seed"] = args.seed
        validation_path = cache_path(args.model, validation_config)
        validation_model = str(Path(validation_path).with_name(Path(validation_path).stem + "_validation.joblib"))
        validation_args = argparse.Namespace(**vars(args))
        validation_args.model = validation_model
        if args.reuse_validation_model and Path(validation_model).exists():
            saved = joblib.load(validation_model)
            if not isinstance(saved, dict) or saved.get("schema") != MODEL_SCHEMA:
                raise ValueError("Legacy validation model has no compatible config metadata; retrain without --reuse-validation-model.")
            if saved.get("config") != model_config(validation_args):
                raise ValueError("Saved validation model configuration does not match requested settings; use a fresh model path or retrain.")
            model = saved["model"]
            model.box_regressor = saved.get("regressor")
            model.quality_regressor = saved.get("quality_regressor")
            print(f"Reusing validation model: {validation_model}")
        else:
            model = train(validation_args, train_records)[0]
        prediction_image_dir = Path(args.images)
        print(f"Validation split: {len(train_records)} training images, {len(records)} validation images, {len(validation_users)} held-out users")
    else:
        config = model_config(args)
        selected_path = cache_path(args.model, config)
        if args.reuse_model and selected_path.exists():
            saved = joblib.load(selected_path)
            if not isinstance(saved, dict) or saved.get("schema") != MODEL_SCHEMA or saved.get("config") != config:
                raise ValueError("Cached model metadata is missing or incompatible; remove the cache or train a fresh model.")
            model = saved["model"]
            model.box_regressor = saved.get("regressor")
            model.quality_regressor = saved.get("quality_regressor")
        elif args.train_final:
            args.model = str(selected_path)
            model = train(args)[0]
        else:
            raise FileNotFoundError(f"No compatible trained model at {selected_path}. Run with --train-final first.")
        records = None
        prediction_image_dir = None

    partial_output = Path(f"{args.output}.partial.csv")
    is_test_prediction = not validation_mode and bool(args.test_images)
    if is_test_prediction:
        test_dir = Path(args.test_images)
        records = [{"name": p.stem, "bboxes": []} for p in sorted(test_dir.iterdir()) if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        prediction_image_dir = test_dir
    elif not validation_mode:
        records = read_annotations(Path(args.annotations))
        prediction_image_dir = Path(args.images)
    rows, scores = [], []
    processed_ids = set()
    checkpoint_meta = Path(str(partial_output) + ".meta.json")
    checkpoint_signature = None
    if is_test_prediction:
        signature_payload = {"config": model_config(args),
                             "test_ids": sorted(Path(rec["name"]).stem for rec in records)}
        checkpoint_signature = hashlib.sha256(json.dumps(signature_payload, sort_keys=True).encode()).hexdigest()
    if is_test_prediction and partial_output.exists():
        if not checkpoint_meta.exists():
            raise ValueError(f"Checkpoint has no configuration metadata: {partial_output}. Remove the stale checkpoint before restarting.")
        metadata = json.loads(checkpoint_meta.read_text(encoding="utf-8"))
        if metadata.get("signature") != checkpoint_signature:
            raise ValueError(f"Checkpoint does not match the current model/test configuration: {partial_output}. Remove it before restarting.")
        checkpoint = pd.read_csv(partial_output)
        if "id" in checkpoint.columns:
            if checkpoint["id"].astype(str).duplicated().any():
                raise ValueError(f"Checkpoint {partial_output} contains duplicate IDs; remove it before resuming.")
            rows = checkpoint.to_dict("records")
            processed_ids = set(checkpoint["id"].astype(str))
            known_ids = {Path(rec["name"]).stem for rec in records}
            if not processed_ids.issubset(known_ids):
                raise ValueError(f"Checkpoint {partial_output} contains IDs not in the current test set.")
            print(f"Resuming from checkpoint: {len(rows)}/{len(records)} images already processed", flush=True)

    processed_count = len(processed_ids)
    skipped_images = []
    for rec in records:
        record_id = Path(rec["name"]).stem
        if record_id in processed_ids:
            continue
        img = cv2.imread(str(image_path(prediction_image_dir, rec["name"])))
        if img is None:
            skipped_images.append(record_id)
            continue
        box = detect(
            model,
            img,
            include_sliding=not args.no_sliding_window,
            proposal_method=args.proposal_method,
            use_morphology=not args.no_morphology,
            feature_mode=feature_mode,
            stride=args.stride,
            pyramid_scale=args.pyramid_scale,
            refine=args.refinement and not args.no_refinement,
            regressor=None if args.no_box_regression else getattr(model, "box_regressor", None),
            quality_regressor=getattr(model, "quality_regressor", None),
            ranking_candidates=args.ranking_candidates,
            use_quality_ranking=not args.no_quality_ranking,
        )
        if box is None:
            box = (0, 0, 0, 0)
        elif args.box_shrink < 1.0 and (args.no_box_regression or getattr(model, "box_regressor", None) is None):
            box = tighten_box(box, args.box_shrink)
        height, width = img.shape[:2]
        rows.append({
            "id": record_id,
            "x": box[0] / width,
            "y": box[1] / height,
            "w": (box[2] - box[0]) / width,
            "h": (box[3] - box[1]) / height,
        })
        processed_ids.add(record_id)
        processed_count += 1
        if rec["bboxes"] and box[2] > box[0]:
            truth = to_xyxy(rec["bboxes"][0], img.shape[1], img.shape[0])
            scores.append(iou(box, truth))
        if processed_count % min(args.checkpoint_every, 10) == 0 or processed_count == len(records):
            print(f"Evaluated {processed_count}/{len(records)} images", flush=True)
        if processed_count % args.checkpoint_every == 0:
            pd.DataFrame(rows).to_csv(partial_output, index=False)
            checkpoint_meta.write_text(json.dumps({"signature": checkpoint_signature}, sort_keys=True), encoding="utf-8")
            print(f"Processed {processed_count}/{len(records)} images; checkpoint saved", flush=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)
    if partial_output.exists():
        partial_output.unlink()
    if checkpoint_meta.exists():
        checkpoint_meta.unlink()
    print(f"Wrote {len(rows)} predictions to {args.output}")
    if skipped_images:
        print(f"WARNING: skipped {len(skipped_images)} unreadable images; first IDs: {skipped_images[:10]}", flush=True)
    if validation_mode and skipped_images:
        raise RuntimeError(f"Validation incomplete: {len(skipped_images)} images were unreadable")
    if is_test_prediction and len(rows) != len(records):
        raise RuntimeError(f"Test prediction incomplete: wrote {len(rows)} of {len(records)} images")
    if is_test_prediction:
        output_ids = [str(row["id"]) for row in rows]
        expected_ids = {Path(rec["name"]).stem for rec in records}
        if len(output_ids) != len(set(output_ids)) or set(output_ids) != expected_ids:
            raise RuntimeError("Test output IDs do not exactly match test images")
    if scores:
        print(f"Mean IoU: {np.mean(scores):.4f}; IoU >= 0.50: {np.mean(np.asarray(scores) >= .5):.2%}; IoU >= 0.75: {np.mean(np.asarray(scores) >= .75):.2%}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--images",
        default=str(DEFAULT_DATA_ROOT / "photos" / "train"),
        help="Training image directory (defaults to the KaggleHub Track A cache)",
    )
    p.add_argument(
        "--annotations",
        default=str(DEFAULT_DATA_ROOT / "train.csv"),
        help="Track A train.csv (defaults to the KaggleHub Track A cache)",
    )
    p.add_argument(
        "--test-images",
        default=str(DEFAULT_DATA_ROOT / "test"),
        help="Test-image directory for Kaggle predictions",
    )
    p.add_argument("--model", default="track_a_hog_linearsvc_v2.joblib", help="Model path; changing this forces a fresh model when desired")
    p.add_argument("--output", default="track_a_predictions.csv")
    p.add_argument("--negatives-per-image", type=int, default=10)
    p.add_argument("--max-train-images", type=int, default=5000, help="Number of training images; 0 uses all available images")
    p.add_argument("--box-shrink", type=float, default=0.833, help="Shrink detected crop to undo the 10%% training margin")
    p.add_argument("--proposal-method", choices=("none", "hsv", "ycrcb", "combined"), default="none", help="Colour-space contour proposal method")
    p.add_argument("--feature-mode", choices=("hog", "rich"), default="rich", help="Feature representation used for training and inference")
    p.add_argument("--no-morphology", action="store_true", help="Disable opening/closing after thresholding")
    p.add_argument("--no-sliding-window", action="store_true", help="Use only colour/contour proposals")
    p.add_argument("--hard-negative-images", type=int, default=0, help="Images used for hard-negative mining; disabled by default because the held-out pilot regressed")
    p.add_argument("--hard-negatives-per-image", type=int, default=5, help="Maximum mined negatives per image")
    p.add_argument("--quality-hard-negative-images", type=int, default=0, help="Mine high-scoring background proposals as ranker-only negatives; disabled for runtime")
    p.add_argument("--regression-samples-per-image", type=int, default=8, help="Jittered proposals per positive used to train box regression")
    p.add_argument("--no-box-regression", action="store_true", help="Disable box regression for an ablation run")
    p.add_argument("--ranking-candidates", type=int, default=100, help="SVM preselection count passed to the learned quality ranker")
    p.add_argument("--no-quality-ranking", action="store_true", help="Use the original highest-SVM-score selection for an ablation run")
    p.add_argument("--stride", type=int, default=80, help="Sliding-window stride; 64 is denser/slower, 96 is faster/coarser")
    p.add_argument("--pyramid-scale", type=float, default=1.25, help="Image-pyramid scale factor")
    p.add_argument("--refinement", action="store_true", help="Run slower local HOG box refinement after ranking/regression")
    p.add_argument("--no-refinement", action="store_true", help="Compatibility flag; refinement is disabled by default")
    p.add_argument("--validation", action="store_true", help="Evaluate on held-out people from train.csv instead of Kaggle test images")
    p.add_argument("--validation-fraction", type=float, default=0.2, help="Fraction of people reserved for validation")
    p.add_argument("--max-validation-images", type=int, default=1000, help="Maximum validation images (0 means all)")
    p.add_argument("--reuse-validation-model", action="store_true", help="Reuse the saved validation model and skip retraining")
    p.add_argument("--reuse-model", action="store_true", help="Load only a model whose saved feature/training configuration exactly matches")
    p.add_argument("--train-final", action="store_true", help="Train and save a configuration-keyed final model before inference")
    p.add_argument("--checkpoint-every", type=int, default=50, help="Save prediction checkpoints after this many images")
    p.add_argument("--C", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    run(args)


if __name__ == "__main__":
    main()
