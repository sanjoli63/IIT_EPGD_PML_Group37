# %% [markdown]
# # Hand Gesture Detection — Track A
#
# Kaggle-ready classical computer-vision notebook script.
# Uses HOG, LinearSVC, an image pyramid, sliding windows, and NMS.
#
# %%
from pathlib import Path
import random
import hashlib
import json

import cv2
import joblib
import numpy as np
import pandas as pd
from IPython.display import display
from skimage.feature import hog
from skimage.feature import local_binary_pattern
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.ensemble import ExtraTreesRegressor

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

KAGGLE_INPUT = Path("/kaggle/input")
KAGGLE_WORKING = Path("/kaggle/working")
SUBMISSION_PATH = KAGGLE_WORKING / "submission.csv"
CHECKPOINT_PATH = KAGGLE_WORKING / "submission.partial.csv"

WINDOW = 64
STRIDE = 64                 # Use 32 for denser, slower inference.
PYRAMID_SCALE = 1.25
MARGIN = 0.10
MAX_TRAIN_IMAGES = 10000    # Set to 0 to use all labelled images.
NEGATIVES_PER_IMAGE = 5
CHECKPOINT_EVERY = 50
FEATURE_MODE = "rich"       # "hog" or "rich"
MODEL_SCHEMA = 4
DETECTION_SHAPES = ((48, 48), (64, 64), (80, 80), (96, 96), (128, 128),
                    (64, 96), (96, 64), (80, 112), (112, 80), (48, 80), (80, 48))
REGRESSION_SAMPLES_PER_IMAGE = 8
RANKING_CANDIDATES = 100

# %%
# Locate the attached competition data under /kaggle/input.
train_csv_candidates = list(KAGGLE_INPUT.rglob("train.csv"))
if not train_csv_candidates:
    raise FileNotFoundError("train.csv not found. Attach Track A data using Kaggle's Add Data panel.")

TRAIN_CSV = train_csv_candidates[0]
DATA_ROOT = TRAIN_CSV.parent
TRAIN_IMAGES = next((p for p in (DATA_ROOT / "photos" / "train", DATA_ROOT / "train") if p.exists()), None)
TEST_IMAGES = next((p for p in (DATA_ROOT / "test", DATA_ROOT / "photos" / "test") if p.exists()), None)
if TRAIN_IMAGES is None or TEST_IMAGES is None:
    raise FileNotFoundError(f"Could not locate train/test directories below {DATA_ROOT}")

train_table = pd.read_csv(TRAIN_CSV)
print("Dataset root:", DATA_ROOT)
print("Train rows:", len(train_table))
display(train_table.head())

# %%
def find_image(directory: Path, image_id: str) -> Path:
    direct = directory / image_id
    if direct.exists():
        return direct
    for suffix in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"):
        candidate = directory / f"{image_id}{suffix}"
        if candidate.exists():
            return candidate
    return direct


def normalized_to_xyxy(row, width: int, height: int):
    x1 = int(float(row.x) * width)
    y1 = int(float(row.y) * height)
    x2 = int(float(row.x + row.w) * width)
    y2 = int(float(row.y + row.h) * height)
    return max(0, x1), max(0, y1), min(width, x2), min(height, y2)


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return intersection / max(1e-12, area_a + area_b - intersection)


def crop_with_margin(image, box):
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    x1 = max(0, int(x1 - MARGIN * width))
    y1 = max(0, int(y1 - MARGIN * height))
    x2 = min(image.shape[1], int(x2 + MARGIN * width))
    y2 = min(image.shape[0], int(y2 + MARGIN * height))
    return image[y1:y2, x1:x2]


def feature_vector(crop, mode):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (WINDOW, WINDOW), interpolation=cv2.INTER_AREA)
    h = hog(gray, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), block_norm="L2-Hys")
    if mode == "hog":
        return h
    lbp = local_binary_pattern(gray, 8, 1, method="uniform")
    lbp_hist, _ = np.histogram(lbp, bins=np.arange(0, 11), range=(0, 10), density=True)
    hsv = cv2.cvtColor(cv2.resize(crop, (WINDOW, WINDOW)), cv2.COLOR_BGR2HSV)
    ycc = cv2.cvtColor(cv2.resize(crop, (WINDOW, WINDOW)), cv2.COLOR_BGR2YCrCb)
    colour = []
    for channel, high in [(hsv[:,:,0],180),(hsv[:,:,1],256),(hsv[:,:,2],256),(ycc[:,:,0],256),(ycc[:,:,1],256),(ycc[:,:,2],256)]:
        hist, _ = np.histogram(channel, bins=16, range=(0,high), density=True)
        colour.extend(hist)
    gx, gy = cv2.Sobel(gray,cv2.CV_32F,1,0), cv2.Sobel(gray,cv2.CV_32F,0,1)
    mag, angle = cv2.cartToPolar(gx,gy)
    edge, _ = np.histogram(angle,bins=9,range=(0,2*np.pi),weights=mag)
    edge = edge / max(edge.sum(), 1e-6)
    return np.concatenate([h, lbp_hist, np.asarray(colour), edge, [mag.mean(), mag.std()]])


def random_negative(image, truth, rng):
    h, w = image.shape[:2]
    for _ in range(100):
        side = rng.randint(WINDOW, max(WINDOW, min(h, w)))
        x = rng.randint(0, max(0, w - side))
        y = rng.randint(0, max(0, h - side))
        candidate = (x, y, x + side, y + side)
        x_overlap = max(0, min(candidate[2], truth[2]) - max(candidate[0], truth[0]))
        y_overlap = max(0, min(candidate[3], truth[3]) - max(candidate[1], truth[1]))
        truth_area = max(1, (truth[2]-truth[0]) * (truth[3]-truth[1]))
        if iou(candidate, truth) < 0.1 and x_overlap*y_overlap/truth_area < 0.05:
            return image[y:y + side, x:x + side]
    return None

# %%
# Build positive and negative HOG samples, then train a classical LinearSVC.
rng = random.Random(SEED)
records = list(train_table.itertuples(index=False))
if MAX_TRAIN_IMAGES > 0:
    rng.shuffle(records)
    records = records[:MAX_TRAIN_IMAGES]

features, labels, regression_features, regression_targets = [], [], [], []
quality_features, quality_targets = [], []
for index, row in enumerate(records, start=1):
    image = cv2.imread(str(find_image(TRAIN_IMAGES, str(row.image_id))))
    if image is None:
        continue
    truth = normalized_to_xyxy(row, image.shape[1], image.shape[0])
    positive_vector = feature_vector(crop_with_margin(image, truth), FEATURE_MODE)
    features.append(positive_vector)
    labels.append(1)
    quality_features.append(positive_vector)
    quality_targets.append(.69)
    x1, y1, x2, y2 = truth
    tw, th = x2 - x1, y2 - y1
    tcx, tcy = (x1 + x2) / 2, (y1 + y2) / 2
    for _ in range(REGRESSION_SAMPLES_PER_IMAGE):
        pw = max(24, int(tw * rng.uniform(.78, 1.28)))
        ph = max(24, int(th * rng.uniform(.78, 1.28)))
        pcx = tcx + rng.uniform(-.22, .22) * tw
        pcy = tcy + rng.uniform(-.22, .22) * th
        px1, py1 = max(0, int(pcx - pw / 2)), max(0, int(pcy - ph / 2))
        px2, py2 = min(image.shape[1], int(pcx + pw / 2)), min(image.shape[0], int(pcy + ph / 2))
        pw, ph = px2 - px1, py2 - py1
        if pw >= 16 and ph >= 16:
            pcx, pcy = (px1 + px2) / 2, (py1 + py2) / 2
            proposal_vector = feature_vector(image[py1:py2, px1:px2], FEATURE_MODE)
            regression_features.append(proposal_vector)
            regression_targets.append([(tcx - pcx) / pw, (tcy - pcy) / ph, np.log(tw / pw), np.log(th / ph)])
            if _ < 4:
                quality_features.append(proposal_vector)
                quality_targets.append(iou((px1, py1, px2, py2), truth))
    for _ in range(NEGATIVES_PER_IMAGE):
        negative = random_negative(image, truth, rng)
        if negative is not None:
            negative_vector = feature_vector(negative, FEATURE_MODE)
            features.append(negative_vector)
            labels.append(0)
            quality_features.append(negative_vector)
            quality_targets.append(0.0)
    if index % 500 == 0:
        print(f"Prepared {index}/{len(records)} training images")

MODEL_CONFIG = {"schema": MODEL_SCHEMA, "feature_mode": FEATURE_MODE, "window": WINDOW,
                "hog": [9, 8, 2], "seed": SEED, "max_train_images": MAX_TRAIN_IMAGES,
                "negative_ratio": NEGATIVES_PER_IMAGE, "stride": STRIDE,
                "pyramid_scale": PYRAMID_SCALE}
MODEL_PATH = KAGGLE_WORKING / f"track_a_{FEATURE_MODE}_model.joblib"
model = make_pipeline(
    StandardScaler(),
    LinearSVC(C=0.01, class_weight="balanced", max_iter=5000, random_state=SEED),
)
model.fit(np.asarray(features), labels)
box_regressor = ExtraTreesRegressor(n_estimators=40, min_samples_leaf=3, max_features=.8,
                                    n_jobs=-1, random_state=SEED)
box_regressor.fit(np.asarray(regression_features), np.asarray(regression_targets))
quality_regressor = ExtraTreesRegressor(n_estimators=40, min_samples_leaf=5, max_features=.35,
                                        n_jobs=-1, random_state=SEED)
quality_regressor.fit(np.asarray(quality_features), np.asarray(quality_targets))
print("Box regressor proposals:", len(regression_features))
MODEL_CONFIG["detection_shapes"] = DETECTION_SHAPES
MODEL_CONFIG["architecture"] = "hog-linear-svm-quality-ranker-box-regression-v2"
MODEL_CONFIG["regression_samples_per_image"] = REGRESSION_SAMPLES_PER_IMAGE
MODEL_CONFIG["regressor_config"] = {"kind": "ExtraTreesRegressor", "n_estimators": 40,
                                    "min_samples_leaf": 3, "max_features": .8}
MODEL_CONFIG["ranker_config"] = {"kind": "ExtraTreesRegressor", "n_estimators": 40,
                                 "min_samples_leaf": 5, "max_features": .35,
                                 "proposal_top_k": RANKING_CANDIDATES}
joblib.dump({"schema": MODEL_SCHEMA, "config": MODEL_CONFIG, "model": model,
             "regressor": box_regressor, "quality_regressor": quality_regressor}, MODEL_PATH)
print("Training complete:", MODEL_PATH)

# %%
def nms(detections, threshold=0.3):
    detections = sorted(detections, key=lambda item: item[1], reverse=True)
    kept = []
    for box, score in detections:
        if all(iou(box, old_box) < threshold for old_box, _ in kept):
            kept.append((box, score))
    return kept


def detect_hand(image):
    detections = []
    candidate_pool = []
    fallback = None
    scale = 1.0
    while True:
        resized = image if scale == 1.0 else cv2.resize(image, None, fx=1 / scale, fy=1 / scale, interpolation=cv2.INTER_AREA)
        height, width = resized.shape[:2]
        if height < min(min(shape) for shape in DETECTION_SHAPES) or width < min(min(shape) for shape in DETECTION_SHAPES):
            break
        batch, boxes = [], []
        for box_width, box_height in DETECTION_SHAPES:
            if width < box_width or height < box_height:
                continue
            for y in range(0, height - box_height + 1, STRIDE):
                for x in range(0, width - box_width + 1, STRIDE):
                    boxes.append((x, y, x + box_width, y + box_height))
                    batch.append(feature_vector(resized[y:y + box_height, x:x + box_width], FEATURE_MODE))
        if not batch:
            scale *= PYRAMID_SCALE
            continue
        scores = model.decision_function(np.asarray(batch))
        scale_x, scale_y = image.shape[1] / width, image.shape[0] / height
        best_index = int(np.argmax(scores))
        bx, by, ex, ey = boxes[best_index]
        best = (int(bx*scale_x), int(by*scale_y), int(ex*scale_x), int(ey*scale_y))
        if fallback is None or float(scores[best_index]) > fallback[1]:
            fallback = (best, float(scores[best_index]))
        for candidate_index in np.argsort(scores)[-RANKING_CANDIDATES:]:
            bx, by, ex, ey = boxes[int(candidate_index)]
            candidate_pool.append(((int(bx*scale_x), int(by*scale_y),
                                    int(ex*scale_x), int(ey*scale_y)), float(scores[candidate_index])))
        for box, score in zip(boxes, scores):
            if score > 0:
                detections.append(((int(box[0]*scale_x), int(box[1]*scale_y),
                                    int(box[2]*scale_x), int(box[3]*scale_y)), float(score)))
        scale *= PYRAMID_SCALE
    if not detections and fallback is not None:
        detections = [fallback]

    unique_candidates = {}
    for box, score in candidate_pool:
        unique_candidates[box] = max(score, unique_candidates.get(box, -np.inf))
    ranked_pool = sorted(unique_candidates.items(), key=lambda item: item[1], reverse=True)[:RANKING_CANDIDATES]
    if ranked_pool:
        quality_vectors = [feature_vector(image[y1:y2, x1:x2], FEATURE_MODE)
                           for (x1,y1,x2,y2), _ in ranked_pool]
        qualities = quality_regressor.predict(np.asarray(quality_vectors))
        selected = max(range(len(ranked_pool)), key=lambda i: (float(qualities[i]), ranked_pool[i][1]))
        detections = [ranked_pool[selected]]

    ranked = sorted(detections, key=lambda item: item[1], reverse=True)[:30]
    if ranked:
        vectors = [feature_vector(image[y1:y2, x1:x2], FEATURE_MODE)
                   for (x1, y1, x2, y2), _ in ranked]
        corrections = box_regressor.predict(np.asarray(vectors))
        regressed = []
        for ((x1, y1, x2, y2), score), (dx, dy, dw, dh) in zip(ranked, corrections):
            w, h = x2 - x1, y2 - y1
            cx, cy = (x1+x2)/2 + np.clip(dx, -.6, .6)*w, (y1+y2)/2 + np.clip(dy, -.6, .6)*h
            rw, rh = w*np.exp(np.clip(dw, -.7, .7)), h*np.exp(np.clip(dh, -.7, .7))
            bx1, by1 = max(0, int(cx-rw/2)), max(0, int(cy-rh/2))
            bx2, by2 = min(image.shape[1], int(cx+rw/2)), min(image.shape[0], int(cy+rh/2))
            if bx2 > bx1 and by2 > by1:
                regressed.append(((bx1, by1, bx2, by2), score))
        detections = regressed or ranked
    kept = nms(detections)
    if not kept:
        return (0, 0, 0, 0)
    x1, y1, x2, y2 = kept[0][0]
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    width, height = (x2 - x1), (y2 - y1)
    return max(0, int(cx - width / 2)), max(0, int(cy - height / 2)), min(image.shape[1], int(cx + width / 2)), min(image.shape[0], int(cy + height / 2))

# %%
# Predict the Kaggle test set. A partial CSV is saved every 50 images.
test_files = sorted(p for p in TEST_IMAGES.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
CHECKPOINT_META_PATH = Path(str(CHECKPOINT_PATH) + ".meta.json")
RUN_SIGNATURE = hashlib.sha256(json.dumps({"model": MODEL_CONFIG,
                                            "test_ids": [p.stem for p in test_files]},
                                           sort_keys=True).encode()).hexdigest()
rows = []
processed = set()
if CHECKPOINT_PATH.exists():
    if not CHECKPOINT_META_PATH.exists():
        raise ValueError("Checkpoint has no configuration metadata; delete the stale partial CSV before resuming.")
    if json.loads(CHECKPOINT_META_PATH.read_text()).get("signature") != RUN_SIGNATURE:
        raise ValueError("Checkpoint model/test configuration mismatch; delete the stale partial CSV before resuming.")
    checkpoint = pd.read_csv(CHECKPOINT_PATH)
    if checkpoint.id.astype(str).duplicated().any():
        raise ValueError("Checkpoint contains duplicate image IDs; remove it before rerunning inference.")
    rows = checkpoint.to_dict("records")
    processed = set(checkpoint["id"].astype(str))
    known_test_ids = {p.stem for p in test_files}
    if not processed.issubset(known_test_ids):
        raise ValueError("Checkpoint contains IDs not present in the current Kaggle test set.")
    print(f"Resuming from {len(rows)}/{len(test_files)} checkpointed images")

for index, image_path in enumerate(test_files, start=1):
    image_id = image_path.stem
    if image_id in processed:
        continue
    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"Unreadable test image: {image_path}")
    x1, y1, x2, y2 = detect_hand(image)
    height, width = image.shape[:2]
    rows.append({"id": image_id, "x": x1 / width, "y": y1 / height, "w": max(0, x2 - x1) / width, "h": max(0, y2 - y1) / height})
    processed.add(image_id)
    if len(rows) % CHECKPOINT_EVERY == 0:
        pd.DataFrame(rows).to_csv(CHECKPOINT_PATH, index=False)
        CHECKPOINT_META_PATH.write_text(json.dumps({"signature": RUN_SIGNATURE}))
        print(f"Processed {len(rows)}/{len(test_files)}; checkpoint saved")

submission = pd.DataFrame(rows, columns=["id", "x", "y", "w", "h"])
if len(submission) != len(test_files) or submission.id.astype(str).duplicated().any():
    raise ValueError(f"Incomplete/duplicate submission: {len(submission)} rows for {len(test_files)} test files")
if set(submission.id.astype(str)) != {p.stem for p in test_files}:
    raise ValueError("Submission IDs do not exactly match Kaggle test image IDs")
values = submission[["x", "y", "w", "h"]].to_numpy(dtype=float)
if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
    raise ValueError("Submission contains non-finite or non-normalized coordinates")
if ((submission.x + submission.w > 1.000001) | (submission.y + submission.h > 1.000001) |
    (submission.w <= 0) | (submission.h <= 0)).any():
    raise ValueError("Submission contains invalid or zero-area boxes")
submission.to_csv(SUBMISSION_PATH, index=False)
if CHECKPOINT_PATH.exists():
    CHECKPOINT_PATH.unlink()
if CHECKPOINT_META_PATH.exists():
    CHECKPOINT_META_PATH.unlink()
print("Submission written to:", SUBMISSION_PATH)
display(pd.read_csv(SUBMISSION_PATH).head())
