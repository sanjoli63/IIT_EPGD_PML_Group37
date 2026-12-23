# %% [markdown]
# # Hand Gesture Detection — Track A
#
# Kaggle-ready classical computer-vision notebook script.
# Uses HOG, LinearSVC, an image pyramid, sliding windows, and NMS.
#
# %%
from pathlib import Path
import random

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

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

KAGGLE_INPUT = Path("/kaggle/input")
KAGGLE_WORKING = Path("/kaggle/working")
SUBMISSION_PATH = KAGGLE_WORKING / "submission.csv"
CHECKPOINT_PATH = KAGGLE_WORKING / "submission.partial.csv"

WINDOW = 64
STRIDE = 32                 # Use 16 for better localization but slower inference.
PYRAMID_SCALE = 1.25
MARGIN = 0.10
MAX_TRAIN_IMAGES = 10000    # Set to 0 to use all labelled images.
NEGATIVES_PER_IMAGE = 5
CHECKPOINT_EVERY = 50
FEATURE_MODE = "rich"       # "hog" or "rich"
MODEL_SCHEMA = 2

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
        if iou(candidate, truth) < 0.1:
            return image[y:y + side, x:x + side]
    return image[:WINDOW, :WINDOW]

# %%
# Build positive and negative HOG samples, then train a classical LinearSVC.
rng = random.Random(SEED)
records = list(train_table.itertuples(index=False))
if MAX_TRAIN_IMAGES > 0:
    rng.shuffle(records)
    records = records[:MAX_TRAIN_IMAGES]

features, labels = [], []
for index, row in enumerate(records, start=1):
    image = cv2.imread(str(find_image(TRAIN_IMAGES, str(row.image_id))))
    if image is None:
        continue
    truth = normalized_to_xyxy(row, image.shape[1], image.shape[0])
    features.append(feature_vector(crop_with_margin(image, truth), FEATURE_MODE))
    labels.append(1)
    for _ in range(NEGATIVES_PER_IMAGE):
        features.append(feature_vector(random_negative(image, truth, rng), FEATURE_MODE))
        labels.append(0)
    if index % 500 == 0:
        print(f"Prepared {index}/{len(records)} training images")

MODEL_CONFIG = {"schema": MODEL_SCHEMA, "feature_mode": FEATURE_MODE, "window": WINDOW,
                "hog": [9, 8, 2], "seed": SEED, "max_train_images": MAX_TRAIN_IMAGES,
                "negative_ratio": NEGATIVES_PER_IMAGE}
MODEL_PATH = KAGGLE_WORKING / f"track_a_{FEATURE_MODE}_model.joblib"
model = make_pipeline(
    StandardScaler(),
    LinearSVC(C=0.01, class_weight="balanced", max_iter=5000, random_state=SEED),
)
model.fit(np.asarray(features), labels)
joblib.dump({"schema": MODEL_SCHEMA, "config": MODEL_CONFIG, "model": model}, MODEL_PATH)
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
    scale = 1.0
    while True:
        resized = image if scale == 1.0 else cv2.resize(image, None, fx=1 / scale, fy=1 / scale, interpolation=cv2.INTER_AREA)
        height, width = resized.shape[:2]
        if height < WINDOW or width < WINDOW:
            break
        batch, boxes = [], []
        for y in range(0, height - WINDOW + 1, STRIDE):
            for x in range(0, width - WINDOW + 1, STRIDE):
                boxes.append((x, y, x + WINDOW, y + WINDOW))
                batch.append(feature_vector(resized[y:y + WINDOW, x:x + WINDOW], FEATURE_MODE))
        scores = model.decision_function(np.asarray(batch))
        for box, score in zip(boxes, scores):
            if score > 0:
                detections.append((tuple(int(value * scale) for value in box), float(score)))
        scale *= PYRAMID_SCALE

    kept = nms(detections)
    if not kept:
        return (0, 0, 0, 0)
    x1, y1, x2, y2 = kept[0][0]
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    width, height = (x2 - x1) / 1.2, (y2 - y1) / 1.2
    return max(0, int(cx - width / 2)), max(0, int(cy - height / 2)), min(image.shape[1], int(cx + width / 2)), min(image.shape[0], int(cy + height / 2))

# %%
# Predict the Kaggle test set. A partial CSV is saved every 50 images.
test_files = sorted(p for p in TEST_IMAGES.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
rows = []
processed = set()
if CHECKPOINT_PATH.exists():
    checkpoint = pd.read_csv(CHECKPOINT_PATH)
    rows = checkpoint.to_dict("records")
    processed = set(checkpoint["id"].astype(str))
    print(f"Resuming from {len(rows)}/{len(test_files)} checkpointed images")

for index, image_path in enumerate(test_files, start=1):
    image_id = image_path.stem
    if image_id in processed:
        continue
    image = cv2.imread(str(image_path))
    if image is None:
        continue
    x1, y1, x2, y2 = detect_hand(image)
    height, width = image.shape[:2]
    rows.append({"id": image_id, "x": x1 / width, "y": y1 / height, "w": max(0, x2 - x1) / width, "h": max(0, y2 - y1) / height})
    processed.add(image_id)
    if len(rows) % CHECKPOINT_EVERY == 0:
        pd.DataFrame(rows).to_csv(CHECKPOINT_PATH, index=False)
        print(f"Processed {len(rows)}/{len(test_files)}; checkpoint saved")

pd.DataFrame(rows, columns=["id", "x", "y", "w", "h"]).to_csv(SUBMISSION_PATH, index=False)
if CHECKPOINT_PATH.exists():
    CHECKPOINT_PATH.unlink()
print("Submission written to:", SUBMISSION_PATH)
display(pd.read_csv(SUBMISSION_PATH).head())
