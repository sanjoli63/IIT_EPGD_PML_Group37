# %% [markdown]
# # Track A — Person-independent validation

# %%
from pathlib import Path
import random
import cv2
import numpy as np
import pandas as pd
from IPython.display import display
from skimage.feature import hog
from skimage.feature import local_binary_pattern
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

SEED = 42
VALIDATION_FRACTION = 0.20
MAX_TRAIN_IMAGES = 10000
MAX_VALIDATION_IMAGES = 500
WINDOW = 64
STRIDE = 32
PYRAMID_SCALE = 1.25
MARGIN = 0.10
FEATURE_MODE = "rich"
MODEL_SCHEMA = 2

INPUT = Path("/kaggle/input")
WORKING = Path("/kaggle/working")
csv_files = list(INPUT.rglob("train.csv"))
if not csv_files:
    raise FileNotFoundError("Attach the Track A competition data using Add Data.")
TRAIN_CSV = csv_files[0]
ROOT = TRAIN_CSV.parent
IMAGE_DIR = next((p for p in (ROOT / "photos" / "train", ROOT / "train") if p.exists()), None)
if IMAGE_DIR is None:
    raise FileNotFoundError(f"Training images not found under {ROOT}")

table = pd.read_csv(TRAIN_CSV)
required = {"image_id", "x", "y", "w", "h", "user_id"}
if not required.issubset(table.columns):
    raise ValueError(f"Missing columns: {sorted(required - set(table.columns))}")

users = table.user_id.astype(str).unique().tolist()
random.Random(SEED).shuffle(users)
n_val_users = max(1, int(len(users) * VALIDATION_FRACTION))
val_users = set(users[:n_val_users])
train_table = table[~table.user_id.astype(str).isin(val_users)].sample(frac=1, random_state=SEED)
val_table = table[table.user_id.astype(str).isin(val_users)]
if MAX_TRAIN_IMAGES:
    train_table = train_table.head(MAX_TRAIN_IMAGES)
if MAX_VALIDATION_IMAGES:
    val_table = val_table.head(MAX_VALIDATION_IMAGES)
print(f"Train images: {len(train_table)}, validation images: {len(val_table)}")
print(f"Train users: {train_table.user_id.nunique()}, validation users: {val_table.user_id.nunique()}")

# %%
def image_path(image_id):
    for suffix in ("", ".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"):
        p = IMAGE_DIR / f"{image_id}{suffix}"
        if p.exists():
            return p
    return IMAGE_DIR / str(image_id)

def box_from_row(row, width, height):
    return (max(0, int(row.x * width)), max(0, int(row.y * height)),
            min(width, int((row.x + row.w) * width)),
            min(height, int((row.y + row.h) * height)))

def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2-x1) * max(0, y2-y1)
    aa = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    ab = max(0, b[2]-b[0]) * max(0, b[3]-b[1])
    return inter / max(1e-12, aa + ab - inter)

def crop_margin(image, box):
    x1, y1, x2, y2 = box
    w, h = x2-x1, y2-y1
    return image[max(0, int(y1-MARGIN*h)):min(image.shape[0], int(y2+MARGIN*h)),
                 max(0, int(x1-MARGIN*w)):min(image.shape[1], int(x2+MARGIN*w))]

def feat(crop, mode=FEATURE_MODE):
    gray = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (WINDOW, WINDOW))
    h = hog(gray, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), block_norm="L2-Hys")
    if mode == "hog":
        return h
    lbp = local_binary_pattern(gray, 8, 1, method="uniform")
    lbp_hist, _ = np.histogram(lbp, bins=np.arange(0, 11), range=(0, 10), density=True)
    colour = cv2.resize(crop, (WINDOW, WINDOW))
    hsv = cv2.cvtColor(colour, cv2.COLOR_BGR2HSV)
    ycc = cv2.cvtColor(colour, cv2.COLOR_BGR2YCrCb)
    hist_features = []
    for channel, high in [(hsv[:,:,0],180),(hsv[:,:,1],256),(hsv[:,:,2],256),(ycc[:,:,0],256),(ycc[:,:,1],256),(ycc[:,:,2],256)]:
        hist, _ = np.histogram(channel, bins=16, range=(0,high), density=True)
        hist_features.extend(hist)
    gx, gy = cv2.Sobel(gray,cv2.CV_32F,1,0), cv2.Sobel(gray,cv2.CV_32F,0,1)
    mag, angle = cv2.cartToPolar(gx,gy)
    edge, _ = np.histogram(angle,bins=9,range=(0,2*np.pi),weights=mag)
    edge = edge / max(edge.sum(), 1e-6)
    return np.concatenate([h, lbp_hist, np.asarray(hist_features), edge, [mag.mean(), mag.std()]])

def random_negative(image, truth, rng):
    h, w = image.shape[:2]
    for _ in range(100):
        side = rng.randint(WINDOW, max(WINDOW, min(h, w)))
        x, y = rng.randint(0, max(0, w-side)), rng.randint(0, max(0, h-side))
        candidate = (x, y, x+side, y+side)
        if iou(candidate, truth) < 0.1:
            return image[y:y+side, x:x+side]
    return image[:WINDOW, :WINDOW]

# %%
rng = random.Random(SEED)
X, y = [], []
for index, row in enumerate(train_table.itertuples(index=False), 1):
    image = cv2.imread(str(image_path(row.image_id)))
    if image is None:
        continue
    truth = box_from_row(row, image.shape[1], image.shape[0])
    X.append(feat(crop_margin(image, truth)))
    y.append(1)
    for _ in range(5):
        X.append(feat(random_negative(image, truth, rng)))
        y.append(0)
    if index % 500 == 0:
        print(f"Prepared {index}/{len(train_table)}")

model = make_pipeline(StandardScaler(), LinearSVC(C=0.01, class_weight="balanced",
                                                  max_iter=5000, random_state=SEED))
model.fit(np.asarray(X), y)
SPLIT_IDS = sorted(val_users)
MODEL_CONFIG = {"schema": MODEL_SCHEMA, "feature_mode": FEATURE_MODE, "window": WINDOW,
                "hog": [9, 8, 2], "seed": SEED, "validation_fraction": VALIDATION_FRACTION,
                "validation_users_sha256": __import__("hashlib").sha256("|".join(SPLIT_IDS).encode()).hexdigest(),
                "max_train_images": MAX_TRAIN_IMAGES, "negative_ratio": 5}
VALIDATION_MODEL_PATH = WORKING / f"track_a_validation_{FEATURE_MODE}_model.joblib"
import joblib
joblib.dump({"schema": MODEL_SCHEMA, "config": MODEL_CONFIG, "model": model}, VALIDATION_MODEL_PATH)
print("Training complete; saved config-bound model:", VALIDATION_MODEL_PATH)

# %%
def nms(detections, threshold=0.3):
    detections = sorted(detections, key=lambda item: item[1], reverse=True)
    kept = []
    for box, score in detections:
        if all(iou(box, old) < threshold for old, _ in kept):
            kept.append((box, score))
    return kept

def detect(image):
    detections, scale = [], 1.0
    while True:
        resized = image if scale == 1 else cv2.resize(image, None, fx=1/scale, fy=1/scale)
        h, w = resized.shape[:2]
        if h < WINDOW or w < WINDOW:
            break
        batch, boxes = [], []
        for yy in range(0, h-WINDOW+1, STRIDE):
            for xx in range(0, w-WINDOW+1, STRIDE):
                boxes.append((xx, yy, xx+WINDOW, yy+WINDOW))
                batch.append(feat(resized[yy:yy+WINDOW, xx:xx+WINDOW]))
        scores = model.decision_function(np.asarray(batch))
        for box, score in zip(boxes, scores):
            if score > 0:
                detections.append((tuple(int(v*scale) for v in box), float(score)))
        scale *= PYRAMID_SCALE
    kept = nms(detections)
    if not kept:
        return (0, 0, 0, 0)
    x1, y1, x2, y2 = kept[0][0]
    cx, cy = (x1+x2)/2, (y1+y2)/2
    w, h = (x2-x1)/1.2, (y2-y1)/1.2
    return (max(0, int(cx-w/2)), max(0, int(cy-h/2)),
            min(image.shape[1], int(cx+w/2)), min(image.shape[0], int(cy+h/2)))

# %%
results = []
for index, row in enumerate(val_table.itertuples(index=False), 1):
    image = cv2.imread(str(image_path(row.image_id)))
    if image is None:
        continue
    truth = box_from_row(row, image.shape[1], image.shape[0])
    prediction = detect(image)
    score = iou(prediction, truth)
    results.append({"id": row.image_id, "user_id": row.user_id,
                    "iou": score, "truth_area": row.w*row.h,
                    "truth_aspect": row.w/max(row.h, 1e-12),
                    "pred_x": prediction[0]/image.shape[1],
                    "pred_y": prediction[1]/image.shape[0],
                    "pred_w": (prediction[2]-prediction[0])/image.shape[1],
                    "pred_h": (prediction[3]-prediction[1])/image.shape[0]})
    if index % 50 == 0:
        print(f"Evaluated {index}/{len(val_table)}")

result = pd.DataFrame(results).sort_values("iou")
result.to_csv(WORKING / "validation_predictions.csv", index=False)
scores = result.iou.to_numpy()
print(f"Mean IoU: {scores.mean():.4f}")
print(f"IoU >= 0.50: {(scores >= .50).mean():.2%}")
print(f"IoU >= 0.75: {(scores >= .75).mean():.2%}")
display(result.head(10))
