# Archived experimental notebook; the supported inference notebook is at the repository root.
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
from sklearn.ensemble import ExtraTreesRegressor

SEED = 42
VALIDATION_FRACTION = 0.20
MAX_TRAIN_IMAGES = 5000
MAX_VALIDATION_IMAGES = 500
WINDOW = 64
STRIDE = 80
PYRAMID_SCALE = 1.25
MARGIN = 0.10
FEATURE_MODE = "rich"
MODEL_SCHEMA = 4
DETECTION_SHAPES = ((48, 48), (64, 64), (80, 80), (96, 96), (128, 128),
                    (64, 96), (96, 64), (80, 112), (112, 80), (48, 80), (80, 48))
REGRESSION_SAMPLES_PER_IMAGE = 4
RANKING_CANDIDATES = 100
QUALITY_HARD_NEGATIVE_IMAGES = 0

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
val_table = val_table.sample(frac=1, random_state=SEED + 1)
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
        x_overlap = max(0, min(candidate[2], truth[2]) - max(candidate[0], truth[0]))
        y_overlap = max(0, min(candidate[3], truth[3]) - max(candidate[1], truth[1]))
        truth_area = max(1, (truth[2]-truth[0]) * (truth[3]-truth[1]))
        if iou(candidate, truth) < 0.1 and x_overlap*y_overlap/truth_area < 0.05:
            return image[y:y+side, x:x+side]
    return None


def mine_ranker_negatives(model, image, truth, limit=5):
    scale = min(1.0, 640 / max(image.shape[:2]))
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image
    sh, sw = small.shape[:2]
    sx, sy = image.shape[1]/sw, image.shape[0]/sh
    tx1, ty1, tx2, ty2 = int(truth[0]/sx), int(truth[1]/sy), int(truth[2]/sx), int(truth[3]/sy)
    hard=[]
    for bw,bh in DETECTION_SHAPES:
        if sw<bw or sh<bh: continue
        boxes,vectors=[],[]
        for yy in range(0,sh-bh+1,STRIDE):
            for xx in range(0,sw-bw+1,STRIDE):
                box=(xx,yy,xx+bw,yy+bh)
                ix=max(0,min(box[2],tx2)-max(box[0],tx1)); iy=max(0,min(box[3],ty2)-max(box[1],ty1))
                inter=ix*iy; gt_area=max(1,(tx2-tx1)*(ty2-ty1)); union=bw*bh+gt_area-inter
                if inter/max(union,1)>=.1 or inter/gt_area>=.05: continue
                boxes.append(box); vectors.append(feat(small[yy:yy+bh,xx:xx+bw]))
        if boxes:
            scores=model.decision_function(np.asarray(vectors))
            hard.extend((float(score),vec) for score,vec in zip(scores,vectors) if score>0)
    hard.sort(key=lambda item:item[0],reverse=True)
    return [item[1] for item in hard[:limit]]

# %%
rng = random.Random(SEED)
X, y, regression_features, regression_targets = [], [], [], []
quality_features, quality_targets = [], []
for index, row in enumerate(train_table.itertuples(index=False), 1):
    image = cv2.imread(str(image_path(row.image_id)))
    if image is None:
        continue
    truth = box_from_row(row, image.shape[1], image.shape[0])
    positive_vector = feat(crop_margin(image, truth))
    X.append(positive_vector)
    y.append(1)
    quality_features.append(positive_vector)
    quality_targets.append(.69)
    x1, y1, x2, y2 = truth
    tw, th = x2-x1, y2-y1
    tcx, tcy = (x1+x2)/2, (y1+y2)/2
    for _ in range(REGRESSION_SAMPLES_PER_IMAGE):
        pw, ph = max(24, int(tw * rng.uniform(.78, 1.28))), max(24, int(th * rng.uniform(.78, 1.28)))
        pcx, pcy = tcx + rng.uniform(-.22, .22)*tw, tcy + rng.uniform(-.22, .22)*th
        px1, py1 = max(0, int(pcx-pw/2)), max(0, int(pcy-ph/2))
        px2, py2 = min(image.shape[1], int(pcx+pw/2)), min(image.shape[0], int(pcy+ph/2))
        pw, ph = px2-px1, py2-py1
        if pw >= 16 and ph >= 16:
            pcx, pcy = (px1+px2)/2, (py1+py2)/2
            proposal_vector = feat(image[py1:py2, px1:px2])
            regression_features.append(proposal_vector)
            regression_targets.append([(tcx-pcx)/pw, (tcy-pcy)/ph, np.log(tw/pw), np.log(th/ph)])
            if _ < 4:
                quality_features.append(proposal_vector)
                quality_targets.append(iou((px1,py1,px2,py2), truth))
    for _ in range(5):
        negative = random_negative(image, truth, rng)
        if negative is not None:
            negative_vector = feat(negative)
            X.append(negative_vector)
            y.append(0)
            quality_features.append(negative_vector)
            quality_targets.append(0.0)
    if index % 500 == 0:
        print(f"Prepared {index}/{len(train_table)}")

model = make_pipeline(StandardScaler(), LinearSVC(C=0.01, class_weight="balanced",
                                                  max_iter=5000, random_state=SEED))
model.fit(np.asarray(X), y)
box_regressor = ExtraTreesRegressor(n_estimators=40, min_samples_leaf=3, max_features=.8,
                                    n_jobs=-1, random_state=SEED)
box_regressor.fit(np.asarray(regression_features), np.asarray(regression_targets))
quality_regressor = ExtraTreesRegressor(n_estimators=40, min_samples_leaf=5, max_features=.35,
                                        n_jobs=-1, random_state=SEED)
quality_hard_features=[]
for row in train_table.head(QUALITY_HARD_NEGATIVE_IMAGES).itertuples(index=False):
    image=cv2.imread(str(image_path(row.image_id)))
    if image is not None:
        truth=box_from_row(row,image.shape[1],image.shape[0])
        quality_hard_features.extend(mine_ranker_negatives(model,image,truth,limit=5))
if quality_hard_features:
    quality_features.extend(quality_hard_features)
    quality_targets.extend([0.0]*len(quality_hard_features))
    print("Mined ranker-only hard negatives:",len(quality_hard_features))
quality_regressor.fit(np.asarray(quality_features), np.asarray(quality_targets))
SPLIT_IDS = sorted(val_users)
MODEL_CONFIG = {"schema": MODEL_SCHEMA, "feature_mode": FEATURE_MODE, "window": WINDOW,
                "hog": [9, 8, 2], "seed": SEED, "validation_fraction": VALIDATION_FRACTION,
                "validation_users_sha256": __import__("hashlib").sha256("|".join(SPLIT_IDS).encode()).hexdigest(),
                "max_train_images": MAX_TRAIN_IMAGES, "negative_ratio": 5,
                "stride": STRIDE, "pyramid_scale": PYRAMID_SCALE,
                "architecture": "hog-linear-svm-quality-ranker-box-regression-v2",
                "detection_shapes": DETECTION_SHAPES,
                "regression_samples_per_image": REGRESSION_SAMPLES_PER_IMAGE,
                "regressor_config": {"kind": "ExtraTreesRegressor", "n_estimators": 40,
                                     "min_samples_leaf": 3, "max_features": .8},
                "ranker_config": {"kind": "ExtraTreesRegressor", "n_estimators": 40,
                                  "min_samples_leaf": 5, "max_features": .35,
                                  "proposal_top_k": RANKING_CANDIDATES,
                                  "quality_hard_negative_images": QUALITY_HARD_NEGATIVE_IMAGES}}
VALIDATION_MODEL_PATH = WORKING / f"track_a_validation_{FEATURE_MODE}_model.joblib"
import joblib
joblib.dump({"schema": MODEL_SCHEMA, "config": MODEL_CONFIG, "model": model,
             "regressor": box_regressor, "quality_regressor": quality_regressor}, VALIDATION_MODEL_PATH)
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
    fallback = None
    candidate_pool = []
    while True:
        resized = image if scale == 1 else cv2.resize(image, None, fx=1/scale, fy=1/scale)
        h, w = resized.shape[:2]
        if h < min(min(shape) for shape in DETECTION_SHAPES) or w < min(min(shape) for shape in DETECTION_SHAPES):
            break
        batch, boxes = [], []
        for bw, bh in DETECTION_SHAPES:
            if w < bw or h < bh:
                continue
            for yy in range(0, h-bh+1, STRIDE):
                for xx in range(0, w-bw+1, STRIDE):
                    boxes.append((xx, yy, xx+bw, yy+bh))
                    batch.append(feat(resized[yy:yy+bh, xx:xx+bw]))
        if not batch:
            scale *= PYRAMID_SCALE
            continue
        scores = model.decision_function(np.asarray(batch))
        sx, sy = image.shape[1]/w, image.shape[0]/h
        best_index = int(np.argmax(scores))
        bx, by, ex, ey = boxes[best_index]
        best = (int(bx*sx), int(by*sy), int(ex*sx), int(ey*sy))
        if fallback is None or float(scores[best_index]) > fallback[1]:
            fallback = (best, float(scores[best_index]))
        for candidate_index in np.argsort(scores)[-RANKING_CANDIDATES:]:
            bx, by, ex, ey = boxes[int(candidate_index)]
            candidate_pool.append(((int(bx*sx), int(by*sy), int(ex*sx), int(ey*sy)), float(scores[candidate_index])))
        for box, score in zip(boxes, scores):
            if score > 0:
                detections.append(((int(box[0]*sx), int(box[1]*sy),
                                    int(box[2]*sx), int(box[3]*sy)), float(score)))
        scale *= PYRAMID_SCALE
    if not detections and fallback is not None:
        detections = [fallback]
    unique_candidates = {}
    for box, score in candidate_pool:
        unique_candidates[box] = max(score, unique_candidates.get(box, -np.inf))
    ranked_pool = sorted(unique_candidates.items(), key=lambda item: item[1], reverse=True)[:RANKING_CANDIDATES]
    if ranked_pool:
        vectors = [feat(image[y1:y2, x1:x2]) for (x1,y1,x2,y2), _ in ranked_pool]
        qualities = quality_regressor.predict(np.asarray(vectors))
        selected = max(range(len(ranked_pool)), key=lambda i: (float(qualities[i]), ranked_pool[i][1]))
        detections = [ranked_pool[selected]]
    ranked = sorted(detections, key=lambda item: item[1], reverse=True)[:30]
    if ranked:
        vectors = [feat(image[y1:y2, x1:x2]) for (x1,y1,x2,y2), _ in ranked]
        corrections = box_regressor.predict(np.asarray(vectors))
        regressed = []
        for ((x1,y1,x2,y2), score), (dx,dy,dw,dh) in zip(ranked, corrections):
            bw,bh=x2-x1,y2-y1
            cx,cy=(x1+x2)/2+np.clip(dx,-.6,.6)*bw,(y1+y2)/2+np.clip(dy,-.6,.6)*bh
            rw,rh=bw*np.exp(np.clip(dw,-.7,.7)),bh*np.exp(np.clip(dh,-.7,.7))
            bx1,by1=max(0,int(cx-rw/2)),max(0,int(cy-rh/2))
            bx2,by2=min(image.shape[1],int(cx+rw/2)),min(image.shape[0],int(cy+rh/2))
            if bx2>bx1 and by2>by1: regressed.append(((bx1,by1,bx2,by2),score))
        detections = regressed or ranked
    kept = nms(detections)
    if not kept:
        return (0, 0, 0, 0)
    x1, y1, x2, y2 = kept[0][0]
    cx, cy = (x1+x2)/2, (y1+y2)/2
    w, h = x2-x1, y2-y1
    return (max(0, int(cx-w/2)), max(0, int(cy-h/2)),
            min(image.shape[1], int(cx+w/2)), min(image.shape[0], int(cy+h/2)))

# %%
results = []
for index, row in enumerate(val_table.itertuples(index=False), 1):
    image = cv2.imread(str(image_path(row.image_id)))
    if image is None:
        raise RuntimeError(f"Unreadable validation image: {row.image_id}")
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
if len(result) != len(val_table) or result.id.astype(str).duplicated().any():
    raise RuntimeError(f"Incomplete/duplicate validation predictions: {len(result)} of {len(val_table)}")
result.to_csv(WORKING / "validation_predictions.csv", index=False)
scores = result.iou.to_numpy()
print(f"Mean IoU: {scores.mean():.4f}")
print(f"IoU >= 0.50: {(scores >= .50).mean():.2%}")
print(f"IoU >= 0.75: {(scores >= .75).mean():.2%}")
display(result.head(10))
