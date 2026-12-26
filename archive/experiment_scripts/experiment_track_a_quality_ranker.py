"""Train/evaluate a separate candidate ranker while keeping the SVM frozen."""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

from track_a_detector import (DEFAULT_DATA_ROOT, DETECTION_SHAPES, feature, image_path,
                              iou, read_annotations, to_xyxy)


def candidates(image, model, mode, stride, pyramid):
    h0, w0 = image.shape[:2]
    all_boxes, all_scores, all_features = [], [], []
    scale = 1.0
    while True:
        small = image if scale == 1 else cv2.resize(image, None, fx=1/scale, fy=1/scale,
                                                    interpolation=cv2.INTER_AREA)
        h, w = small.shape[:2]
        if min(h, w) < 48:
            break
        sx, sy = w0/w, h0/h
        for bw, bh in DETECTION_SHAPES:
            if w < bw or h < bh:
                continue
            boxes, vectors = [], []
            for y in range(0, h-bh+1, stride):
                for x in range(0, w-bw+1, stride):
                    boxes.append((int(x*sx), int(y*sy), int((x+bw)*sx), int((y+bh)*sy)))
                    vectors.append(feature(small[y:y+bh, x:x+bw], mode))
            if boxes:
                arr = np.asarray(vectors)
                scores = model.decision_function(arr)
                all_boxes.extend(boxes); all_scores.extend(scores.tolist()); all_features.extend(arr)
        scale *= pyramid
    return np.asarray(all_boxes, dtype=np.int32), np.asarray(all_scores), np.asarray(all_features)


def rank_features(raw_features, boxes, scores, image_shape):
    h, w = image_shape[:2]
    x1, y1, x2, y2 = boxes.T.astype(float)
    bw, bh = np.maximum(1, x2-x1), np.maximum(1, y2-y1)
    # Image-relative geometry lets the ranker distinguish scale and position.
    geom = np.column_stack([scores, x1/w, y1/h, bw/w, bh/h, bw/bh,
                            (bw*bh)/(w*h), (x1+x2)/(2*w), (y1+y2)/(2*h),
                            np.minimum.reduce([x1/w, y1/h, (w-x2)/w, (h-y2)/h])])
    return np.hstack([raw_features, geom.astype(np.float32)])


def quality_targets(boxes, truths):
    if not truths:
        return np.zeros(len(boxes), dtype=float)
    # Explicitly exclude overlap with every annotated hand from hard negatives.
    return np.asarray([max(iou(tuple(map(int, b)), t) for t in truths) for b in boxes])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=Path("track_a_hog_linearsvc_v2_rich_d121cd465f7c_validation.joblib"))
    ap.add_argument("--annotations", type=Path, default=DEFAULT_DATA_ROOT/"train.csv")
    ap.add_argument("--images", type=Path, default=DEFAULT_DATA_ROOT/"photos"/"train")
    ap.add_argument("--validation-csv", type=Path, default=Path("quality_ranker_validation.csv"))
    ap.add_argument("--train-ranker-images", type=int, default=100)
    ap.add_argument("--stride", type=int, default=80)
    ap.add_argument("--pyramid", type=float, default=1.25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", type=Path, default=Path("quality_ranker_comparison.csv"))
    ap.add_argument("--ranker", type=Path, default=Path("track_a_quality_ranker.joblib"))
    args = ap.parse_args()

    saved = joblib.load(args.model)
    svm = saved["model"]                     # frozen: never fit or mutate
    mode = saved["config"]["feature_mode"]
    table = pd.read_csv(args.annotations)
    val_ids = set(pd.read_csv(args.validation_csv).id.astype(str))
    val = table[table.image_id.astype(str).isin(val_ids)].copy()
    if len(val) != len(val_ids):
        raise ValueError(f"Validation IDs matched {len(val)} of {len(val_ids)} annotations")
    # Reconstruct the complete held-out user split, not just the 500 listed
    # rows, so sibling images from any validation person cannot enter ranker fit.
    users = sorted(table.user_id.astype(str).unique().tolist())
    random.Random(args.seed).shuffle(users)
    heldout_users = set(users[:max(1, int(len(users)*.20))])
    if not set(val.user_id.astype(str)).issubset(heldout_users):
        raise ValueError("Validation CSV does not match the configured person-held-out split")
    train = table[~table.user_id.astype(str).isin(heldout_users)].sample(frac=1, random_state=args.seed)
    train = train.head(args.train_ranker_images)
    print(f"Frozen SVM: {args.model}; ranker train images={len(train)}; held-out people/images={val.user_id.nunique()}/{len(val)}", flush=True)

    # Ranker data: high-IoU positives, medium-IoU proposals, and top-scoring
    # background windows. Every negative is checked against all image labels.
    X, y = [], []
    rng = random.Random(args.seed)
    for number, row in enumerate(train.itertuples(index=False), 1):
        im = cv2.imread(str(image_path(args.images, str(row.image_id))))
        if im is None: raise FileNotFoundError(f"Unreadable training image {row.image_id}")
        truths = [to_xyxy([row.x,row.y,row.w,row.h], im.shape[1], im.shape[0])]
        boxes, scores, raw = candidates(im, svm, mode, args.stride, args.pyramid)
        q = quality_targets(boxes, truths)
        hard = np.flatnonzero(q <= .05)
        hard = hard[np.argsort(scores[hard])[-20:]]
        hi = np.flatnonzero(q >= .50)
        med = np.flatnonzero((q >= .10) & (q < .50))
        if len(hi): hi = rng.sample(hi.tolist(), min(8, len(hi)))
        if len(med): med = rng.sample(med.tolist(), min(8, len(med)))
        chosen = np.unique(np.concatenate([hard, np.asarray(hi,dtype=int), np.asarray(med,dtype=int)]))
        X.append(rank_features(raw[chosen], boxes[chosen], scores[chosen], im.shape))
        y.append(q[chosen])
        if number % 25 == 0: print(f"Mined ranker data from {number}/{len(train)} train images", flush=True)
    X, y = np.vstack(X), np.concatenate(y)
    print(f"Ranker samples={len(y)}; high IoU={(y>=.5).sum()}, medium={((y>=.1)&(y<.5)).sum()}, hard negatives={(y<=.05).sum()}", flush=True)
    ranker = ExtraTreesRegressor(n_estimators=60, min_samples_leaf=4, max_features=.25,
                                 n_jobs=-1, random_state=args.seed)
    ranker.fit(X, y)
    joblib.dump({"ranker": ranker, "svm_path": str(args.model), "feature_mode": mode,
                 "stride": args.stride, "pyramid": args.pyramid, "train_users": sorted(set(train.user_id.astype(str)))}, args.ranker)

    # Same complete candidate pool for all three methods on the exact 500 IDs.
    output=[]; overlay_dir=Path("quality_ranker_comparison_overlays"); overlay_dir.mkdir(exist_ok=True)
    for n, row in enumerate(val.itertuples(index=False),1):
        im=cv2.imread(str(image_path(args.images,str(row.image_id))))
        if im is None: raise FileNotFoundError(f"Unreadable validation image {row.image_id}")
        truth=to_xyxy([row.x,row.y,row.w,row.h],im.shape[1],im.shape[0])
        boxes,scores,raw=candidates(im,svm,mode,args.stride,args.pyramid)
        q=quality_targets(boxes,[truth]); feats=rank_features(raw,boxes,scores,im.shape)
        estimate=ranker.predict(feats)
        svm_i=int(np.argmax(scores)); quality_i=int(np.argmax(estimate))
        normalized=(scores-scores.min())/max(1e-9,float(scores.max()-scores.min()))
        combined_i=int(np.argmax(estimate+.10*normalized))
        recall=max(q,default=0)
        for method,idx in (("svm",svm_i),("quality",quality_i),("combined",combined_i)):
            output.append({"id":str(row.image_id),"user_id":str(row.user_id),"method":method,
                           "iou":float(q[idx]),"candidate_recall":float(recall),"score":float(scores[idx]),
                           "box_area":float((boxes[idx,2]-boxes[idx,0])*(boxes[idx,3]-boxes[idx,1])/(im.shape[0]*im.shape[1]))})
        if n<=30:
            canvas=im.copy()
            for idx,color,label in ((svm_i,(0,0,255),"SVM"),(quality_i,(255,128,0),"quality"),(combined_i,(0,220,0),"combined")):
                b=boxes[idx]; cv2.rectangle(canvas,(b[0],b[1]),(b[2],b[3]),color,2)
                cv2.putText(canvas,f"{label} IoU {q[idx]:.2f}",(b[0],max(20,b[1]-5)),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1)
            cv2.rectangle(canvas,(truth[0],truth[1]),(truth[2],truth[3]),(255,255,255),2)
            cv2.imwrite(str(overlay_dir/f"{n:03d}_{Path(str(row.image_id)).stem}.jpg"),canvas)
        if n%25==0: print(f"Evaluated {n}/{len(val)}",flush=True)
    result=pd.DataFrame(output); result.to_csv(args.output,index=False)
    for method,g in result.groupby("method"):
        print(method,"images",len(g),"mean IoU",round(g.iou.mean(),4),"IoU>=.5",round((g.iou>=.5).mean(),4),"IoU>=.75",round((g.iou>=.75).mean(),4),"wrong-region/FP IoU<.1",round((g.iou<.1).mean(),4))
    print("Candidate recall: mean",round(float(result[result.method=='svm'].candidate_recall.mean()),4),
          "recall@.5",round(float((result[result.method=='svm'].candidate_recall>=.5).mean()),4))
    print("Saved",args.output,"and overlays",overlay_dir)


if __name__ == "__main__": main()
