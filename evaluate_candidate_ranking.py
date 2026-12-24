"""Measure whether classifier-ranked windows contain an accurate hand box."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd

from track_a_detector import (DEFAULT_DATA_ROOT, DETECTION_SHAPES, feature, image_path,
                              iou, read_annotations, to_xyxy)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True, help="Saved held-out validation model")
    parser.add_argument("--images", type=Path, default=DEFAULT_DATA_ROOT / "photos" / "train")
    parser.add_argument("--annotations", type=Path, default=DEFAULT_DATA_ROOT / "train.csv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fraction", type=float, default=.2)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--stride", type=int, default=64)
    parser.add_argument("--output", type=Path, default=Path("candidate_ranking.csv"))
    args = parser.parse_args()

    artifact = joblib.load(args.model)
    model, mode = artifact["model"], artifact["config"]["feature_mode"]
    quality_rank = artifact.get("quality_regressor")
    records = read_annotations(args.annotations)
    people = sorted({str(r["user_id"]) for r in records})
    random.Random(args.seed).shuffle(people)
    heldout = set(people[:max(1, int(len(people)*args.fraction))])
    selected = [r for r in records if str(r["user_id"]) in heldout]
    train_records = [r for r in records if str(r["user_id"]) not in heldout]
    split_rng = random.Random(args.seed + 1)
    split_rng.shuffle(train_records)
    split_rng.shuffle(selected)
    selected = selected[:args.limit or None]

    results = []
    for index, rec in enumerate(selected, 1):
        image = cv2.imread(str(image_path(args.images, rec["name"])))
        if image is None:
            continue
        h, w = image.shape[:2]
        truth = to_xyxy(rec["bboxes"][0], w, h)
        detections = []
        quality_candidates = []
        scale = 1.0
        while True:
            resized = image if scale == 1 else cv2.resize(image, None, fx=1/scale, fy=1/scale,
                                                           interpolation=cv2.INTER_AREA)
            rh, rw = resized.shape[:2]
            if min(rh, rw) < min(min(shape) for shape in DETECTION_SHAPES):
                break
            sx, sy = w/rw, h/rh
            for bw, bh in DETECTION_SHAPES:
                if rw < bw or rh < bh:
                    continue
                boxes, vectors = [], []
                for y in range(0, rh-bh+1, args.stride):
                    for x in range(0, rw-bw+1, args.stride):
                        boxes.append((int(x*sx), int(y*sy), int((x+bw)*sx), int((y+bh)*sy)))
                        vectors.append(feature(resized[y:y+bh, x:x+bw], mode))
                if boxes:
                    vectors_array = np.asarray(vectors)
                    scores = model.decision_function(vectors_array)
                    detections.extend((box, float(score)) for box, score in zip(boxes, scores))
                    if quality_rank is not None:
                        qualities = quality_rank.predict(vectors_array)
                        quality_candidates.extend((box, float(score), float(quality))
                                                  for box, score, quality in zip(boxes, scores, qualities))
            scale *= artifact["config"].get("pyramid_scale", 1.25)
        detections.sort(key=lambda item: item[1], reverse=True)
        ious = [iou(box, truth) for box, _ in detections]
        best_rank = int(np.argmax(ious)) if ious else -1
        quality_selected_iou = 0.0
        quality_all_iou = 0.0
        quality_regressed_iou = 0.0
        if detections and quality_rank is not None:
            rank_pool = detections[:100]
            rank_vectors = [feature(image[y1:y2, x1:x2], mode) for (x1,y1,x2,y2), _ in rank_pool]
            quality_values = quality_rank.predict(np.asarray(rank_vectors))
            chosen = max(range(len(rank_pool)), key=lambda j: (float(quality_values[j]), rank_pool[j][1]))
            chosen_box = rank_pool[chosen][0]
            quality_selected_iou = iou(chosen_box, truth)
            if quality_candidates:
                best_quality_box, _, _ = max(quality_candidates, key=lambda item: (item[2], item[1]))
                quality_all_iou = iou(best_quality_box, truth)
            if artifact.get("regressor") is not None:
                (x1,y1,x2,y2), _score = rank_pool[chosen]
                dx,dy,dw,dh = artifact["regressor"].predict(np.asarray([rank_vectors[chosen]]))[0]
                bw,bh=x2-x1,y2-y1
                cx,cy=(x1+x2)/2+np.clip(dx,-.6,.6)*bw,(y1+y2)/2+np.clip(dy,-.6,.6)*bh
                rw,rh=bw*np.exp(np.clip(dw,-.7,.7)),bh*np.exp(np.clip(dh,-.7,.7))
                refined=(max(0,int(cx-rw/2)),max(0,int(cy-rh/2)),min(w,int(cx+rw/2)),min(h,int(cy+rh/2)))
                quality_regressed_iou=iou(refined,truth)
        top = detections[:20]
        regressed = []
        if top and artifact.get("regressor") is not None:
            vectors = [feature(image[y1:y2, x1:x2], mode) for (x1,y1,x2,y2), _ in top]
            corrections = artifact["regressor"].predict(np.asarray(vectors))
            for ((x1,y1,x2,y2), score), (dx,dy,dw,dh) in zip(top, corrections):
                bw,bh=x2-x1,y2-y1
                cx,cy=(x1+x2)/2+np.clip(dx,-.6,.6)*bw,(y1+y2)/2+np.clip(dy,-.6,.6)*bh
                rw,rh=bw*np.exp(np.clip(dw,-.7,.7)),bh*np.exp(np.clip(dh,-.7,.7))
                bx1,by1=max(0,int(cx-rw/2)),max(0,int(cy-rh/2))
                bx2,by2=min(w,int(cx+rw/2)),min(h,int(cy+rh/2))
                if bx2>bx1 and by2>by1: regressed.append((bx1,by1,bx2,by2))
        reg_iou = [iou(box, truth) for box in regressed]
        vote_iou = 0.0
        if regressed:
            support = [sum(1/(j+1) for j, other in enumerate(regressed) if iou(box, other) >= .30)
                       for box in regressed]
            anchor = int(np.argmax(support))
            cluster = [j for j, other in enumerate(regressed) if iou(regressed[anchor], other) >= .30]
            weights = np.asarray([1/(j+1) for j in cluster], dtype=float)
            voted = tuple(int(np.average([regressed[j][k] for j in cluster], weights=weights)) for k in range(4))
            vote_iou = iou(voted, truth)
        first_half_rank = next((rank+1 for rank, value in enumerate(ious) if value >= .5), 0)
        row = {"image_id": rec["name"], "candidate_count": len(ious),
               "top1_iou": max(ious[:1], default=0), "top5_oracle_iou": max(ious[:5], default=0),
               "top20_oracle_iou": max(ious[:20], default=0),
               "all_candidate_oracle_iou": max(ious, default=0),
               "quality_ranked_iou": quality_selected_iou,
               "quality_all_windows_iou": quality_all_iou,
               "quality_ranked_regressed_iou": quality_regressed_iou,
               "regressed_top1_iou": reg_iou[0] if reg_iou else 0,
               "regressed_top20_oracle_iou": max(reg_iou, default=0),
               "regressed_vote_iou": vote_iou,
               "best_candidate_score_rank": best_rank + 1 if best_rank >= 0 else 0,
               "first_candidate_rank_with_iou_0_5": first_half_rank}
        results.append(row)
        print(f"{index}/{len(selected)}: top1={row['top1_iou']:.3f}, top20={row['top20_oracle_iou']:.3f}, oracle={row['all_candidate_oracle_iou']:.3f}", flush=True)

    table = pd.DataFrame(results)
    table.to_csv(args.output, index=False)
    print("Mean top1 IoU:", round(float(table.top1_iou.mean()), 4))
    print("Mean top-20 oracle IoU:", round(float(table.top20_oracle_iou.mean()), 4))
    print("Mean all-window oracle IoU:", round(float(table.all_candidate_oracle_iou.mean()), 4))
    print("Mean quality-ranked top-100 IoU:", round(float(table.quality_ranked_iou.mean()), 4))
    print("Mean quality-ranked all-window IoU:", round(float(table.quality_all_windows_iou.mean()), 4))
    print("Mean quality-ranked + regressed IoU:", round(float(table.quality_ranked_regressed_iou.mean()), 4))
    print("Mean regressed top1 IoU:", round(float(table.regressed_top1_iou.mean()), 4))
    print("Mean regressed top-20 oracle IoU:", round(float(table.regressed_top20_oracle_iou.mean()), 4))
    print("Mean vote-selected IoU:", round(float(table.regressed_vote_iou.mean()), 4))
    print("Top-20 candidate recall @ IoU .5:", f"{((table.first_candidate_rank_with_iou_0_5 > 0) & (table.first_candidate_rank_with_iou_0_5 <= 20)).mean():.2%}")
    print("Saved", args.output)


if __name__ == "__main__":
    main()
