"""Measure sliding-window proposal recall on a fixed person-independent split."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from track_a_detector import DEFAULT_DATA_ROOT, DETECTION_SHAPES, iou, read_annotations, to_xyxy, image_path


def sliding_proposals(image: np.ndarray, stride: int, pyramid: float, shapes: tuple[tuple[int, int], ...]):
    boxes = []
    scale = 1.0
    while True:
        small = image if scale == 1 else cv2.resize(image, None, fx=1 / scale, fy=1 / scale, interpolation=cv2.INTER_AREA)
        h, w = small.shape[:2]
        if min(h, w) < min(min(shape) for shape in shapes):
            break
        sx, sy = image.shape[1] / w, image.shape[0] / h
        for bw, bh in shapes:
            if w < bw or h < bh:
                continue
            for y in range(0, h - bh + 1, stride):
                for x in range(0, w - bw + 1, stride):
                    boxes.append((int(x*sx), int(y*sy), int((x+bw)*sx), int((y+bh)*sy)))
        scale *= pyramid
    return boxes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, default=DEFAULT_DATA_ROOT / "photos" / "train")
    parser.add_argument("--annotations", type=Path, default=DEFAULT_DATA_ROOT / "train.csv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fraction", type=float, default=.2)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--stride", type=int, default=32)
    parser.add_argument("--pyramid", type=float, default=1.25)
    parser.add_argument("--output", type=Path, default=Path("candidate_recall.csv"))
    args = parser.parse_args()

    records = read_annotations(args.annotations)
    people = sorted({str(r["user_id"]) for r in records})
    random.Random(args.seed).shuffle(people)
    held_out = set(people[:max(1, int(len(people)*args.fraction))])
    validation = [r for r in records if str(r["user_id"]) in held_out]
    train_records = [r for r in records if str(r["user_id"]) not in held_out]
    split_rng = random.Random(args.seed + 1)
    split_rng.shuffle(train_records)
    split_rng.shuffle(validation)
    validation = validation[:args.limit or None]
    shapes = DETECTION_SHAPES
    rows=[]
    for i, rec in enumerate(validation,1):
        im=cv2.imread(str(image_path(args.images,rec["name"])))
        if im is None or not rec["bboxes"]: continue
        gt=to_xyxy(rec["bboxes"][0],im.shape[1],im.shape[0])
        proposals=sliding_proposals(im,args.stride,args.pyramid,shapes)
        best=max((iou(box,gt) for box in proposals),default=0.)
        rows.append({"image_id":rec["name"],"user_id":rec["user_id"],"best_proposal_iou":best,
                     "recall_0_3":best>=.3,"recall_0_5":best>=.5,"proposal_count":len(proposals),
                     "gt_area_fraction":(gt[2]-gt[0])*(gt[3]-gt[1])/(im.shape[0]*im.shape[1]),
                     "gt_aspect":(gt[2]-gt[0])/max(1,gt[3]-gt[1])})
        if i%10==0: print(f"{i}/{len(validation)}")
    result=pd.DataFrame(rows)
    result.to_csv(args.output,index=False)
    print(f"Candidate recall images={len(result)} Mean best IoU={result.best_proposal_iou.mean():.4f} Recall@0.3={result.recall_0_3.mean():.2%} Recall@0.5={result.recall_0_5.mean():.2%}")
    print("Best proposal IoU by hand-size quartile:")
    print(result.groupby(pd.qcut(result.gt_area_fraction,4,duplicates="drop")).best_proposal_iou.mean())
    print("Saved",args.output)


if __name__ == "__main__":
    main()
