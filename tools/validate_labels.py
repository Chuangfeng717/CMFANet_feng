# -*- coding: utf-8 -*-
"""校验转换结果：列数一致性、坐标范围、以及把多边形栅格化回 mask 与原 GT 比 IoU。"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"D:\Program\CMFANet-main\data_root")
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else r"D:\Program\CMFANet-main\_conv_test")
SPLIT, SUB = "val", "val2017"

for task, src in [("detection-object", None),
                  ("seg-drivable-10", ROOT / "da_seg_annotations/bdd_seg_gt" / SPLIT),
                  ("seg-lane-11", ROOT / "ll_seg_annotations/bdd_lane_gt" / SPLIT)]:
    d = OUT / task / "labels" / SUB
    files = sorted(d.glob("*.txt"))
    bad_cols, bad_range, empty = 0, 0, 0
    colsets = set()
    for f in files:
        rows = [ln.split() for ln in f.read_text().strip().splitlines() if ln.strip()]
        if not rows:
            empty += 1
            continue
        lens = {len(r) for r in rows}
        colsets.add(tuple(sorted(lens)))
        if len(lens) != 1:
            bad_cols += 1
        vals = np.array([list(map(float, r[1:])) for r in rows if len(r) == max(lens)])
        if vals.size and (vals.min() < 0 or vals.max() > 1):
            bad_range += 1
    print(f"[{task}] files={len(files)} 列数集合={colsets} 行数不一致={bad_cols} 越界={bad_range} 空文件={empty}")

# ---- 几何还原检查 ----
print("\n把多边形填回 mask，与原 GT 比 IoU：")
for task, src, is_lane in [("seg-drivable-10", ROOT / "da_seg_annotations/bdd_seg_gt" / SPLIT, False),
                           ("seg-lane-11", ROOT / "ll_seg_annotations/bdd_lane_gt" / SPLIT, True)]:
    ious = []
    for f in sorted((OUT / task / "labels" / SUB).glob("*.txt"))[:30]:
        gt = cv2.imread(str(src / f"{f.stem}.png"), cv2.IMREAD_GRAYSCALE)
        if gt is None:
            continue
        gt = (gt > 0).astype(np.uint8)
        H, W = gt.shape
        pred = np.zeros((H, W), np.uint8)
        for ln in f.read_text().strip().splitlines():
            v = list(map(float, ln.split()))
            pts = np.array(v[1:], dtype=np.float32).reshape(-1, 2)
            pts[:, 0] *= W
            pts[:, 1] *= H
            cv2.fillPoly(pred, [pts.astype(np.int32)], 1)
        inter = int((pred & gt).sum())
        union = int((pred | gt).sum())
        ious.append(inter / union if union else 1.0)
    if ious:
        print(f"  {task}: n={len(ious)} IoU mean={np.mean(ious):.3f} min={np.min(ious):.3f} "
              f"p25={np.percentile(ious,25):.3f} 像素占比 GT={gt.mean():.4f}")
