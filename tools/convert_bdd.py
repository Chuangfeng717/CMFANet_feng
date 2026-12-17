# -*- coding: utf-8 -*-
"""[已废弃] 旧版转换脚本：分割标签走 JSON→PNG→重采样(48/32点) 两跳，精度损失明显。

实测（val 1200 张，对 GT 掩膜）：可行驶区域 IoU 0.9476、车道线 0.8241。
现在请用 tools/convert_bdd_poly2txt.py（可行驶 IoU 0.9855、车道线 0.9790）。
本脚本仅保留用于复现旧标签，**不要**再跑它，否则会覆盖新的分割标签。

把 BDD100K 原始目录转换成 CMFANet (task='multi') 加载器要求的格式。

目标布局（与 data_smoke 一致，加载器 multi_img2label_paths 的要求）：
    <out>/
      images/train2017/*.jpg            <- junction 指向原图
      images/val2017/*.jpg
      detection-object/labels/<split>/*.txt    cls cx cy w h       (5 列)
      seg-drivable-10/labels/<split>/*.txt     cls x1 y1 ...      (定长多边形)
      seg-lane-11/labels/<split>/*.txt         cls x1 y1 ...
      bdd-multi.yaml

要点：
  * 加载器用 `np.array(rows, dtype=float32)` 读标签 -> 同一文件内所有行的列数必须一致，
    所以每条轮廓都重采样成固定点数（drivable=32 点，lane=8 点）。
  * 坐标必须落在 [0,1]（verify_image_label 里有断言）。
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

VEHICLES = {"car": 0, "bus": 1, "truck": 2, "train": 3}
CLASS_DRIVABLE = 0   # 分割标签统一用类 0：
CLASS_LANE = 0        # 1) verify_image_label 要求 max(cls) <= len(names)，
                      # 2) data['nc']=len(names) 会赋给模型，必须等于检测类数(4)
                      # 而 polygons2masks(color=1) 只看是否 >0，所以类 id 不影响 mask

N_DRIVABLE = 48   # 可行驶区域多边形点数（还原 IoU≈0.96）
N_LANE = 32       # 车道线多边形点数（还原 IoU≈0.77）
MIN_AREA_DRIVABLE = 200
MIN_AREA_LANE = 60
MAX_POLY_DRIVABLE = 2
MAX_POLY_LANE = 6

SPLIT_MAP = {"train": "train2017", "val": "val2017"}


def resample_polygon(pts, n):
    """沿闭合轮廓等距重采样成 n 个点。"""
    pts = pts.reshape(-1, 2).astype(np.float64)
    if len(pts) < 3:
        return None
    p = np.vstack([pts, pts[:1]])
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    d = np.r_[0.0, np.cumsum(seg)]
    if d[-1] <= 1e-6:
        return None
    t = np.linspace(0.0, d[-1], n, endpoint=False)
    x = np.interp(t, d, p[:, 0])
    y = np.interp(t, d, p[:, 1])
    return np.stack([x, y], axis=1)


def mask_to_polygons(mask, cls_id, n_pts, min_area, max_count, W, H):
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return []
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)
    out = []
    for c in cnts:
        if cv2.contourArea(c) < min_area:
            continue
        # 直接从稠密轮廓重采样，比先 approxPolyDP 再重采样保真得多
        poly = resample_polygon(c, n_pts)
        if poly is None:
            continue
        poly[:, 0] = np.clip(poly[:, 0] / W, 0.0, 1.0)
        poly[:, 1] = np.clip(poly[:, 1] / H, 0.0, 1.0)
        out.append((cls_id, poly))
        if len(out) >= max_count:
            break
    return out


def poly_lines(cls_id, polys, n_digits=6):
    lines = []
    for poly in polys:
        flat = " ".join(f"{v:.{n_digits}f}" for v in poly.reshape(-1))
        lines.append(f"{cls_id} {flat}")
    return lines


def read_size(img_path, default=(1280, 720)):
    from PIL import Image
    try:
        with Image.open(img_path) as im:
            return im.size
    except Exception:
        return default


def _run_names(root, out, split, names, single_class=False):
    sub = SPLIT_MAP[split]
    img_dir = root / split / split / "images"
    det_json_dir = root / "det_annotations/data2/zwt/bdd/bdd100k/labels/100k" / split
    da_dir = root / "da_seg_annotations/bdd_seg_gt" / split
    ll_dir = root / "ll_seg_annotations/bdd_lane_gt" / split

    for d in (out / "detection-object/labels" / sub,
              out / "seg-drivable-10/labels" / sub,
              out / "seg-lane-11/labels" / sub):
        d.mkdir(parents=True, exist_ok=True)

    stats = dict(images=0, det=0, drivable=0, lane=0, miss_img=0, miss_mask=0, empty_det=0)
    t0 = time.time()
    for i, name in enumerate(names):
        img_path = img_dir / f"{name}.jpg"
        if not img_path.exists():
            stats["miss_img"] += 1
            continue
        stats["images"] += 1
        W, H = read_size(img_path)

        # ---- detection ----
        jf = det_json_dir / f"{name}.json"
        lines = []
        if jf.exists():
            try:
                d = json.loads(jf.read_text(encoding="utf-8"))
                objs = d.get("frames", [{}])[0].get("objects", []) if d.get("frames") else []
            except Exception:
                objs = []
            for o in objs:
                cat = o.get("category")
                box = o.get("box2d")
                if box is None:
                    continue
                # 与 YOLOPX 的 lib/dataset/bdd.py 一致：先按 4 类车过滤，
                # 单类模式下再把 cls_id 统一压成 0（不是把所有目标都留成 0）
                if cat not in VEHICLES:
                    continue
                cls = 0 if single_class else VEHICLES[cat]
                x1, y1, x2, y2 = box["x1"], box["y1"], box["x2"], box["y2"]
                cx, cy = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H
                bw, bh = (x2 - x1) / W, (y2 - y1) / H
                if bw <= 1e-6 or bh <= 1e-6:
                    continue
                cx, cy = min(max(cx, 0.0), 1.0), min(max(cy, 0.0), 1.0)
                bw, bh = min(bw, 1.0), min(bh, 1.0)
                lines.append(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        (out / "detection-object/labels" / sub / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        stats["det"] += len(lines)
        if not lines:
            stats["empty_det"] += 1

        # ---- drivable ----
        da = cv2.imread(str(da_dir / f"{name}.png"), cv2.IMREAD_GRAYSCALE)
        if da is None:
            stats["miss_mask"] += 1
            da_polys = []
        else:
            mask = (da > 0).astype(np.uint8)
            da_polys = mask_to_polygons(mask, CLASS_DRIVABLE, N_DRIVABLE, MIN_AREA_DRIVABLE,
                                        MAX_POLY_DRIVABLE, W, H)
        dl = poly_lines(CLASS_DRIVABLE, [p for _, p in da_polys])
        (out / "seg-drivable-10/labels" / sub / f"{name}.txt").write_text("\n".join(dl) + ("\n" if dl else ""))
        stats["drivable"] += len(dl)

        # ---- lane ----
        ll = cv2.imread(str(ll_dir / f"{name}.png"), cv2.IMREAD_GRAYSCALE)
        if ll is None:
            stats["miss_mask"] += 1
            ln_polys = []
        else:
            mask = (ll > 0).astype(np.uint8)
            ln_polys = mask_to_polygons(mask, CLASS_LANE, N_LANE, MIN_AREA_LANE,
                                        MAX_POLY_LANE, W, H)
        nl = poly_lines(CLASS_LANE, [p for _, p in ln_polys])
        (out / "seg-lane-11/labels" / sub / f"{name}.txt").write_text("\n".join(nl) + ("\n" if nl else ""))
        stats["lane"] += len(nl)

        if (i + 1) % 2000 == 0:
            el = time.time() - t0
            print(f"  [{split}] {i+1}/{len(names)}  {el:.0f}s  ({el/(i+1)*1000:.1f} ms/img)", flush=True)

    el = time.time() - t0
    print(f"[{split}] chunk done {len(names)} in {el:.0f}s  stats={stats}", flush=True)
    return stats


def convert_split(root, out, split, limit=None, single_class=False, workers=1):
    det_json_dir = root / "det_annotations/data2/zwt/bdd/bdd100k/labels/100k" / split
    names = sorted(p.name[:-5] for p in det_json_dir.glob("*.json"))
    if limit:
        names = names[:limit]
    print(f"[{split}] {len(names)} images, workers={workers}", flush=True)

    if workers <= 1:
        return _run_names(root, out, split, names, single_class)

    from concurrent.futures import ProcessPoolExecutor
    chunks = [names[i::workers] for i in range(workers)]
    total = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_names, root, out, split, c, single_class) for c in chunks if c]
        for f in futs:
            st = f.result()
            for k, v in st.items():
                total[k] = total.get(k, 0) + v
    print(f"[{split}] ALL done  stats={total}", flush=True)
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"D:\Program\CMFANet-main\data_root")
    ap.add_argument("--out", default=r"D:\Program\CMFANet-main\data_bdd")
    ap.add_argument("--splits", nargs="+", default=["val", "train"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--single-class", action="store_true",
                    help="所有目标合并为 1 类（与 best.pt 的 nc=1 一致）")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()

    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for s in args.splits:
        convert_split(root, out, s, args.limit, args.single_class, args.workers)


if __name__ == "__main__":
    main()
