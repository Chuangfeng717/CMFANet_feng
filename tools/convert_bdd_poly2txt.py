# -*- coding: utf-8 -*-
"""从 BDD100K 官方标注生成 CMFANet (task='multi') 的两个分割标签（可直接替换旧标签）。

与旧脚本 tools/convert_bdd.py 的区别
------------------------------------
旧脚本:  JSON --栅格化--> PNG --重采样(48/32点)+面积过滤--> txt
         两次有损：可行驶区域 IoU≈0.948、车道线 IoU≈0.818（对 GT 掩膜实测）

本脚本:  可行驶区域  JSON 多边形（含三次贝塞尔解码）--直接--> txt   IoU≈0.986
         车道线      GT 掩膜多边形化（无重采样、保留全部轮廓、eps=0.5 简化） IoU≈0.979

为什么车道线不能直接从 JSON 来
------------------------------
官方 `bdd100k_labels_images_*.json` 里的 lane/* 是「2 点折线（零宽度）」，
且与 GT 掩膜不是同一套标注（实测折线到 GT 线的平均距离 0~17 px，IoU 仅≈0.39）。
带宽度的那套标注只以 PNG 掩膜形式存在，所以车道线只能从 GT 掩膜多边形化，
但可以做到几乎无损（对比旧脚本的 0.818）。

输出格式
--------
<out>/seg-drivable-10/labels/<split>/<image_id>.txt
<out>/seg-lane-11/labels/<split>/<image_id>.txt
每行: `0 x1 y1 x2 y2 ... xn yn`（归一化 0~1，类别恒为 0，点数可变，每行≥3 点）

用法
----
    python tools/convert_bdd_poly2txt.py --splits val --limit 200   # 冒烟
    python tools/convert_bdd_poly2txt.py --splits val train --workers 8
"""
import argparse
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT_DEFAULT = r"D:\Program\CMFANet-main\data_root"
OUT_DEFAULT = r"D:\Program\CMFANet-main\data_bdd"
SPLIT_MAP = {"train": "train2017", "val": "val2017"}

BEZIER_STEP = 4.0    # 贝塞尔曲线展平步长(px)；填色面积对步长不敏感，4px 已与 1px 等价
LANE_EPS = 0.5       # 车道线轮廓简化容差(px)：IoU 0.979，点数约为无简化的 1/5
MIN_AREA = 4.0       # 丢弃面积小于该值(px²)的碎片


# ---------------- 多边形工具 ----------------
def decode_poly2d(p2, step=BEZIER_STEP):
    """旧格式 poly2d: [[x, y, 'L'|'C'], ...]。'C' 三连 = 三次贝塞尔的 控制点1/控制点2/终点。"""
    pts = [[float(v[0]), float(v[1])] for v in p2]
    types = [v[2] if len(v) > 2 else "L" for v in p2]
    if len(pts) < 2:
        return np.empty((0, 2))
    out = [pts[0]]
    i, n = 1, len(pts)
    while i < n:
        if types[i] == "C" and i + 2 < n:
            p0 = np.asarray(out[-1])
            c1, c2, p3 = np.asarray(pts[i]), np.asarray(pts[i + 1]), np.asarray(pts[i + 2])
            seg = np.linalg.norm(c1 - p0) + np.linalg.norm(c2 - c1) + np.linalg.norm(p3 - c2)
            for t in np.linspace(0.0, 1.0, max(4, int(seg / step)) + 1)[1:]:
                mt = 1.0 - t
                out.append((mt**3 * p0 + 3 * mt**2 * t * c1 + 3 * mt * t**2 * c2 + t**3 * p3).tolist())
            i += 3
        else:
            out.append(pts[i])
            i += 1
    return np.asarray(out, dtype=np.float64)


def area_of(poly):
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))


def to_line(poly, w, h, nd=6):
    """归一化 + 裁剪到 [0,1] + 去掉重复点，返回 '0 x1 y1 ...'；不足 3 点返回 None。"""
    p = poly.copy()
    p[:, 0] = np.clip(p[:, 0] / w, 0.0, 1.0)
    p[:, 1] = np.clip(p[:, 1] / h, 0.0, 1.0)
    keep = [p[0]]
    for q in p[1:]:
        if np.abs(q - keep[-1]).max() > 1e-6:
            keep.append(q)
    if len(keep) > 2 and np.abs(keep[0] - keep[-1]).max() <= 1e-6:
        keep.pop()
    if len(keep) < 3:
        return None
    return "0 " + " ".join(f"{v:.{nd}f}" for v in np.asarray(keep).reshape(-1))


# ---------------- 两个任务 ----------------
def drivable_lines(obj_json_path, w, h):
    """可行驶区域：area/drivable + area/alternative 合并为 1 类，直接取 JSON 矢量。"""
    lines = []
    if not obj_json_path.exists():
        return lines
    try:
        d = json.loads(obj_json_path.read_text(encoding="utf-8"))
    except Exception:
        return lines
    for o in (d.get("frames") or [{}])[0].get("objects", []):
        cat, p2 = o.get("category", ""), o.get("poly2d")
        if not cat.startswith("area/") or not p2:
            continue
        poly = decode_poly2d(p2)
        if len(poly) < 3 or area_of(poly) < MIN_AREA:
            continue
        ln = to_line(poly, w, h)
        if ln:
            lines.append(ln)
    return lines


def lane_lines(mask_path, w, h):
    """车道线：GT 掩膜多边形化（该任务 GT 只以掩膜形式存在）。"""
    lines = []
    m = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return lines
    binary = (m > 0).astype(np.uint8)
    if not binary.any():
        return lines
    # 只用外轮廓：YOLO 的多边形标签无法表达“洞”（loader 会把每个多边形都填成 1），
    # 因此洞必须靠外轮廓本身不包含来回避。GT 里洞面积平均只占前景 2.2%，可忽略。
    cnts, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for c in cnts:
        if len(c) < 3:
            continue
        ap = cv2.approxPolyDP(c, LANE_EPS, True).reshape(-1, 2)
        if len(ap) < 3 or area_of(ap) < MIN_AREA:
            continue
        ln = to_line(ap.astype(np.float64), w, h)
        if ln:
            lines.append(ln)
    return lines


# ---------------- worker ----------------
def _read_size(img_path):
    from PIL import Image
    try:
        with Image.open(img_path) as im:
            return im.size
    except Exception:
        return 1280, 720


def process_chunk(names, ctx):
    """处理一批 image_id，返回统计。"""
    root, out, split = Path(ctx["root"]), Path(ctx["out"]), ctx["split"]
    sub = SPLIT_MAP[split]
    json_dir = root / "det_annotations/data2/zwt/bdd/bdd100k/labels/100k" / split
    img_dir = root / split / split / "images"
    da_dir = root / "da_seg_annotations/bdd_seg_gt" / split
    ll_dir = root / "ll_seg_annotations/bdd_lane_gt" / split
    out_da = out / "seg-drivable-10/labels" / sub
    out_ll = out / "seg-lane-11/labels" / sub
    st = dict(img=0, miss_img=0, da_files=0, da_empty=0, da_poly=0,
              ll_files=0, ll_empty=0, ll_poly=0)
    for nm in names:
        img = img_dir / f"{nm}.jpg"
        if not img.exists():
            st["miss_img"] += 1
            continue
        st["img"] += 1
        w, h = _read_size(img)

        da = drivable_lines(json_dir / f"{nm}.json", w, h)
        (out_da / f"{nm}.txt").write_text("\n".join(da) + ("\n" if da else ""), encoding="utf-8")
        st["da_files"] += 1
        st["da_poly"] += len(da)
        st["da_empty"] += int(not da)

        ll = lane_lines(ll_dir / f"{nm}.png", w, h)
        (out_ll / f"{nm}.txt").write_text("\n".join(ll) + ("\n" if ll else ""), encoding="utf-8")
        st["ll_files"] += 1
        st["ll_poly"] += len(ll)
        st["ll_empty"] += int(not ll)
    return st


def convert_split(root, out, split, limit, workers):
    sub = SPLIT_MAP[split]
    json_dir = root / "det_annotations/data2/zwt/bdd/bdd100k/labels/100k" / split
    names = sorted(p.stem for p in json_dir.glob("*.json"))
    if limit:
        names = names[:limit]
    for d in (out / "seg-drivable-10/labels" / sub, out / "seg-lane-11/labels" / sub):
        d.mkdir(parents=True, exist_ok=True)

    ctx = dict(root=str(root), out=str(out), split=split)
    total = dict(img=0, miss_img=0, da_files=0, da_empty=0, da_poly=0,
                 ll_files=0, ll_empty=0, ll_poly=0)

    def merge(st):
        for k, v in st.items():
            total[k] = total.get(k, 0) + v

    if workers <= 1:
        for i in range(0, len(names), 2000):
            merge(process_chunk(names[i:i + 2000], ctx))
            print(f"  [{split}] {min(i + 2000, len(names))}/{len(names)}", flush=True)
    else:
        chunks = [names[i::workers] for i in range(workers)]
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(process_chunk, c, ctx) for c in chunks if c]
            for f in futs:
                merge(f.result())
                print(f"  [{split}] chunk done ({total['da_files']} 张)", flush=True)

    print(f"[{split}] 图像 {total['img']}（缺图 {total['miss_img']}）", flush=True)
    print(f"[{split}] drivable: 文件 {total['da_files']}  多边形 {total['da_poly']}  空 {total['da_empty']}", flush=True)
    print(f"[{split}] lane    : 文件 {total['ll_files']}  多边形 {total['ll_poly']}  空 {total['ll_empty']}", flush=True)
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT_DEFAULT)
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--splits", nargs="+", default=["val", "train"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--backup", action="store_true", help="先把旧标签目录改名备份，之后再手动删除")
    ap.add_argument("--backup-dir", default=r"D:\Program\CMFANet-main\.tmp_conv\old_labels")
    args = ap.parse_args()

    root, out = Path(args.root), Path(args.out)
    if args.backup:
        bdir = Path(args.backup_dir)
        for task in ("seg-drivable-10", "seg-lane-11"):
            src = out / task
            if src.exists():
                dst = bdir / task
                dst.parent.mkdir(parents=True, exist_ok=True)
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.move(str(src), str(dst))
                print(f"[backup] {src} -> {dst}")

    for s in args.splits:
        convert_split(root, out, s, args.limit, args.workers)


if __name__ == "__main__":
    main()
