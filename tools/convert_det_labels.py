# -*- coding: utf-8 -*-
"""只重新生成检测标签（不碰分割），规则与 YOLOPX 的 lib/dataset/bdd.py 一致：

    1. 只保留 car / bus / truck / train 四类车辆（其余 person/rider/bike/motor/
       traffic light/traffic sign 全部丢弃）
    2. 单类模式：把这些车辆的 cls_id 统一压成 0

用法：
    python tools/convert_det_labels.py            # 单类
    python tools/convert_det_labels.py --multi    # 保留 4 类 id
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# 与 convert_bdd.py 保持一致
VEHICLES = {"car": 0, "bus": 1, "truck": 2, "train": 3}
SPLIT_MAP = {"train": "train2017", "val": "val2017"}


def read_size(img_path, default=(1280, 720)):
    from PIL import Image
    try:
        with Image.open(img_path) as im:
            return im.size
    except Exception:
        return default


def run_chunk(root, out, split, names, single_class):
    sub = SPLIT_MAP[split]
    img_dir = root / split / split / "images"
    det_dir = root / "det_annotations/data2/zwt/bdd/bdd100k/labels/100k" / split
    dst = out / "detection-object" / "labels" / sub
    dst.mkdir(parents=True, exist_ok=True)

    n_img = n_box = n_skip = 0
    for name in names:
        img_path = img_dir / f"{name}.jpg"
        if not img_path.exists():
            continue
        W, H = read_size(img_path)
        jf = det_dir / f"{name}.json"
        lines = []
        try:
            d = json.loads(jf.read_text(encoding="utf-8"))
            objs = d.get("frames", [{}])[0].get("objects", []) if d.get("frames") else []
        except Exception:
            objs = []
        for o in objs:
            cat = o.get("category")
            box = o.get("box2d")
            if box is None or cat not in VEHICLES:
                n_skip += 1
                continue
            cls = 0 if single_class else VEHICLES[cat]
            x1, y1, x2, y2 = box["x1"], box["y1"], box["x2"], box["y2"]
            cx, cy = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H
            bw, bh = (x2 - x1) / W, (y2 - y1) / H
            if bw <= 1e-6 or bh <= 1e-6:
                continue
            cx = min(max(cx, 0.0), 1.0)
            cy = min(max(cy, 0.0), 1.0)
            lines.append(f"{cls} {cx:.6f} {cy:.6f} {min(bw,1.0):.6f} {min(bh,1.0):.6f}")
        (dst / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        n_img += 1
        n_box += len(lines)
    return n_img, n_box, n_skip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"D:\Program\CMFANet-main\data_root")
    ap.add_argument("--out", default=r"D:\Program\CMFANet-main\data_bdd")
    ap.add_argument("--splits", nargs="+", default=["val", "train"])
    ap.add_argument("--multi", action="store_true", help="保留 4 类 id（默认合并成单类 0）")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    root, out = Path(args.root), Path(args.out)
    single = not args.multi
    t0 = time.time()
    for split in args.splits:
        det_dir = root / "det_annotations/data2/zwt/bdd/bdd100k/labels/100k" / split
        names = sorted(p.name[:-5] for p in det_dir.glob("*.json"))
        chunks = [names[i::args.workers] for i in range(args.workers)]
        tot_img = tot_box = tot_skip = 0
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for (i, b, s) in ex.map(run_chunk, [root]*len(chunks), [out]*len(chunks),
                                    [split]*len(chunks), chunks, [single]*len(chunks)):
                tot_img += i; tot_box += b; tot_skip += s
        print(f"[{split}] 图片 {tot_img}, 保留框 {tot_box}, 丢弃目标 {tot_skip}, "
              f"用时 {time.time()-t0:.0f}s", flush=True)
    print(f"single_class={single}  完成")


if __name__ == "__main__":
    main()
