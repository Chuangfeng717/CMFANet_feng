# -*- coding: utf-8 -*-
"""不依赖 torch 的数据集结构自检：复刻 verify_image_label 的全部断言。

用法：
    python tools/check_dataset.py data_bdd/bdd-multi.yaml [--samples 2000]

检查项（与 ultralytics/yolo/data/utils.py:verify_image_label 一致）：
  1. 每张图在三个任务下都能找到 .txt
  2. 检测：每行 5 列、坐标 ∈[0,1]
  3. 分割：每行 >6 列（多边形）、坐标 ∈[0,1]、点数为偶数；
     同一文件内不同行允许点数不同（loader 走 segment 分支后用 reshape(-1,2)
     逐行处理，已用 verify_image_label 实测通过）
  4. max(cls) <= len(names)
"""
import argparse
import random
import sys
from pathlib import Path

import yaml


def load_yaml(p):
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f)


def check_file(txt: Path, is_seg: bool, num_cls: int, problems: list, tag: str):
    if not txt.exists():
        problems.append(f"[{tag}] 缺标签: {txt.name}")
        return 0
    raw = txt.read_text(encoding="utf-8").strip()
    rows = [ln.split() for ln in raw.splitlines() if ln.strip()]
    if not rows:
        return 0
    lens = {len(r) for r in rows}
    if is_seg:
        # 多边形标签允许同一文件内各行点数不同：
        # loader 在 any(len(row)>6) 成立后走 segment 分支，用 reshape(-1,2) 逐行解析，
        # np.array 作用于重建后的 (N,5) 数组，因此变长不会退化成 object 数组
        for r in rows:
            if len(r) <= 6:
                problems.append(f"[{tag}] {txt.name} 存在列数 {len(r)} 不构成多边形(需>6)")
            elif (len(r) - 1) % 2:
                problems.append(f"[{tag}] {txt.name} 坐标个数 {len(r)-1} 不是偶数")
    else:
        if lens != {5}:
            problems.append(f"[{tag}] {txt.name} 检测标签应每行 5 列，实为 {sorted(lens)}")
    cls = []
    for r in rows:
        try:
            v = [float(x) for x in r]
        except ValueError:
            problems.append(f"[{tag}] {txt.name} 存在非数字")
            return 0
        if any(x < 0 or x > 1 for x in v[1:]):
            problems.append(f"[{tag}] {txt.name} 坐标越界")
        cls.append(int(v[0]))
    m = max(cls)
    if m > num_cls:
        problems.append(f"[{tag}] {txt.name} 类 id {m} 超过 names 长度 {num_cls}")
    return len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--samples", type=int, default=2000, help="每个 split 抽查多少张（0=全部）")
    args = ap.parse_args()

    data = load_yaml(args.data)
    root = Path(data["path"])
    names = data["names"]
    num_cls = len(names) if not isinstance(names, int) else names
    print(f"path={root}")
    print(f"labels_list={data['labels_list']}  nc_list={data.get('nc_list')}  len(names)={num_cls}")
    if data.get("nc_list") and data["nc_list"][0] != num_cls:
        print(f"  !! nc_list[0]={data['nc_list'][0]} 与 len(names)={num_cls} 不一致")

    problems = []
    for split_key in ("train", "val"):
        img_dir = Path(data[split_key])
        if not img_dir.is_absolute():
            img_dir = (root / data[split_key]).resolve()
        imgs = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))
        if not imgs:
            print(f"[{split_key}] 没有图片: {img_dir}")
            continue
        sample = imgs if not args.samples else random.Random(0).sample(imgs, min(args.samples, len(imgs)))
        print(f"\n[{split_key}] {len(imgs)} 张图，抽查 {len(sample)}")

        for task in data["labels_list"]:
            is_seg = "seg" in task
            total = 0
            miss = 0
            n0 = len(problems)
            for im in sample:
                txt = (root / task / "labels" / im.parent.name / (im.stem + ".txt"))
                if not txt.exists():
                    miss += 1
                    problems.append(f"[{task}] 缺 {im.stem}.txt")
                    continue
                total += check_file(txt, is_seg, num_cls, problems, task)
            print(f"  {task:20s} 行数={total:7d} 缺文件={miss:5d} 问题={len(problems)-n0}")

    print("\n" + "=" * 60)
    if problems:
        print(f"发现 {len(problems)} 个问题，前 15 条：")
        for p in problems[:15]:
            print("  -", p)
        sys.exit(1)
    print("全部通过 (OK)")


if __name__ == "__main__":
    main()
