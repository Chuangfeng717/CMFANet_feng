# -*- coding: utf-8 -*-
"""从 data_bdd 里抽 20 train / 10 val 造一个 micro 数据集，用于端到端冒烟测试。
图片和标签都用硬链接，不占额外空间。"""
import os
import shutil
from pathlib import Path

SRC = Path(r"D:\Program\CMFANet-main\data_bdd")
DST = Path(r"D:\Program\CMFANet-main\data_micro")
TASKS = ["detection-object", "seg-drivable-10", "seg-lane-11"]
N_TRAIN, N_VAL = 20, 10

if DST.exists():
    shutil.rmtree(DST)

def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        os.link(src, dst)

for split, n in (("train2017", N_TRAIN), ("val2017", N_VAL)):
    imgs = sorted((SRC / "images" / split).glob("*.jpg"))[:n]
    for im in imgs:
        link(im, DST / "images" / split / im.name)
        for t in TASKS:
            lb = SRC / t / "labels" / split / (im.stem + ".txt")
            if lb.exists():
                link(lb, DST / t / "labels" / split / lb.name)
    print(f"{split}: {len(imgs)} images")

# yaml
src_yaml = (SRC / "bdd-multi.yaml").read_text(encoding="utf-8")
src_yaml = src_yaml.replace("path: D:/Program/CMFANet-main/data_bdd",
                            "path: D:/Program/CMFANet-main/data_micro")
(DST / "bdd-micro.yaml").write_text(src_yaml, encoding="utf-8")

for t in TASKS:
    for split in ("train2017", "val2017"):
        d = DST / t / "labels" / split
        print(f"  {t}/{split}: {len(list(d.glob('*.txt'))) if d.exists() else 0} txt")
print("done")
