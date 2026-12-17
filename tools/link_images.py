# -*- coding: utf-8 -*-
"""把图片以硬链接方式放进 data_bdd/images/<split>，使数据集目录自包含。

不能用 junction：ultralytics 的 check_det_dataset 会 .resolve()，junction 会被解析成
真实目标路径，导致 multi_img2label_paths 推导出来的标签目录错位。
硬链接不是“链接”，resolve() 不会改变路径，且同盘不占额外空间。
"""
import os
import sys
import time
from pathlib import Path

OUT = Path(r"D:\Program\CMFANet-main\data_bdd")
SRC = {
    "train2017": Path(r"D:\Program\CMFANet-main\data_root\train\train\images"),
    "val2017": Path(r"D:\Program\CMFANet-main\data_root\val\val\images"),
}

for split, src in SRC.items():
    dst = OUT / "images" / split
    if dst.exists() and not dst.is_symlink() and any(dst.iterdir()):
        # 已是真实目录（可能已链接过）
        n = len(list(dst.iterdir()))
        print(f"[{split}] 已存在 {n} 个文件，跳过")
        continue
    dst.mkdir(parents=True, exist_ok=True)
    files = sorted(src.glob("*.jpg"))
    t0 = time.time()
    done = failed = 0
    for i, f in enumerate(files):
        t = dst / f.name
        try:
            if t.exists():
                done += 1
                continue
            os.link(f, t)
            done += 1
        except OSError:
            failed += 1
        if (i + 1) % 10000 == 0:
            print(f"  [{split}] {i+1}/{len(files)}  {time.time()-t0:.0f}s", flush=True)
    print(f"[{split}] done {done} linked, {failed} failed, {time.time()-t0:.0f}s", flush=True)

# 验证 resolve 后路径仍指向 data_bdd
from pathlib import Path as P
sample = next((OUT / "images" / "val2017").glob("*.jpg"))
print("sample      :", sample)
print("resolved    :", P(sample).resolve())
print("仍在 data_bdd:", str(P(sample).resolve()).startswith(str(OUT)))
