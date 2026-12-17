# -*- coding: utf-8 -*-
"""把检测标签的类别 id 全部归并为 0（单类：所有车辆都算 "vehicle"）。

等价于从头运行：python tools/convert_bdd.py --single-class
（这里只改已生成的 txt，省掉 14 万次 PNG 解码。）
"""
import sys
import time
from pathlib import Path

OUT = Path(r"D:\Program\CMFANet-main\data_bdd")

t0 = time.time()
total = changed = 0
for split in ("train2017", "val2017"):
    d = OUT / "detection-object" / "labels" / split
    files = sorted(d.glob("*.txt"))
    for f in files:
        txt = f.read_text(encoding="utf-8")
        if not txt.strip():
            total += 1
            continue
        # 快速跳过已经是单类的文件
        if not any(txt.startswith(p) for p in ("1 ", "2 ", "3 ")) and "\n1 " not in txt \
                and "\n2 " not in txt and "\n3 " not in txt:
            total += 1
            continue
        rows = []
        for ln in txt.splitlines():
            parts = ln.split()
            if parts:
                parts[0] = "0"
                rows.append(" ".join(parts))
        f.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
        changed += 1
        total += 1
    print(f"[{split}] {len(files)} files, 累计改写 {changed}", flush=True)

print(f"完成：{total} 个文件，改写 {changed} 个，用时 {time.time()-t0:.0f}s")
