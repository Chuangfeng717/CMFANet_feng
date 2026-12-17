# -*- coding: utf-8 -*-
"""定位训练瓶颈：区分【GPU 算力】/【数据加载】/【显存换页】。

用法：
    python tools/bench.py                       # 默认 batch=32 imgsz=640
    python tools/bench.py --batch 16 --imgsz 640

输出三段：
  1. 纯 GPU 计算（随机张量，不读数据）→ 这是模型的理论上限
  2. 图片解码吞吐（JPEG decode）    → 数据侧的开销
  3. 结论：瓶颈在哪
"""
import argparse
import glob
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))


def flat_sum(y):
    if torch.is_tensor(y):
        return y.float().mean()
    return sum(flat_sum(t) for t in y)


def bench_gpu(batch, imgsz, iters=8):
    from ultralytics.nn.tasks import MultiModel

    dev = "cuda"
    torch.backends.cudnn.benchmark = True
    model = MultiModel("ultralytics/models/CMFANet.yaml", verbose=False).to(dev).train()
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    scaler = torch.cuda.amp.GradScaler(enabled=True)
    x = torch.randn(batch, 3, imgsz, imgsz, device=dev)

    # 预热（含 cudnn 算法选择）
    for _ in range(3):
        with torch.cuda.amp.autocast(enabled=True):
            loss = flat_sum(model(x))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for _ in range(iters):
        with torch.cuda.amp.autocast(enabled=True):
            loss = flat_sum(model(x))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    torch.cuda.synchronize()
    dt = (time.time() - t0) / iters
    peak = torch.cuda.max_memory_allocated() / 1e9
    return dt, peak


def bench_decode(n=400):
    import cv2
    files = sorted(glob.glob(str(ROOT / "data_bdd/images/train2017/*.jpg")))[:n]
    if not files:
        return None
    # 先读一遍预热磁盘缓存
    for f in files[:50]:
        cv2.imread(f)
    t0 = time.time()
    for f in files:
        cv2.imread(f, cv2.IMREAD_COLOR)
    return (time.time() - t0) / len(files)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--iters", type=int, default=8)
    args = ap.parse_args()

    print("=" * 66)
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"batch={args.batch}  imgsz={args.imgsz}  workers={args.workers}")
    print("=" * 66)

    print("\n[1] 纯 GPU 计算（随机张量，不读数据）")
    dt, peak = bench_gpu(args.batch, args.imgsz, args.iters)
    ips = args.batch / dt
    print(f"    每次迭代   : {dt*1000:.0f} ms")
    print(f"    吞吐       : {ips:.1f} img/s")
    print(f"    峰值显存   : {peak:.1f} GB")
    per_epoch = 70000 / ips / 60
    print(f"    由此推算每 epoch: {per_epoch:.1f} 分钟（纯计算，不含数据等待）")

    print("\n[2] 图片解码（数据侧）")
    d = bench_decode()
    if d:
        per_worker = d / max(1, args.workers)
        eff = args.batch * per_worker
        print(f"    单张解码   : {d*1000:.2f} ms")
        print(f"    {args.workers} 个 worker 并行 → 每 batch 约 {eff*1000:.0f} ms 的取数开销")
        print(f"    理论上限   : {args.workers/d:.0f} img/s")

    print("\n[3] 结论")
    if d:
        if eff > dt * 0.8:
            print("    ⚠️ 数据加载和 GPU 计算相当 → 加 --workers 或 --cache ram 能提速")
        elif eff > dt * 0.3:
            print("    数据加载占 30%~80% → 适当加 workers 会有一些收益")
        else:
            print("    ✅ 数据加载远快于计算 → 瓶颈在 GPU 算力，调 batch/workers 没用")
    print("=" * 66)


if __name__ == "__main__":
    main()
