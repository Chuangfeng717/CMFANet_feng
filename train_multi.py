# -*- coding: utf-8 -*-
"""CMFANet 多任务训练入口（task='multi'）。

用法：
    python train_multi.py                                  # 默认 CMFANet.yaml + data_bdd
    python train_multi.py --epochs 50 --batch 8 --device 0
    python train_multi.py --data data_smoke/bdd-smoke.yaml --epochs 2   # 先跑小数据验链路

注意：
    * 模型 yaml 的 tnc / Detect nc 必须与数据 yaml 的 names 长度一致（当前都是 1 类）
    * 训练前建议先跑：python tools/check_dataset.py data_bdd/bdd-multi.yaml --samples 500
"""
import argparse

from ultralytics.yolo.v8.DecSeg.train import DetectionSegmentationTrainer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ultralytics/models/CMFANet.yaml")
    ap.add_argument("--data", default="data_bdd/bdd-multi.yaml")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--project", default="runs/multi")
    ap.add_argument("--name", default="cmfanet_n")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--deterministic", action="store_true",
                    help="开启确定性训练。默认关闭：DySample 的 grid_sample 在 CUDA 上"
                         "没有确定性反向实现，开启会直接报 RuntimeError")
    args = ap.parse_args()

    trainer = DetectionSegmentationTrainer(overrides=dict(
        model=args.model,
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=args.project,
        name=args.name,
        resume=args.resume,
        deterministic=args.deterministic,
        task="multi",
    ))
    trainer.train()


if __name__ == "__main__":
    main()
