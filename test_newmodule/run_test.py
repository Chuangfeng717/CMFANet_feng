# -*- coding: utf-8 -*-
"""test_newmodule 冒烟测试：128 张训练图 / batch 4 / 2 epoch，跑完打印指标。

用途
----
验证「重做后的分割标签 + CMFANet 多任务模型」整条链路能否跑通：
数据加载 -> 三任务前向 -> 检测/可行驶区域/车道线 三个损失 -> 验证 -> 出指标。

用法（在仓库根目录或任意目录都可以，脚本自己处理 sys.path）
    conda activate cmfanet
    python test_newmodule/run_test.py                 # 默认 2 epoch, batch 4, imgsz 640, 自动选 GPU/CPU
    python test_newmodule/run_test.py --device cpu     # 强制 CPU
    python test_newmodule/run_test.py --epochs 2 --batch 4 --imgsz 320   # 显存小就把 imgsz 调小
    python test_newmodule/run_test.py --plots          # 额外存训练样本可视化图

输出
----
    test_newmodule/runs/<name>/          weights/best.pt, results.csv, 训练日志
"""
import argparse
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent      # test_newmodule/
REPO = HERE.parent                          # 仓库根目录
sys.path.insert(0, str(REPO))                # 让 import ultralytics 命中仓库内的 fork

DATA = HERE / "data_testnew" / "testnew.yaml"
MODEL = REPO / "ultralytics" / "models" / "CMFANet.yaml"
RUNS = HERE / "runs"


def parse_args():
    ap = argparse.ArgumentParser(description="test_newmodule 冒烟训练")
    ap.add_argument("--data", default=str(DATA), help="数据集 yaml")
    ap.add_argument("--model", default=str(MODEL), help="模型 yaml")
    ap.add_argument("--epochs", type=int, default=2, help="epoch 数（默认 2）")
    ap.add_argument("--batch", type=int, default=4, help="batch size（默认 4，128 张图 = 32 个 iter/epoch）")
    ap.add_argument("--imgsz", type=int, default=640, help="输入尺寸（默认 640；显存小用 320）")
    ap.add_argument("--device", default="", help="'' = 自动；也可写 0 / cpu")
    ap.add_argument("--workers", type=int, default=4, help="dataloader 进程数（Windows 建议 <=4）")
    ap.add_argument("--name", default="train_128", help="本次运行的子目录名")
    ap.add_argument("--plots", action="store_true", help="额外保存训练样本可视化（默认关，避免无关报错）")
    return ap.parse_args()


def pick_device(device):
    """空串自动选：有 CUDA 用 0，否则 cpu。"""
    if device:
        return device
    try:
        import torch
        return "0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def check_data(yaml_path: Path):
    """开跑前先确认数据齐全，避免训练到一半才报错。"""
    import yaml
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    root = Path(cfg["path"])
    ok = True
    for split in ("train", "val"):
        imgs = sorted((root / cfg[split]).glob("*.jpg"))
        line = f"  {split:5s}: {len(imgs):4d} 张图"
        for task in cfg["labels_list"]:
            n = len(list((root / task / "labels" / Path(cfg[split]).name).glob("*.txt")))
            line += f" | {task} {n:4d} txt"
            ok &= (n == len(imgs))
        print(line)
    if not ok:
        sys.exit("[FAIL] 图文数量对不上，先跑生成子集的脚本")
    print(f"  labels_list={cfg['labels_list']}  nc_list={cfg.get('nc_list')}  names={cfg.get('names')}")


def print_metrics(trainer, save_dir: Path):
    """打印三个任务各自的指标 + results.csv。"""
    data = trainer.data
    v = getattr(trainer, "validator", None)
    print("\n" + "=" * 78)
    print("最终指标（val 集，best.pt）")
    print("=" * 78)

    for i, name in enumerate(data["labels_list"]):
        print(f"\n[{name}]")
        if "seg" in name:
            res = getattr(v, "seg_result", {}).get(name) if v is not None else None
            if res:
                vals = {k: float(m.avg) for k, m in res.items()}
                print("  分割像素指标: " + "  ".join(f"{k}={val:.4f}" for k, val in vals.items()))
            else:
                print("  (validator 未提供 seg_result)")
        else:
            m = None
            try:
                m = trainer.metrics[i]
            except Exception:
                pass
            if isinstance(m, dict) and m:
                keys = [k for k in m if isinstance(m[k], (int, float))]
                if keys:
                    print("  检测指标: " + "  ".join(f"{k}={m[k]:.4f}" for k in keys))
        # 通用回退：validator.metrics[i].results_dict
        try:
            rd = v.metrics[i].results_dict
            nums = {k: float(x) for k, x in rd.items() if isinstance(x, (int, float,)) and x}
            if nums:
                print("  results_dict: " + "  ".join(f"{k}={x:.4f}" for k, x in nums.items()))
        except Exception:
            pass

    csv_path = save_dir / "results.csv"
    if csv_path.exists():
        print("\n" + "=" * 78)
        print(f"results.csv -> {csv_path}")
        print("=" * 78)
        with open(csv_path, encoding="utf-8") as f:
            rows = list(csv.reader(f))
        if rows:
            head = [h.strip() for h in rows[0]]
            # 只挑关键列，避免一行太长
            keep = [j for j, h in enumerate(head)
                    if any(s in h for s in ("epoch", "loss", "IoU", "pixacc", "mAP50", "precision"))]
            for r in rows[1:]:
                cells = " | ".join(f"{head[j]}={r[j].strip()}" for j in keep if j < len(r))
                print(f"  {cells}")

    best = save_dir / "weights" / "best.pt"
    print(f"\n权重: {best if best.exists() else '(未生成)'}")


def main():
    args = parse_args()
    data, model = Path(args.data), Path(args.model)
    for p, what in ((data, "数据集 yaml"), (model, "模型 yaml")):
        if not p.exists():
            sys.exit(f"[FAIL] 找不到{what}: {p}")

    RUNS.mkdir(parents=True, exist_ok=True)
    device = pick_device(args.device)
    use_amp = device != "cpu"

    print("=" * 78)
    print("test_newmodule 冒烟训练")
    print("=" * 78)
    print(f"  模型  : {model}")
    print(f"  数据  : {data}")
    print(f"  配置  : epochs={args.epochs} batch={args.batch} imgsz={args.imgsz} "
          f"device={device} amp={use_amp} workers={args.workers}")
    print(f"  结果  : {RUNS / args.name}")
    print("  数据检查:")
    check_data(data)

    from ultralytics.yolo.v8.DecSeg.train import DetectionSegmentationTrainer

    trainer = DetectionSegmentationTrainer(overrides=dict(
        model=str(model),
        data=str(data),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=device,
        workers=args.workers,
        project=str(RUNS),
        name=args.name,
        task="multi",
        amp=use_amp,
        plots=args.plots,
        deterministic=False,   # DySample 的 grid_sample 在 CUDA 上没有确定性反向
        pretrained=False,
        exist_ok=True,
        seed=0,
    ))

    print("\n开始训练 ...\n")
    trainer.train()

    print_metrics(trainer, Path(trainer.save_dir))
    print("\n[OK] 链路跑通")


if __name__ == "__main__":
    main()
