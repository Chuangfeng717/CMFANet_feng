# -*- coding: utf-8 -*-
"""用真实的 torch 验证：模型结构与 best.pt 是否一致。"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent   # 仓库根目录（跨平台）
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import torch
from ultralytics.nn.tasks import MultiModel

print("torch", torch.__version__)

m = MultiModel(str(ROOT / "ultralytics/models/CMFANet.yaml"), verbose=False)
n_param = sum(p.numel() for p in m.parameters())
n_buf = sum(b.numel() for b in m.buffers())
print(f"params  = {n_param/1e6:.3f} M")
print(f"buffers = {n_buf/1e6:.3f} M")
print(f"tensors = {(n_param+n_buf)/1e6:.3f} M   (checkpoint 实测 3.923 M)")

for mod in m.model:
    if type(mod).__name__ == "Detect":
        print(f"Detect: nc={mod.nc}, nl={mod.nl}, reg_max={mod.reg_max}")
    if type(mod).__name__ == "Segment":
        print(f"Segment: nc={mod.nc}, npr={mod.npr}")

print("\n--- 逐层 MANet 形状 ---")
for i, mod in enumerate(m.model):
    if type(mod).__name__ == "MANet":
        k = [x for x in mod.cv_final.conv.weight.shape]
        gk = None
        for name, sub in mod.cv_block_2.named_children():
            pass
        print(f"  layer {i:2d}: c={mod.c}, n={len(mod.m)}, cv_final_in={k}, "
              f"dim_hid(cv_block_2[0].out)={mod.cv_block_2[0].conv.out_channels}")

print("\n--- 加载 best.pt ---")
_ckpt_path = str(ROOT / "weights/best.pt")
try:
    # torch >= 2.6 默认 weights_only=True，会拒绝加载含自定义类的 checkpoint
    ckpt = torch.load(_ckpt_path, map_location="cpu", weights_only=False)
except TypeError:
    ckpt = torch.load(_ckpt_path, map_location="cpu")   # torch < 1.13 没有该参数
sd = ckpt["model"].float().state_dict()
missing, unexpected = m.load_state_dict(sd, strict=False)
print(f"missing keys   : {len(missing)}")
print(f"unexpected keys: {len(unexpected)}")
if missing:
    print("  e.g.", missing[:5])
if unexpected:
    print("  e.g.", unexpected[:5])
print("\n结论:", "结构与 best.pt 完全一致 ✅" if not missing and not unexpected else "仍有不一致 ❌")
