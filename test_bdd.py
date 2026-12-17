"""BDD100K 测试集推理脚本（CMFANet，多任务：检测 + 可行驶区域 + 车道线）

用法（在仓库根目录下执行）：
    conda activate cmfanet
    python test_bdd.py                          # 跑全量 20k（约 20-40 分钟）
    python test_bdd.py --max-images 100         # 先跑 100 张看看效果
    python test_bdd.py --source 你自己的图片文件夹 --batch 8

结果默认保存到：runs/test_results/  （每张输入图对应一张可视化图，三任务叠加）

注意事项（都是这个 fork 的实测坑）：
  1. source 必须是「文件夹」或「单张图片」，不要传 Python 路径列表 ——
     多任务预测器对 list 只处理第一张图。
  2. 测试集没有标注，所以本脚本只能出可视化结果，算不出 mAP / IoU。
     要指标请用 val 集（有标注），走 model.val(data=...) 那条路。
  3. save_txt 在多任务预测器里是注释掉的（无效），不要指望它出 txt。
  4. 默认 stream=True 逐张处理，避免把 6 万个 Results 全堆在内存里。
"""

import argparse
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description='CMFANet BDD100K 测试集推理')
    p.add_argument('--weights', default=str(ROOT / 'weights' / 'best.pt'), help='权重路径')
    p.add_argument('--source', default=str(ROOT / 'data_root' / 'test' / 'test'),
                   help='测试图片文件夹（或单张图片）')
    p.add_argument('--imgsz', type=int, default=640, help='推理尺寸')
    p.add_argument('--conf', type=float, default=0.25, help='检测置信度阈值')
    p.add_argument('--iou', type=float, default=0.45, help='NMS IoU 阈值')
    p.add_argument('--batch', type=int, default=16, help='batch 大小（显存不够就调小）')
    p.add_argument('--device', default='0', help='留空自动选择；写 0 用第一块 GPU，cpu 用 CPU')
    p.add_argument('--max-images', type=int, default=0,
                   help='只跑前 N 张（0 = 全量），用于先验证流程')
    p.add_argument('--project', default=str(ROOT / 'runs'), help='输出根目录')
    p.add_argument('--name', default='test_results', help='输出子目录名')
    p.add_argument('--no-save', action='store_true', help='只推理不保存图片')
    p.add_argument('--class-name', default='vehicle',
                   help='单类模型的类别名：best.pt 检测头只有 1 类，但权重里存的是 12 类 BDD 名字'
                        '（0=person），不改的话所有框都会显示成 person')
    return p.parse_args()


def fix_single_class_names(model, class_name: str) -> None:
    """修正单类检测头的显示名称。

    best.pt 的 Detect 头 nc=1（单类 vehicle），但权重里的 names 是完整 12 类 BDD 表，
    索引 0 恰好是 person，所以每辆车都会被画成 "person"。这里只改显示用的 names，
    不影响任何预测数值。
    """
    from ultralytics.nn.modules.head import Detect

    det = next((m for m in model.model.model if isinstance(m, Detect)), None)
    if det is None:
        return
    if det.nc == 1:
        model.model.names = {0: class_name}
        print(f'[信息] 检测头 nc=1，类别名已设为 "{class_name}"（否则会显示成 person）')
    else:
        print(f'[信息] 检测头 nc={det.nc}，沿用权重自带类别名，不做覆盖')


def collect_subset(source: Path, n: int, workdir: Path) -> Path:
    """把前 n 张图挑到一个临时目录里（绕开 list source 的 bug）。"""
    files = sorted([f for f in source.iterdir() if f.is_file() and f.suffix.lower() in
                    {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}])[:n]
    if not files:
        sys.exit(f'[错误] {source} 里没有找到图片')
    subset = Path(tempfile.mkdtemp(prefix='subset_', dir=str(workdir)))
    for f in files:
        shutil.copy2(f, subset / f.name)
    return subset


def main() -> None:
    args = parse_args()
    weights, source = Path(args.weights), Path(args.source)

    if not weights.exists():
        sys.exit(f'[错误] 找不到权重：{weights}')
    if not source.exists():
        sys.exit(f'[错误] 找不到图片：{source}')

    project = Path(args.project)
    project.mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO  # 放到参数校验之后再导入，--help 更快

    print(f'[信息] 权重   : {weights}')
    print(f'[信息] 图片   : {source}')
    print(f'[信息] 输出   : {project / args.name}')
    print(f'[信息] imgsz={args.imgsz}  batch={args.batch}  conf={args.conf}  iou={args.iou}')

    model = YOLO(str(weights), task='multi')
    fix_single_class_names(model, args.class_name)   # 必须在第一次 predict 之前调用

    subset_dir = None
    run_source = source
    if args.max_images > 0 and source.is_dir():
        subset_dir = collect_subset(source, args.max_images, project)
        run_source = subset_dir
        print(f'[信息] 只跑前 {args.max_images} 张（临时目录 {subset_dir}）')

    total = 0
    t0 = time.time()
    try:
        # stream=True：逐张产出，避免 20k 张的 Results 全部驻留内存
        for _ in model.predict(
                source=str(run_source),
                imgsz=args.imgsz,
                conf=args.conf,
                iou=args.iou,
                batch=args.batch,
                device=args.device if args.device else None,
                save=not args.no_save,
                save_txt=False,          # 多任务下无效，保留此行仅作说明
                stream=True,
                verbose=False,
                project=str(project),
                name=args.name,
                exist_ok=True,
        ):
            total += 1
    finally:
        if subset_dir is not None:
            shutil.rmtree(subset_dir, ignore_errors=True)

    # 每张图产出 3 个 Results（检测 / 可行驶 / 车道线），所以除以 3
    n_images = total // 3 if total % 3 == 0 else total
    dt = time.time() - t0
    print('\n[完成]')
    print(f'  处理图片: {n_images} 张（原始 Results 数 {total}）')
    print(f'  耗时    : {dt:.1f}s（{dt / max(n_images, 1) * 1000:.0f} ms/张）')
    if not args.no_save:
        print(f'  结果目录: {project / args.name}')
    print('  提示    : 测试集无标注，无法计算 mAP/IoU；需要指标请用 val 集。')


if __name__ == '__main__':
    main()
