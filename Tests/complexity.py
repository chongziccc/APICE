"""
Complexity Benchmark for APICE

测量模型的：
- Params: 总参数量
- FLOPs: 单次前向计算量（GMac，按一对 256x256 输入估算）
- FPS:   GPU 推理帧率（warm-up 后取均值）
- Memory: GPU 显存占用峰值

Usage:
    python complexity.py   # 直接运行，无需任何参数

Author: APICE project
"""

import os
import sys
import time

import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.backbone import APICE


def count_parameters(model):
    """统计可训练参数总量。"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def measure_flops(model, ir_dummy, vis_dummy):
    """用 thop 测 FLOPs。返回 (MACs, Params)。"""
    try:
        from thop import profile
        macs, params = profile(model, inputs=(ir_dummy, vis_dummy), verbose=False)
        return macs, params
    except ImportError:
        print("[WARN] thop not installed. Run: pip install thop")
        return None, None


def measure_fps(model, ir_dummy, vis_dummy, runs=200, warmup=50):
    """
    测量推理 FPS。

    流程：
    1. warmup 次预热（GPU 编译 cuDNN kernels）
    2. runs 次正式测量，每次完整 cuda.synchronize 后再计时
    3. 返回平均单帧时间 (ms) 和 FPS
    """
    model.eval()
    device = ir_dummy.device

    # Warmup
    print(f"  Warming up ({warmup} runs)...")
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(ir_dummy, vis_dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()

    # Measure
    print(f"  Measuring ({runs} runs)...")
    times = []
    with torch.no_grad():
        for _ in range(runs):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = model(ir_dummy, vis_dummy)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            times.append(t1 - t0)

    avg_time = sum(times) / len(times)
    fps = 1.0 / avg_time
    return avg_time * 1000, fps   # ms, fps


def measure_memory(model, ir_dummy, vis_dummy):
    """测量 GPU 显存峰值占用 (MB)。"""
    if not torch.cuda.is_available():
        return None
    torch.cuda.reset_peak_memory_stats()
    model.eval()
    with torch.no_grad():
        _ = model(ir_dummy, vis_dummy)
    torch.cuda.synchronize()
    peak_bytes = torch.cuda.max_memory_allocated()
    return peak_bytes / (1024 ** 2)


def main(args):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # 解析输入尺寸
    if len(args.input_size) == 1:
        H = W = args.input_size[0]
    else:
        H, W = args.input_size[0], args.input_size[1]
    print(f"Input size: {H}x{W}, batch=1, channels=1")

    # 构造模型
    model = APICE(base_ch=16, out_ch=1).to(device)
    model.eval()

    # 构造 dummy 输入（1 通道灰度图，与你训练时一致）
    ir_dummy = torch.randn(1, 1, H, W, device=device)
    vis_dummy = torch.randn(1, 1, H, W, device=device)

    print("\n" + "=" * 60)
    print("APICE Complexity Benchmark")
    print("=" * 60)

    # 1. Params
    total_params, trainable_params = count_parameters(model)
    print(f"\n[1] Parameters")
    print(f"    Total:     {total_params:>12,} ({total_params / 1e6:.3f} M)")
    print(f"    Trainable: {trainable_params:>12,} ({trainable_params / 1e6:.3f} M)")

    # 2. FLOPs
    print(f"\n[2] FLOPs (single forward pass)")
    macs, _ = measure_flops(model, ir_dummy, vis_dummy)
    if macs is not None:
        print(f"    MACs:  {macs / 1e9:.3f} GMac")
        print(f"    FLOPs: {macs * 2 / 1e9:.3f} GFLOPs   (FLOPs ≈ 2 × MACs)")

    # 3. FPS
    print(f"\n[3] Inference Speed")
    avg_ms, fps = measure_fps(model, ir_dummy, vis_dummy,
                              runs=args.runs, warmup=args.warmup)
    print(f"    Avg latency: {avg_ms:.3f} ms / image")
    print(f"    FPS:         {fps:.2f}")

    # 4. Memory
    print(f"\n[4] GPU Memory")
    mem = measure_memory(model, ir_dummy, vis_dummy)
    if mem is not None:
        print(f"    Peak:  {mem:.2f} MB")
    else:
        print(f"    (CUDA not available, skipped)")

    # 5. 论文行
    print("\n" + "=" * 60)
    print("Paper-ready row (copy-paste this):")
    print("=" * 60)
    macs_str = f"{macs / 1e9:.2f}" if macs else "-"
    print(f"  Method | Params (M) | MACs/FLOPs_thop (G) | FPS    | GPU")
    print(f"  APICE  | {total_params/1e6:.3f}      | {macs_str}                | {fps:.2f}  | {torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'}")


if __name__ == "__main__":
    # ============================================================
    # 直接在这里修改参数，运行时无需带任何命令行参数
    # ============================================================
    INPUT_SIZE = [1024, 1280]       # 输入尺寸: [256] 表示 256x256标准;msrs run 100 [480, 640]  llvip 1024×1280 run50
    RUNS       = 50         # FPS 测量的正式运行次数
    WARMUP     = 50          # FPS 测量前的预热次数

    class Args:
        input_size = INPUT_SIZE
        runs       = RUNS
        warmup     = WARMUP

    main(Args())
