import os
import sys
import time
import statistics
import torch

# ===== 1) set project root =====
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

# ===== 2) import model =====
from models.backbone.APICE import APICE


def count_parameters(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


def measure_inference_time(model, ir, vis, warmup=50, runs=300, use_fp16=False):
    model.eval()

    if use_fp16:
        ir = ir.half()
        vis = vis.half()
        model = model.half()

    # warm-up
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(ir, vis)
    torch.cuda.synchronize()

    starter = torch.cuda.Event(enable_timing=True)
    ender = torch.cuda.Event(enable_timing=True)

    times = []
    with torch.no_grad():
        for _ in range(runs):
            starter.record()
            _ = model(ir, vis)
            ender.record()
            torch.cuda.synchronize()
            times.append(starter.elapsed_time(ender))  # ms

    avg = statistics.mean(times)
    std = statistics.pstdev(times)
    return avg, std


def measure_flops(model, ir, vis):
    try:
        from thop import profile
        macs, params = profile(model, inputs=(ir, vis), verbose=False)
        return macs, params
    except Exception as e:
        print(f"[WARN] FLOPs/MACs measurement skipped: {e}")
        return None, None


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # ===== 3) build model =====
    model = APICE(base_ch=16, out_ch=1, use_simple_conv=False, use_MSGE=True).to(device)

    # ===== 4) dummy input =====
    # APICE forward expects (ir, vis), both single-channel tensors.
    ir = torch.randn(1, 1, 256, 256, device=device)
    vis = torch.randn(1, 1, 256, 256, device=device)

    # ===== 5) params =====
    total_params, trainable_params = count_parameters(model)
    print(f"Total params:      {total_params}")
    print(f"Trainable params:  {trainable_params}")
    print(f"Params (M):        {trainable_params / 1e6:.4f}M")

    # ===== 6) FLOPs / MACs =====
    macs, thop_params = measure_flops(model, ir, vis)
    if macs is not None:
        print(f"MACs (G):          {macs / 1e9:.4f}G")
        print(f"THOP Params (M):   {thop_params / 1e6:.4f}M")

    # ===== 7) inference time =====
    if device.type == "cuda":
        avg_ms, std_ms = measure_inference_time(
            model, ir, vis, warmup=50, runs=300, use_fp16=False
        )
        print(f"Inference time:    {avg_ms:.4f} ± {std_ms:.4f} ms")
        print(f"FPS:               {1000.0 / avg_ms:.2f}")
    else:
        print("[WARN] CUDA not available, GPU inference timing skipped.")


if __name__ == "__main__":
    main()