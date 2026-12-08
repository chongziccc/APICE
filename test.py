"""
APICE Testing Script

Test trained APICE models on various IR-VIS fusion datasets.
"""

import argparse
import os
import statistics
import time
import torch
from PIL import Image
import torchvision.transforms as T
from models.backbone import APICE


# =============================================================================
# Configuration
# =============================================================================
method = 'APICE'
window_size = 16
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# =============================================================================
# Ablation variant configuration
# =============================================================================
METHOD_SPECS = {
    'APICE':     {'model_args': {},                        'ckpt_prefix': 'APICE'},
    'wo_ATM':    {'model_args': {'use_ATM': False},        'ckpt_prefix': 'wo_ATM'},
    'plainconv': {'model_args': {'use_simple_conv': True}, 'ckpt_prefix': 'plainconv'},
    'wo_Lrec':   {'model_args': {},                        'ckpt_prefix': 'wo_Lrec'},
    'wo_APCL':   {'model_args': {},                        'ckpt_prefix': 'wo_APCL'},
    'wo_MSGE':   {'model_args': {'use_MSGE': False},       'ckpt_prefix': 'wo_MSGE'},
}
ckpt_dir = 'checkpoints'

# Test datasets
# Full evaluation: ['TNO_test', 'MSRS_test', 'RoadScene_test', 'M3FD_test', 'LLVIP_test']
datasets = ['TNO_test', 'MSRS_test', 'M3FD_test', 'LLVIP_test']
results_dirs = ['TNO', 'MSRS', 'M3FD', 'LLVIP']
RESULTS_DIR_MAP = dict(zip(datasets, results_dirs))

# NOTE: Update this path for your environment or pass --data-root
data_root = '/path/to/Source-Image'

VALID_EXTS = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', default=method, choices=list(METHOD_SPECS.keys()), help='Model or ablation variant to evaluate')
    parser.add_argument('--checkpoint', help='Path to a checkpoint (.pth) file')
    parser.add_argument('--data-root', default=data_root, help='Root directory containing test datasets')
    parser.add_argument('--dataset', help='Single dataset folder name containing ir/ and vi/ subdirectories')
    parser.add_argument('--output-dir', help='Output directory for fused images (requires --dataset)')
    args = parser.parse_args()
    if args.output_dir and not args.dataset:
        parser.error('--output-dir requires --dataset')
    return args


def main():
    args = parse_args()
    spec = METHOD_SPECS[args.method]
    eval_datasets = [args.dataset] if args.dataset else datasets
    eval_results_dirs = [RESULTS_DIR_MAP.get(args.dataset, args.dataset)] if args.dataset else results_dirs

    model_path = args.checkpoint or os.path.join('.', ckpt_dir, f"{spec['ckpt_prefix']}.pth")
    print(f"Loading model ({args.method}): {model_path}")
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=True)
    options = checkpoint.get('model_args', spec['model_args']) if isinstance(checkpoint, dict) else spec['model_args']
    model = APICE(**options)
    state_dict = checkpoint['net'] if isinstance(checkpoint, dict) and 'net' in checkpoint else checkpoint
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    run_name = os.path.splitext(os.path.basename(model_path))[0]
    transform = T.Compose([T.Grayscale(), T.ToTensor()])

    for ds_idx, ds_name in enumerate(eval_datasets):
        root_path = os.path.join(args.data_root, ds_name)
        ir_dir = os.path.join(root_path, 'ir')
        img_list = sorted(f for f in os.listdir(ir_dir) if f.lower().endswith(VALID_EXTS))
        fused_path = args.output_dir or os.path.join('Results', eval_results_dirs[ds_idx], run_name)
        os.makedirs(fused_path, exist_ok=True)

        fuse_times = []
        for img_name in img_list:
            img_ir_path = os.path.join(ir_dir, img_name)
            img_vis_path = os.path.join(root_path, 'vi', img_name)

            img_ir = Image.open(img_ir_path)
            img_vis = Image.open(img_vis_path)
            ori_size = img_ir.size

            img_ir = transform(img_ir).view(1, 1, ori_size[1], ori_size[0]).to(device)
            img_vis = transform(img_vis).view(1, 1, ori_size[1], ori_size[0]).to(device)

            with torch.no_grad():
                _, _, h_old, w_old = img_ir.size()
                h_pad = (window_size - h_old % window_size) % window_size
                w_pad = (window_size - w_old % window_size) % window_size

                if h_pad > 0:
                    img_ir = torch.cat([img_ir, torch.flip(img_ir, [2])], 2)[:, :, :h_old + h_pad, :]
                    img_vis = torch.cat([img_vis, torch.flip(img_vis, [2])], 2)[:, :, :h_old + h_pad, :]
                if w_pad > 0:
                    img_ir = torch.cat([img_ir, torch.flip(img_ir, [3])], 3)[:, :, :, :w_old + w_pad]
                    img_vis = torch.cat([img_vis, torch.flip(img_vis, [3])], 3)[:, :, :, :w_old + w_pad]

                start_time = time.time()
                out = model(img_ir, img_vis)[0]
                end_time = time.time()
                fuse_times.append(end_time - start_time)

                out = out[..., :h_old, :w_old].clamp(0.0, 1.0).view(ori_size[1], ori_size[0])
                pixels = (out * 255.0 + 0.5).clamp(0.0, 255.0).byte().cpu().numpy()
                Image.fromarray(pixels, mode='L').save(os.path.join(fused_path, img_name))

        if len(fuse_times) > 1:
            avg_time = statistics.mean(fuse_times[1:])
            print(f"[{ds_name}] {len(img_list)} images -> {fused_path} (avg time: {avg_time:.4f}s)")
        else:
            print(f"[{ds_name}] {len(img_list)} images -> {fused_path}")


if __name__ == '__main__':
    main()
