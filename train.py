"""
APICE Training Script

Atmospheric Physics-Inspired Cross-modal Enhancement for IR-VIS image fusion.

Supports training the full APICE model and ablation variants:
- Full APICE: ATM + MSGE + APCL
- w/o ATM: SimpleConvBaseline instead of ATM module
- w/o APCL: Disable transmission-scene consistency loss
- w/o MSGE: Disable multi-scale guided enhancement
"""

import os
import time
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm

from data.data_preprocess import FusionDataset
from models.backbone import APICE
from models.loss import loss_vif
from models.loss.APCL_loss import APCLLoss


# =============================================================================
# Configuration: Ablation variant selection
# =============================================================================
# Full:           method='APICE',     model_args={},                          use_atm_loss=True,  use_apcl=True
# w/o ATM:        method='wo_ATM',    model_args={'use_ATM': False},          use_atm_loss=False, use_apcl=False
# ATM->PlainConv: method='plainconv', model_args={'use_simple_conv': True},   use_atm_loss=False, use_apcl=False
# w/o L_rec:      method='wo_Lrec',   model_args={},                          use_atm_loss=False, use_apcl=True
# w/o APCL:       method='wo_APCL',   model_args={},                          use_atm_loss=True,  use_apcl=False
# w/o MSGE:       method='wo_MSGE',   model_args={'use_MSGE': False},         use_atm_loss=True,  use_apcl=True
# =============================================================================
method = 'APICE'
model_args = {}
use_atm_loss = True
use_apcl = True


# =============================================================================
# Dataset Configuration
# NOTE: Update these paths for your environment
# =============================================================================
root_MSRS_train_dir = '/path/to/datasets/MSRS/IR'
root_LLVIP_train_dir = '/path/to/datasets/LLVIP/IR'

MSRS_train = FusionDataset(root_MSRS_train_dir)
LLVIP_train = FusionDataset(root_LLVIP_train_dir)

TrainingDataset = MSRS_train + LLVIP_train
train_dataloader = DataLoader(
    TrainingDataset,
    batch_size=16,
    drop_last=True,
    shuffle=True,
    num_workers=8,
)


# =============================================================================
# Loss helpers
# =============================================================================
def lp(x, k=7):
    """Low-pass filter via average pooling."""
    return F.avg_pool2d(x, k, 1, k // 2)


def grad_mag(x):
    """Compute gradient magnitude using Sobel filters."""
    sobel_x = torch.tensor(
        [[-1., 0., 1.],
         [-2., 0., 2.],
         [-1., 0., 1.]],
        device=x.device,
        dtype=x.dtype,
    ).view(1, 1, 3, 3)
    sobel_y = torch.tensor(
        [[1., 2., 1.],
         [0., 0., 0.],
         [-1., -2., -1.]],
        device=x.device,
        dtype=x.dtype,
    ).view(1, 1, 3, 3)
    gx = F.conv2d(x, sobel_x, padding=1)
    gy = F.conv2d(x, sobel_y, padding=1)
    return gx.abs() + gy.abs()


def edge_mask_from_ir(ir):
    """Generate an IR-guided edge mask."""
    m = grad_mag(ir)
    m = m / (m.mean(dim=(2, 3), keepdim=True) + 1e-6)
    return torch.sigmoid(2.0 * (m - 1.0)).detach()


def guided_denoise_loss(fused, ir, vis, k=5):
    """Guided loss with low-frequency alignment and edge preservation."""
    m = edge_mask_from_ir(ir)
    lp_target = torch.max(lp(ir, k), lp(vis, k))
    L_low = F.l1_loss(lp(fused, k), lp_target)
    L_edge = (m * (grad_mag(fused) - grad_mag(ir)).abs()).mean()
    return L_low + L_edge


def compute_atm_loss(pack, device, levels=(2, 3)):
    """Consistency-only ATM loss."""
    L_consist = torch.tensor(0.0, device=device)

    atm_dict = pack.get("atm", {})
    if not isinstance(atm_dict, dict):
        return L_consist

    for lvl in levels:
        atm_pack = atm_dict.get(lvl)
        if atm_pack is None:
            continue

        feat_ir_raw = atm_pack["feat_ir_raw"]
        feat_ir_clean = atm_pack["feat_ir_clean"]
        aux = atm_pack["aux"]

        f_ir_rec = aux["t_ir"] * feat_ir_clean + aux["l_ir"]
        raw_mag = feat_ir_raw.detach().abs().mean() + 1e-6
        L_consist = L_consist + F.l1_loss(f_ir_rec, feat_ir_raw.detach()) / raw_mag

    return L_consist


def compute_phys_loss(pack, img_ir, img_vis, device, use_atm=True, use_apcl=True):
    """Combine ATM consistency and APCL TSC into a single physics term."""
    L_phys = torch.tensor(0.0, device=device)

    if use_atm:
        L_phys = L_phys + compute_atm_loss(pack, device=device, levels=(2, 3))

    if use_apcl:
        L_tsc, _ = apcl_loss(pack, img_ir, img_vis, levels=(2, 3))
        L_phys = L_phys + L_tsc

    return L_phys


# =============================================================================
# Model setup
# =============================================================================
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model = APICE(**model_args).to(device)
compute_loss = loss_vif.fusion_loss_vif().to(device)
apcl_loss = APCLLoss(w_tsc=1.0).to(device)

learning_rate = 3e-4
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
epoch = 15
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=15, eta_min=1e-6)


# =============================================================================
# Output directories
# =============================================================================
if method == 'APICE':
    image_save_dir = "./train_images"
    save_dir = "./checkpoints"
    ckpt_prefix = "APICE"
else:
    image_save_dir = f"./train_images_{method}"
    save_dir = f"./checkpoints_{method}"
    ckpt_prefix = method

os.makedirs(image_save_dir, exist_ok=True)
os.makedirs(save_dir, exist_ok=True)

log_prefix = "" if method == 'APICE' else f"[{method}] "

# =============================================================================
# Always train from scratch
# =============================================================================
print("Training from scratch")


# =============================================================================
# Training loop
# =============================================================================
for i in range(1, epoch + 1):
    start_time = time.time()
    print(f"{log_prefix}Training epoch {i} starting")

    model.train()
    loop = tqdm(train_dataloader)

    for idx, data in enumerate(loop):
        img_ir, img_vis = data
        img_ir = img_ir.to(device)
        img_vis = img_vis.to(device)

        fusion_out, pack = model(img_ir, img_vis)

        loss_gradient_raw, loss_intensity_raw, loss_ssim_raw = compute_loss(img_ir, img_vis, fusion_out)
        loss_gradient = 25 * loss_gradient_raw
        loss_intensity = 20 * loss_intensity_raw
        loss_ssim = 4 * loss_ssim_raw
        L_fusion = loss_gradient + loss_intensity + loss_ssim

        L_guid = 2 * guided_denoise_loss(fusion_out, img_ir, img_vis, k=3)

        if use_atm_loss or use_apcl:
            phys_scale = 0.0 if i <= 2 else min(0.5, (i - 1) / 10)
            L_phys = compute_phys_loss(
                pack,
                img_ir,
                img_vis,
                device,
                use_atm=use_atm_loss,
                use_apcl=use_apcl,
            )
            L_phys = 2 * phys_scale * L_phys
        else:
            L_phys = torch.tensor(0.0, device=device)

        total_loss = L_fusion + L_guid + L_phys

        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if idx % 500 == 0:
            stack = torch.cat([img_ir[0], img_vis[0], fusion_out[0]], dim=2)
            save_image(stack, f"{image_save_dir}/epoch_{i}_batch_{idx}.png")

        loop.set_description(f"{log_prefix}Epoch {i}/{epoch}")
        loop.set_postfix(
            Total=f"{total_loss.item():.4f}",
            Int=f"{loss_intensity.item():.3f}",
            Grad=f"{loss_gradient.item():.3f}",
            SSIM=f"{loss_ssim.item():.3f}",
            Guid=f"{L_guid.item():.3f}",
            Phys=f"{L_phys.item():.3f}",
        )

    time_consume = int(time.time() - start_time) // 60
    print(f"{log_prefix}Epoch {i} finished in {time_consume} minutes")

    scheduler.step()

    checkpoints = {
        "net": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "epoch": i,
    }

    print(f"{log_prefix}Saving epoch {i} model")
    torch.save(checkpoints, os.path.join(save_dir, f"{ckpt_prefix}_{i}.pth"))
