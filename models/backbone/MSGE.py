"""
MSGE: Multi-Scale Guided Enhancement Module

IR-guided visible light high-frequency enhancement using Laplacian pyramid
decomposition. Input feature maps are expected to have spatial sizes divisible
by 2**levels so the pyramid remains well aligned across scales.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .CBAM import CBAM


def build_laplacian_pyramid(x: torch.Tensor, levels: int = 3, k: int = 5):
    """
    Build Laplacian pyramid with downsample + upsample decomposition.

    Returns: [high_0 (finest), high_1, ..., high_{L-1}, low_L]
    """
    pyr = []
    cur = x
    for _ in range(levels):
        low = F.avg_pool2d(cur, kernel_size=k, stride=2, padding=k // 2)
        up = F.interpolate(low, size=cur.shape[-2:], mode="bilinear", align_corners=False)
        high = cur - up
        pyr.append(high)
        cur = low
    pyr.append(cur)
    return pyr


def reconstruct_from_pyramid(pyr):
    """Reconstruct image from Laplacian pyramid."""
    cur = pyr[-1]
    for high in reversed(pyr[:-1]):
        up = F.interpolate(cur, size=high.shape[-2:], mode="bilinear", align_corners=False)
        cur = up + high
    return cur


class LearnableEdge(nn.Module):
    """
    Learnable edge detector combining Sobel gradients and a learned mask.

    The traditional branch uses detector parameters instead of per-batch
    normalization so training and inference share the same edge mapping.
    """

    def __init__(self, channels: int, sharpness: float = 2.0):
        super().__init__()
        self.sharpness = float(sharpness)

        sobel_x = torch.tensor([[-1., 0., 1.],
                                [-2., 0., 2.],
                                [-1., 0., 1.]], dtype=torch.float32).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[1., 2., 1.],
                                [0., 0., 0.],
                                [-1., -2., -1.]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer("sobel_x", sobel_x)
        self.register_buffer("sobel_y", sobel_y)

        mid = max(1, channels // 4)
        self.refine_edge = nn.Sequential(
            nn.Conv2d(channels, mid, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(mid, 1, 3, padding=1),
            nn.Sigmoid(),
        )
        self.blend = nn.Parameter(torch.tensor(0.5))
        self.edge_scale = nn.Parameter(torch.tensor(1.0))
        self.edge_threshold = nn.Parameter(torch.tensor(0.5))

    def forward(self, ir_feat: torch.Tensor):
        g = ir_feat.mean(dim=1, keepdim=True)
        gx = F.conv2d(g, self.sobel_x.to(device=g.device, dtype=g.dtype), padding=1)
        gy = F.conv2d(g, self.sobel_y.to(device=g.device, dtype=g.dtype), padding=1)
        mag = gx.abs() + gy.abs()

        scale = self.edge_scale.abs() + 1e-6
        threshold = self.edge_threshold.clamp(0.0, 5.0)
        trad_mask = torch.sigmoid(self.sharpness * (scale * mag - threshold))

        learn_mask = self.refine_edge(ir_feat)
        a = self.blend.clamp(0.0, 1.0)
        return (a * learn_mask + (1.0 - a) * trad_mask).clamp(0.0, 1.0)


class IRGuidedMSGE(nn.Module):
    """
    IR-Guided Multi-Scale Guided Enhancement Module.

    Uses thermal IR to guide VIS high-frequency denoising and structural
    enhancement via multi-scale Laplacian pyramid decomposition.
    """

    def __init__(
        self,
        channels: int,
        lp_k: int = 5,
        pyramid_levels: int = 3,
        edge_sharpness: float = 2.0,
        noise_strength: float = 0.6,
        inject_strength: float = 0.85,
        detach_ir_for_mask: bool = True,
        refine: bool = True,
    ):
        super().__init__()
        self.lp_k = int(lp_k)
        self.pyramid_levels = int(pyramid_levels)
        self.noise_strength = float(noise_strength)
        self.inject_strength = float(inject_strength)
        self.detach_ir_for_mask = bool(detach_ir_for_mask)

        self.edge_detector = LearnableEdge(channels, sharpness=edge_sharpness)
        self.alpha_net = nn.Sequential(
            nn.Conv2d(2 * channels, channels, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            CBAM(channels, reduction=8),
            nn.Conv2d(channels, 1, 1),
            nn.Sigmoid(),
        )
        self.noise_net = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

        mid = max(1, channels // 4)
        self.texture_gate = nn.Sequential(
            nn.Conv2d(channels, mid, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(mid, 1, 1),
            nn.Sigmoid(),
        )
        self.level_weights = nn.Parameter(torch.ones(self.pyramid_levels) * 0.5)

        self.low_freq_gate = nn.Sequential(
            nn.Conv2d(2 * channels, channels, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.Tanh(),
        )
        self.low_freq_scale = nn.Parameter(torch.tensor(0.1))

        self.refine_net = None
        if refine:
            self.refine_net = nn.Sequential(
                nn.Conv2d(channels, channels, 3, padding=1),
                nn.LeakyReLU(0.2, inplace=True),
                CBAM(channels, reduction=8),
                nn.Conv2d(channels, channels, 3, padding=1),
            )
            self.w = nn.Parameter(torch.tensor(0.2))

    def _denoise_high(self, vis_high, m):
        """Texture-aware denoising for high-frequency bands."""
        noise = self.noise_net(vis_high)
        texture_conf = self.texture_gate(vis_high)
        suppress = self.noise_strength * (1.0 - m) * (1.0 - texture_conf)
        return vis_high - suppress * noise

    def forward(self, ir_feat: torch.Tensor, vis_feat: torch.Tensor):
        vis_pyr = build_laplacian_pyramid(vis_feat, self.pyramid_levels, self.lp_k)
        ir_pyr = build_laplacian_pyramid(ir_feat, self.pyramid_levels, self.lp_k)

        lw = torch.sigmoid(self.level_weights)
        out_pyr = []
        last_alpha = None
        last_m = None

        for i in range(self.pyramid_levels):
            vis_h = vis_pyr[i]
            ir_h = ir_pyr[i]

            ir_for_mask = ir_h.detach() if self.detach_ir_for_mask else ir_h
            m = self.edge_detector(ir_for_mask)
            alpha = self.alpha_net(torch.cat([ir_h, vis_h], dim=1))

            vis_dn = self._denoise_high(vis_h, m)
            inject = alpha * ir_h + (1.0 - alpha) * vis_dn
            w_inj = (lw[i] * self.inject_strength).clamp(0.0, 1.0)
            vis_out = vis_dn + m * w_inj * (inject - vis_dn)

            out_pyr.append(vis_out)
            last_alpha = alpha
            last_m = m

        vis_low = vis_pyr[-1]
        ir_low = ir_pyr[-1]
        low_residual = self.low_freq_gate(torch.cat([ir_low, vis_low], dim=1))
        vis_low_mod = vis_low + self.low_freq_scale.clamp(0.0, 0.5) * low_residual
        out_pyr.append(vis_low_mod)

        vis_clean = reconstruct_from_pyramid(out_pyr)
        if self.refine_net is not None:
            vis_clean = vis_clean + self.w.clamp(0.0, 1.0) * self.refine_net(vis_clean)

        aux = {
            "mask": None if last_m is None else last_m.detach(),
            "alpha": None if last_alpha is None else last_alpha.detach(),
            "level_weights": lw.detach(),
        }
        return vis_clean, aux
