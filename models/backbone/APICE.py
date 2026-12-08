"""
APICE: Atmospheric Physics-Inspired Cross-modal Enhancement Network

Main fusion network architecture combining:
- ATM for infrared enhancement
- MSGE for visible light enhancement
- UNet-style encoder-decoder for multi-scale fusion
"""

import torch
import torch.nn as nn

from .CBAM import CBAM
from .ATM import SingleAtmDecomp
from .MSGE import IRGuidedMSGE
from .simple_conv_baseline import SimpleConvBaseline


class ResBlock(nn.Module):
    """Residual block with learnable residual weight."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.res_w = nn.Parameter(torch.tensor(0.1))
        self.body = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1),
        )
        self.proj = nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0) if in_ch != out_ch else None

    def forward(self, x):
        out = self.body(x)
        if x.shape[1] != out.shape[1]:
            x = self.proj(x)
        return self.res_w.clamp(0.05, 1.0) * out + x


class FuseBlock(nn.Module):
    """Feature fusion block for combining IR and VIS features at each scale."""

    def __init__(self, in_ch, w_init=0.1):
        super().__init__()
        self.mix = nn.Conv2d(2 * in_ch, in_ch, 1)
        self.refine = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(in_ch, in_ch, 3, 1, 1),
        )
        self.w = nn.Parameter(torch.tensor(w_init))

    def forward(self, ir, vis):
        x = self.mix(torch.cat([ir, vis], dim=1))
        return x + self.w * self.refine(x)


class DualBranchEncoder(nn.Module):
    """
    Dual-branch encoder for IR and VIS modalities.

    Applies ATM enhancement to IR features and MSGE enhancement to VIS features
    at mid-level scales where spatial structure information is preserved.
    """

    def __init__(self, base_ch=16, use_simple_conv=False, use_MSGE=True, use_ATM=True):
        super().__init__()
        self.use_MSGE = use_MSGE
        self.use_ATM = use_ATM

        self.ir_layers = nn.ModuleList([
            ResBlock(1, base_ch),
            ResBlock(base_ch, base_ch * 2),
            ResBlock(base_ch * 2, base_ch * 4),
            ResBlock(base_ch * 4, base_ch * 8),
        ])
        self.vis_layers = nn.ModuleList([
            ResBlock(1, base_ch),
            ResBlock(base_ch, base_ch * 2),
            ResBlock(base_ch * 2, base_ch * 4),
            ResBlock(base_ch * 4, base_ch * 8),
        ])
        self.fuse_conv = nn.ModuleList([
            FuseBlock(base_ch, w_init=0.05),
            FuseBlock(base_ch * 2, w_init=0.08),
            FuseBlock(base_ch * 4, w_init=0.12),
            FuseBlock(base_ch * 8, w_init=0.15),
        ])

        self.cbam_ir = nn.ModuleList([
            None, None,
            CBAM(base_ch * 4, reduction=16, sa_kernel=7),
            CBAM(base_ch * 8, reduction=16, sa_kernel=5),
        ])
        self.cbam_vis = nn.ModuleList([
            None, None,
            CBAM(base_ch * 4, reduction=16, sa_kernel=7),
            CBAM(base_ch * 8, reduction=16, sa_kernel=5),
        ])

        if use_simple_conv:
            self.atm_list = nn.ModuleList([
                None,
                None,
                SimpleConvBaseline(base_ch * 4),
                SimpleConvBaseline(base_ch * 8),
            ])
        else:
            self.atm_list = nn.ModuleList([
                None,
                None,
                SingleAtmDecomp(base_ch * 4, eps=1e-6, t_ir_min=0.2,
                                limit_mode="clamp", limit_value=5.0),
                SingleAtmDecomp(base_ch * 8, eps=1e-6, t_ir_min=0.2,
                                limit_mode="clamp", limit_value=5.0),
            ])

        self.enable_atm = use_ATM
        self.down = nn.MaxPool2d(2)

        if use_MSGE:
            self.MSGE2 = IRGuidedMSGE(base_ch * 4, lp_k=7, edge_sharpness=2.0,
                                      noise_strength=0.7, inject_strength=0.8)
            self.MSGE3 = IRGuidedMSGE(base_ch * 8, lp_k=7, edge_sharpness=2.0,
                                      noise_strength=0.7, inject_strength=0.8)
        else:
            self.MSGE2 = None
            self.MSGE3 = None

    def forward(self, ir, vis):
        dn_packs = {}
        fused_feats = []
        x_ir, x_vis = ir, vis
        atm_packs = {}

        for i, (layer_ir, layer_vis, fuse_conv) in enumerate(
            zip(self.ir_layers, self.vis_layers, self.fuse_conv)
        ):
            feat_ir = layer_ir(x_ir)
            feat_vis = layer_vis(x_vis)

            if self.cbam_ir[i] is not None:
                feat_ir = self.cbam_ir[i](feat_ir)
                feat_vis = self.cbam_vis[i](feat_vis)

            feat_ir_raw = feat_ir
            if self.enable_atm and i in [2, 3]:
                feat_ir, aux = self.atm_list[i](feat_ir)
                atm_packs[i] = {
                    "feat_ir_raw": feat_ir_raw,
                    "feat_ir_clean": feat_ir,
                    "aux": aux,
                }

            if self.use_MSGE:
                if i == 2:
                    feat_vis, dn_aux = self.MSGE2(feat_ir, feat_vis)
                    dn_packs[i] = dn_aux
                elif i == 3:
                    feat_vis, dn_aux = self.MSGE3(feat_ir, feat_vis)
                    dn_packs[i] = dn_aux

            fused = fuse_conv(feat_ir, feat_vis)
            fused_feats.append(fused)

            if i < 3:
                x_ir = self.down(feat_ir)
                x_vis = self.down(feat_vis)

        return fused_feats[-1], fused_feats, atm_packs, dn_packs


class DecoderBlock(nn.Module):
    """Decoder block with upsampling and skip connection."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1),
            nn.Conv2d(out_ch, out_ch, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.conv = ResBlock(out_ch * 2, out_ch)

    def forward(self, x, skip_feat):
        x_up = self.up(x)
        return self.conv(torch.cat([x_up, skip_feat], dim=1))


class APICE(nn.Module):
    """
    UNet-based fusion network for infrared-visible image fusion.

        Args:
            base_ch: Base number of channels.
            out_ch: Output channels.
            use_simple_conv: Replace ATM with a plain IR convolutional baseline.
            use_MSGE: Enable IR-guided VIS enhancement.
            use_ATM: Enable ATM module. When False, IR features bypass ATM entirely.
    """

    def __init__(self, base_ch=16, out_ch=1, use_simple_conv=False, use_MSGE=True, use_ATM=True):
        super().__init__()
        self.encoder = DualBranchEncoder(
            base_ch,
            use_simple_conv=use_simple_conv,
            use_MSGE=use_MSGE,
            use_ATM=use_ATM,
        )
        self.layer1 = DecoderBlock(in_ch=base_ch * 8, out_ch=base_ch * 4)
        self.layer2 = DecoderBlock(in_ch=base_ch * 4, out_ch=base_ch * 2)
        self.layer3 = DecoderBlock(in_ch=base_ch * 2, out_ch=base_ch)
        self.final_conv = nn.Conv2d(base_ch, out_ch, kernel_size=1)

    def forward(self, ir, vis):
        _, feats, atm_pack, dn_pack = self.encoder(ir, vis)
        f1, f2, f3, f4 = feats

        x = self.layer1(f4, f3)
        x = self.layer2(x, f2)
        x = self.layer3(x, f1)

        logits = self.final_conv(x)
        output = torch.clamp(logits, 0.0, 1.0)
        return output, {"atm": atm_pack, "dn": dn_pack}
