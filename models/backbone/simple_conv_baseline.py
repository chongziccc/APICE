import torch
import torch.nn as nn


class SimpleConvBaseline(nn.Module):
    """
    Ablation baseline: replace SingleAtmDecomp with plain 3x3 convolutions
    of comparable parameter count.

    Used by the 'ATM -> Plain Conv' ablation variant to verify that the
    gain of ATM comes from the physics-inspired transmission-bias formulation
    (F - L) / t rather than from additional parameters. This is distinct
    from the 'w/o ATM' variant (use_ATM=False), which bypasses the ATM call
    site entirely.
    """

    def __init__(self, channels):
        super().__init__()
        self.ir_conv = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
        )
        self.ir_res_w = nn.Parameter(torch.tensor(0.1))

    def forward(self, f_ir):
        w_ir = self.ir_res_w.clamp(0.01, 0.5)
        f_ir_clean = f_ir + w_ir * self.ir_conv(f_ir)
        return f_ir_clean, {}
