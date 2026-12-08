"""
ATM: Atmospheric Transmission-guided Enhancement Module

Physics-inspired infrared feature enhancement based on a single-branch
transmission decomposition. The module predicts an IR transmission-like map
and a bias term, then reconstructs a cleaned feature representation:

    ir_clean = (ir - l_ir) / t_ir
"""

import torch
import torch.nn as nn


class SingleAtmDecomp(nn.Module):
    """
    Single-branch Atmospheric Transmission Decomposition Module.

    Args:
        channels: Number of input feature channels.
        eps: Small constant for numerical stability.
        t_ir_min: Minimum transmission value for IR.
        limit_mode: Output limiting mode ("tanh" or "clamp").
        limit_value: Maximum absolute value for output features.
    """

    def __init__(self, channels, eps=1e-6, t_ir_min=0.1,
                 limit_mode="clamp", limit_value=5.0):
        super().__init__()
        self.eps = eps
        self.t_ir_min = t_ir_min
        self.limit_mode = limit_mode
        self.limit_value = limit_value

        self.t_ir_net = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(channels, 1, 3, padding=2, dilation=2),
            nn.Sigmoid(),
        )
        self.l_ir_net = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.Tanh(),
        )
        self.l_scale = nn.Parameter(torch.tensor(0.1))

        last_conv_ir = self.t_ir_net[-2]
        if isinstance(last_conv_ir, nn.Conv2d) and last_conv_ir.bias is not None:
            nn.init.constant_(last_conv_ir.bias, 2.0)

    def _limit(self, x):
        """Apply output limiting to prevent feature explosion."""
        if self.limit_mode == "tanh":
            return torch.tanh(x) * self.limit_value
        if self.limit_mode == "clamp":
            return torch.clamp(x, -self.limit_value, self.limit_value)
        return x

    def forward(self, f_ir):
        """
        Forward pass for infrared atmospheric decomposition.

        Args:
            f_ir: IR features [B, C, H, W].

        Returns:
            f_ir_clean: Enhanced IR features.
            aux: Dictionary with t_ir and l_ir.
        """
        t_ir = self.t_ir_net(f_ir)
        t_ir = torch.clamp(t_ir, min=self.t_ir_min) + self.eps

        l_ir = self.l_ir_net(f_ir) * self.l_scale
        f_ir_clean = (f_ir - l_ir) / t_ir
        f_ir_clean = self._limit(f_ir_clean)

        aux = {"t_ir": t_ir, "l_ir": l_ir}
        return f_ir_clean, aux
