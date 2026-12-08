"""
CBAM: Convolutional Block Attention Module

Combines channel attention and spatial attention for feature refinement.
Reference: https://arxiv.org/abs/1807.06521
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    """Channel attention module using global average and max pooling."""

    def __init__(self, channels, reduction=16):
        super().__init__()
        mid = max(channels // reduction, 4)
        # Ensure minimum mid channels for deeper layers
        if channels >= 64:
            mid = max(mid, 8)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, mid, 1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, channels, 1, bias=True)
        )

    def forward(self, x):
        avg = F.adaptive_avg_pool2d(x, 1)
        mx = F.adaptive_max_pool2d(x, 1)
        attn = torch.sigmoid(self.mlp(avg) + self.mlp(mx))
        return x * attn


class SpatialAttention(nn.Module):
    """Spatial attention module using channel-wise pooling."""

    def __init__(self, kernel_size=7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=True)

    def forward(self, x):
        avg = torch.mean(x, dim=1, keepdim=True)
        mx, _ = torch.max(x, dim=1, keepdim=True)
        attn = torch.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))
        return x * attn


class CBAM(nn.Module):
    """
    Convolutional Block Attention Module.

    Sequentially applies channel attention followed by spatial attention.

    Args:
        channels: Number of input channels
        reduction: Channel reduction ratio for channel attention
        sa_kernel: Kernel size for spatial attention convolution
    """

    def __init__(self, channels, reduction=16, sa_kernel=7):
        super().__init__()
        self.ca = ChannelAttention(channels, reduction)
        self.sa = SpatialAttention(sa_kernel)

    def forward(self, x):
        x = self.ca(x)
        x = self.sa(x)
        return x
