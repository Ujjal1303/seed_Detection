"""Building blocks for HybridSeedNet: Mish activation and CBAM attention."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Mish(nn.Module):
    """Mish activation: f(x) = x * tanh(softplus(x)).

    Smooth and non-monotonic, avoids the "dying neuron" issue of ReLU/ReLU6.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.tanh(F.softplus(x))


class ChannelAttention(nn.Module):
    """CBAM channel attention: learns WHICH feature channels matter.

    Input:  (B, C, H, W)
    Output: (B, C, 1, 1) channel weights in [0, 1]
    """

    def __init__(self, in_channels: int, reduction_ratio: int = 16):
        super().__init__()
        mid = max(1, in_channels // reduction_ratio)
        self.shared_mlp = nn.Sequential(
            nn.Linear(in_channels, mid),
            nn.ReLU(inplace=True),
            nn.Linear(mid, in_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        avg = x.mean(dim=[2, 3])
        mx = x.amax(dim=[2, 3])
        avg_out = self.shared_mlp(avg)
        max_out = self.shared_mlp(mx)
        mc = torch.sigmoid(avg_out + max_out)
        return mc.view(b, c, 1, 1)


class SpatialAttention(nn.Module):
    """CBAM spatial attention: learns WHERE in the feature map matters.

    Input:  (B, C, H, W) — channel-refined features
    Output: (B, 1, H, W) spatial weights in [0, 1]
    """

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = x.mean(dim=1, keepdim=True)
        mx = x.amax(dim=1, keepdim=True)
        concat = torch.cat([avg, mx], dim=1)
        return torch.sigmoid(self.conv(concat))


class CBAM(nn.Module):
    """Convolutional Block Attention Module (Woo et al., 2018).

    Applies channel attention followed by spatial attention.
    """

    def __init__(self, in_channels: int, reduction_ratio: int = 16, spatial_kernel: int = 7):
        super().__init__()
        self.channel_att = ChannelAttention(in_channels, reduction_ratio)
        self.spatial_att = SpatialAttention(spatial_kernel)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mc = self.channel_att(x)
        x_c = x * mc
        ms = self.spatial_att(x_c)
        return x_c * ms
