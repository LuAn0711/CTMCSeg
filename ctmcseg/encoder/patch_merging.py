"""
Patch Merging Downsample

2×2 downsampling layer: Conv2d stride=2 + GroupNorm.
Used between encoder stages to halve resolution and double channels.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class PatchMerging(nn.Module):
    """Downsampling: resolution ÷2, channels ×2."""
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.down = nn.Conv2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.norm = nn.GroupNorm(out_channels // 8, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.down(x))
