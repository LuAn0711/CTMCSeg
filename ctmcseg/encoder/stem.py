"""
Stem Layer
Renamed from: Stem → Stem
Initial projection: (B, 3, H, W) → (B, embed_dim, H/4, W/4)
"""
from __future__ import annotations

import torch
import torch.nn as nn


class Stem(nn.Module):
    """Progressive overlapping projection to preserve thin crack responses."""
    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 128,
        progressive: bool = True,
    ) -> None:
        super().__init__()

        self.progressive = bool(progressive)
        if self.progressive:
            hidden = max(out_channels // 2, 8)
            self.proj = nn.Sequential(
                nn.Conv2d(in_channels, hidden, kernel_size=3, stride=2, padding=1, bias=False),
                nn.GroupNorm(self._norm_groups(hidden), hidden),
                nn.GELU(),
                nn.Conv2d(hidden, out_channels, kernel_size=3, stride=2, padding=1, bias=False),
            )
        else:
            self.proj = nn.Conv2d(in_channels, out_channels, kernel_size=4, stride=4)
        self.norm = nn.GroupNorm(self._norm_groups(out_channels), out_channels)

    @staticmethod
    def _norm_groups(channels: int, max_groups: int = 8) -> int:
        groups = min(max_groups, channels)
        while groups > 1 and channels % groups != 0:
            groups -= 1
        return max(groups, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.proj(x))
