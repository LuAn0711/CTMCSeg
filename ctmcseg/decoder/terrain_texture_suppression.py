"""
Terrain Texture Suppression Branch (TTSB)

Suppresses false edges from mine surface textures via a dual-branch design:
high-frequency edge preservation + low-frequency background estimation with
spatial gating.
"""
from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .conv_gn_act import ConvGNAct


class TerrainTextureSuppressionBranch(nn.Module):
    """
    Terrain Texture Suppression Branch (TTSB).

    Mounted on the shallowest encoder features (x1). Suppresses pseudo-edges
    caused by repetitive mine-surface textures (gravel, tire tracks, etc.).

    - Main branch: preserves local edge responses
    - Low-freq branch: estimates background texture via separable large-kernel conv + pyramid pooling
    - keep_map: spatial gate (0=texture, 1=crack) blending edge_feat and low_feat
    """
    def __init__(
        self,
        channels: int,
        kernel_size: int = 7,
        pool_scales: Sequence[int] = (1, 2),
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.pool_scales = tuple(int(s) for s in pool_scales)

        self.edge_proj = ConvGNAct(channels, channels, kernel_size=3)

        self.low_freq = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=kernel_size,
                padding=padding,
                groups=channels,
                bias=False,
            ),
            ConvGNAct(channels, channels, kernel_size=1, padding=0),
        )

        self.context_fuse = ConvGNAct(
            channels * (1 + len(self.pool_scales)),
            channels,
            kernel_size=1,
            padding=0,
        )

        hidden = max(channels // 4, 8)
        self.keep_head = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden, 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _, _, h, w = x.shape
        edge_feat = self.edge_proj(x)
        low_feat = self.low_freq(x)

        context = [low_feat]
        for scale in self.pool_scales:
            pooled = F.adaptive_avg_pool2d(low_feat, output_size=(scale, scale))
            context.append(F.interpolate(pooled, size=(h, w), mode="bilinear", align_corners=False))

        keep_map = self.keep_head(self.context_fuse(torch.cat(context, dim=1)))

        refined = edge_feat * keep_map + low_feat * (1.0 - keep_map)
        return refined, keep_map
