"""
Bidirectional Multi-Scale Fusion Block (BiMS-Fuse)

Renamed from: FeatureFuseBlock (CTMCSeg v1) → BidirectionalMultiScaleFusionBlock (CTMCSeg JAG-style)

Local calibration block used in both FPN (top-down) and PAN (bottom-up) paths
of the bidirectional decoder.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .conv_gn_act import ConvGNAct


class BidirectionalMultiScaleFusionBlock(nn.Module):
    """
    Bidirectional Multi-Scale Fusion Block (BiMS-Fuse).

    Two sequential ConvGNAct layers for local feature calibration after
    concatenation in FPN/PAN fusion paths.
    """
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            ConvGNAct(in_channels, out_channels, kernel_size=3),
            ConvGNAct(out_channels, out_channels, kernel_size=3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)
