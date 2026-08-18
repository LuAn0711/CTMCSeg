"""
Conv + GroupNorm + Activation Unit

Convolution + GroupNorm + activation unit, preserving the original project's
GroupNorm style.
"""
from __future__ import annotations

import torch
import torch.nn as nn

def _norm_groups(channels: int, max_groups: int = 8) -> int:
    """Select a divisible group count for GroupNorm, avoiding 0 groups for small channel counts."""
    groups = min(max_groups, channels)
    while groups > 1 and channels % groups != 0:
        groups -= 1
    return max(groups, 1)

class ConvGNAct(nn.Module):
    """Convolution + GroupNorm + Activation unit."""
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int | None = None,
        groups: int = 1,
        act: bool = True,
    ) -> None:
        super().__init__()
        if padding is None:
            padding = kernel_size // 2

        layers: list[nn.Module] = [
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                groups=groups,
                bias=False,
            ),
            nn.GroupNorm(_norm_groups(out_channels), out_channels),
        ]
        if act:
            layers.append(nn.GELU())
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)
