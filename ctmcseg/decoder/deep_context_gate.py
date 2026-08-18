"""
Deep Context Channel-Gating Module (DCCG)

Extracts deep contextual statistics via global average pooling and produces
a per-channel multiplicative gate (1+gate) for the fused features.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class DeepContextChannelGate(nn.Module):
    """
    Deep Context Channel-Gating Module (DCCG).

    Applies AdaptiveAvgPool2d → MLP → Sigmoid to produce a channel-wise gate,
    then multiplies the input by (1 + gate) for residual-style modulation.
    """
    def __init__(self, decoder_dim: int) -> None:
        super().__init__()
        hidden = max(decoder_dim // 4, 8)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(decoder_dim, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden, decoder_dim, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.gate(x)
