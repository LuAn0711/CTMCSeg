"""
Standard soft Dice loss with Laplace smoothing for numerical stability.
"""
from __future__ import annotations

import torch
from torch.nn import Module


class DiceLoss(Module):
    """Soft Dice loss with Laplace smoothing."""
    def __init__(self, smooth: float = 1.0, dims: tuple[int, int] = (-2, -1)) -> None:
        super().__init__()
        self.smooth = smooth
        self.dims = dims

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        tp = (x * y).sum(self.dims)
        fp = (x * (1 - y)).sum(self.dims)
        fn = ((1 - x) * y).sum(self.dims)
        dc = (2 * tp + self.smooth) / (2 * tp + fp + fn + self.smooth)
        return 1 - dc.mean()
