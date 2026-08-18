from __future__ import annotations

import torch
from torch import nn


class SkeletonRecallLoss(nn.Module):
    """Penalize low crack probability specifically along the ground-truth centerline."""

    def __init__(self, smooth: float = 1.0) -> None:
        super().__init__()
        self.smooth = float(smooth)

    def forward(self, pred_prob: torch.Tensor, target_skeleton: torch.Tensor) -> torch.Tensor:
        pred_prob = pred_prob.float().clamp(0.0, 1.0)
        target_skeleton = target_skeleton.float()
        dims = tuple(range(2, pred_prob.dim()))
        recall = ((pred_prob * target_skeleton).sum(dims) + self.smooth) / (
            target_skeleton.sum(dims) + self.smooth
        )
        return 1.0 - recall.mean()
