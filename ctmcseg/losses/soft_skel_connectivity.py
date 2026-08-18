"""
Soft Skeleton Connectivity Constraint (SSC-Constraint)


Soft skeleton-based clDice loss that encourages predicted crack structures
to form continuous linear topology.
"""
from __future__ import annotations

import torch
from torch.nn import Module

from .auto_structural_target import AutoStructuralTargetExtractor


class SoftSkeletonConnectivityConstraint(Module):
    """
    Soft Skeleton Connectivity Constraint (SSC-Constraint).

    Soft skeleton clDice loss for encouraging continuous linear crack structure
    in predictions. Penalizes fragmented/disconnected crack segments.
    """
    def __init__(self, skeleton_iter: int = 8, smooth: float = 1.0) -> None:
        super().__init__()
        self.target_builder = AutoStructuralTargetExtractor(skeleton_iter=skeleton_iter)
        self.smooth = float(smooth)

    def forward(self, pred_prob: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_skeleton = self.target_builder.soft_skeleton(pred_prob)
        target_skeleton = self.target_builder.soft_skeleton(target)
        dims = (-2, -1)

        tprec = (pred_skeleton * target).sum(dims) + self.smooth
        tprec = tprec / (pred_skeleton.sum(dims) + self.smooth)

        tsens = (target_skeleton * pred_prob).sum(dims) + self.smooth
        tsens = tsens / (target_skeleton.sum(dims) + self.smooth)

        cl_dice = (2.0 * tprec * tsens) / (tprec + tsens + 1e-8)
        return 1.0 - cl_dice.mean()
