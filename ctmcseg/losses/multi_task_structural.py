"""
Multi-Task Structural Loss (MTS-Loss)

Five-task composite loss for mine surface crack segmentation:
main (BCE+Dice) + edge + skeleton + soft-clDice connectivity.
"""
from __future__ import annotations

from collections.abc import Mapping
import math

import torch
from torch.nn import Module
from torch.nn import functional as F

from .auto_structural_target import AutoStructuralTargetExtractor
from .bce_dice import BCEDiceLoss
from .skeleton_recall import SkeletonRecallLoss
from .soft_skel_connectivity import SoftSkeletonConnectivityConstraint
from .tversky_loss import TverskyLoss


class MultiTaskStructuralLoss(Module):
    """
    Multi-Task Structural Loss (MTS-Loss).

    Main loss: BCE + Dice.
    Auxiliary losses: Edge BCE+Dice, Skeleton BCE+Dice, Soft-clDice connectivity constraint.
    """
    def __init__(
        self,
        bce_ratio: float = 0.1667,
        dice_ratio: float = 0.8333,
        edge_ratio: float = 0.2,
        skeleton_ratio: float = 0.2,
        cldice_ratio: float = 0.1,
        skeleton_recall_ratio: float = 0.0,
        tversky_ratio: float = 0.0,
        tversky_alpha: float = 0.3,
        tversky_beta: float = 0.7,
        edge_width: int = 3,
        skeleton_iter: int = 8,
        hard_skeleton_target: bool = True,
        dynamic_weighting: dict | None = None,
    ) -> None:
        super().__init__()
        self.main_loss = BCEDiceLoss(bce_ratio=bce_ratio, dice_ratio=dice_ratio)
        self.aux_loss = BCEDiceLoss(bce_ratio=0.5, dice_ratio=0.5)
        self.target_builder = AutoStructuralTargetExtractor(
            edge_width=edge_width,
            skeleton_iter=skeleton_iter,
            hard_skeleton=hard_skeleton_target,
        )
        self.cldice = SoftSkeletonConnectivityConstraint(skeleton_iter=skeleton_iter)
        self.skeleton_recall = SkeletonRecallLoss()
        self.tversky = TverskyLoss(alpha=tversky_alpha, beta=tversky_beta, from_logits=True)
        self.edge_ratio = float(edge_ratio)
        self.skeleton_ratio = float(skeleton_ratio)
        self.cldice_ratio = float(cldice_ratio)
        self.skeleton_recall_ratio = float(skeleton_recall_ratio)
        self.tversky_ratio = float(tversky_ratio)
        self.dynamic_weighting = dict(dynamic_weighting or {})
        self.register_buffer("structural_factor", torch.tensor(1.0), persistent=True)

    def set_epoch(self, epoch: int, total_epochs: int) -> None:
        """Ramp structural supervision in, then optionally decay it late in training."""
        if not bool(self.dynamic_weighting.get("enabled", False)):
            self.structural_factor.fill_(1.0)
            return
        warmup = max(int(self.dynamic_weighting.get("warmup_epochs", 0)), 0)
        ramp = max(int(self.dynamic_weighting.get("ramp_epochs", 1)), 1)
        if epoch <= warmup:
            factor = 0.0
        else:
            factor = min((epoch - warmup) / ramp, 1.0)

        decay_start = int(self.dynamic_weighting.get("decay_start_epoch", 0))
        min_factor = min(max(float(self.dynamic_weighting.get("min_factor", 1.0)), 0.0), 1.0)
        if decay_start > 0 and epoch > decay_start and total_epochs > decay_start:
            progress = min((epoch - decay_start) / max(total_epochs - decay_start, 1), 1.0)
            cosine = 0.5 * (1.0 + math.cos(progress * math.pi))
            factor *= min_factor + (1.0 - min_factor) * cosine
        self.structural_factor.fill_(factor)

    def _main(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss = self.main_loss(logits, target)
        if self.tversky_ratio:
            loss = loss + self.tversky_ratio * self.tversky(logits, target)
        return loss

    def forward(self, y_pred: torch.Tensor | Mapping[str, torch.Tensor], y_true: torch.Tensor) -> torch.Tensor:
        if not isinstance(y_pred, Mapping):
            logits = y_pred
            targets = self.target_builder(y_true, logits)
            factor = self.structural_factor.to(device=logits.device, dtype=logits.dtype)
            loss = self._main(logits, targets["mask"])
            loss = loss + factor * self.cldice_ratio * self.cldice(logits.sigmoid(), targets["mask"])
            loss = loss + factor * self.skeleton_recall_ratio * self.skeleton_recall(
                logits.sigmoid(), targets["skeleton"]
            )
            return loss

        logits = y_pred.get("logits")
        if not isinstance(logits, torch.Tensor):
            raise KeyError("Model outputs must include 'logits'.")

        targets = self.target_builder(y_true, logits)

        loss = self._main(logits, targets["mask"])
        factor = self.structural_factor.to(device=logits.device, dtype=logits.dtype)

        loss = loss + factor * self.cldice_ratio * self.cldice(logits.sigmoid(), targets["mask"])
        loss = loss + factor * self.skeleton_recall_ratio * self.skeleton_recall(
            logits.sigmoid(), targets["skeleton"]
        )

        edge_logits = y_pred.get("edge_logits")
        if isinstance(edge_logits, torch.Tensor):
            loss = loss + factor * self.edge_ratio * self.aux_loss(edge_logits, targets["edge"])

        skeleton_logits = y_pred.get("skeleton_logits")
        if isinstance(skeleton_logits, torch.Tensor):
            loss = loss + factor * self.skeleton_ratio * self.aux_loss(skeleton_logits, targets["skeleton"])

        return loss
