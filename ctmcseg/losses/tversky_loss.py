from __future__ import annotations

import torch
from torch import nn


class TverskyLoss(nn.Module):
    """Recall-aware region loss; beta > alpha penalizes missed crack pixels more."""

    def __init__(
        self,
        alpha: float = 0.3,
        beta: float = 0.7,
        smooth: float = 1.0,
        from_logits: bool = True,
    ) -> None:
        super().__init__()
        if alpha < 0.0 or beta < 0.0:
            raise ValueError("Tversky alpha and beta must be non-negative.")
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.smooth = float(smooth)
        self.from_logits = bool(from_logits)

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probability = prediction.sigmoid() if self.from_logits else prediction
        probability = probability.float().clamp(0.0, 1.0)
        target = target.float()
        dims = tuple(range(2, probability.dim()))
        true_positive = (probability * target).sum(dims)
        false_positive = (probability * (1.0 - target)).sum(dims)
        false_negative = ((1.0 - probability) * target).sum(dims)
        score = (true_positive + self.smooth) / (
            true_positive
            + self.alpha * false_positive
            + self.beta * false_negative
            + self.smooth
        )
        return 1.0 - score.mean()
