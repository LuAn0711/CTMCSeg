"""
BCE + Dice

Weighted combination of BCEWithLogitsLoss and DiceLoss.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch.nn import Module
from torch.nn import functional as F

from .dice_loss import DiceLoss


class BCEDiceLoss(Module):
    """Weighted combination of BCE and Dice loss."""
    def __init__(
        self,
        bce_ratio: float = 0.167,
        dice_ratio: float = 0.833,
        aux_ratio: float = 0.0,
        aux_weights: Mapping[str, float] | Sequence[float] | None = None,
        aux_reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.bce_fn = torch.nn.BCEWithLogitsLoss()
        self.dice_fn = DiceLoss()
        self.bce_ratio = float(bce_ratio)
        self.dice_ratio = float(dice_ratio)
        self.aux_ratio = float(aux_ratio)
        self.aux_weights = aux_weights
        self.aux_reduction = str(aux_reduction).strip().lower()
        if self.aux_ratio < 0:
            raise ValueError("aux_ratio must be non-negative.")
        if self.aux_reduction not in {"mean", "sum"}:
            raise ValueError("aux_reduction must be 'mean' or 'sum'.")

    @staticmethod
    def _extract_logits(outputs: torch.Tensor | Mapping[str, Any]) -> torch.Tensor:
        if isinstance(outputs, Mapping):
            logits = outputs.get("logits")
            if isinstance(logits, torch.Tensor):
                return logits
            lowres_logits = outputs.get("lowres_logits")
            if isinstance(lowres_logits, torch.Tensor):
                return lowres_logits
            raise KeyError("Model outputs must include 'logits' or 'lowres_logits'.")
        return outputs

    @staticmethod
    def _extract_aux_logits(outputs: torch.Tensor | Mapping[str, Any]) -> list[tuple[str, torch.Tensor]]:
        if not isinstance(outputs, Mapping):
            return []
        auxiliary = outputs.get("aux_logits")
        if isinstance(auxiliary, torch.Tensor):
            return [("0", auxiliary)]
        if isinstance(auxiliary, Mapping):
            return [
                (str(key), value)
                for key, value in auxiliary.items()
                if isinstance(value, torch.Tensor)
            ]
        if isinstance(auxiliary, Sequence) and not isinstance(auxiliary, (str, bytes)):
            return [
                (str(index), value)
                for index, value in enumerate(auxiliary)
                if isinstance(value, torch.Tensor)
            ]
        return []

    @staticmethod
    def _prepare_target(target: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        target = target.float()
        if target.max() > 1.0:
            target = target / 255.0
        if target.dim() == 3:
            target = target.unsqueeze(1)
        if target.shape[-2:] != reference.shape[-2:]:
            target = F.interpolate(target, size=reference.shape[-2:], mode="nearest")
        return target

    def _single_loss(self, logits: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        target = self._prepare_target(y_true, logits)
        bce = self.bce_fn(logits, target)
        dice = self.dice_fn(logits.sigmoid(), target)
        return self.bce_ratio * bce + self.dice_ratio * dice

    def _aux_weight(self, name: str, index: int) -> float:
        if isinstance(self.aux_weights, Mapping):
            return float(self.aux_weights.get(name, 1.0))
        if isinstance(self.aux_weights, Sequence) and not isinstance(self.aux_weights, (str, bytes)):
            return float(self.aux_weights[index]) if index < len(self.aux_weights) else 1.0
        return 1.0

    def forward(self, y_pred: torch.Tensor | Mapping[str, Any], y_true: torch.Tensor) -> torch.Tensor:
        logits = self._extract_logits(y_pred)
        loss = self._single_loss(logits, y_true)
        auxiliary = self._extract_aux_logits(y_pred)
        if self.aux_ratio <= 0 or not auxiliary:
            return loss

        weighted_losses = []
        total_weight = 0.0
        for index, (name, aux_logits) in enumerate(auxiliary):
            weight = self._aux_weight(name, index)
            if weight < 0:
                raise ValueError(f"Auxiliary loss weight for {name!r} must be non-negative.")
            if weight == 0:
                continue
            weighted_losses.append(self._single_loss(aux_logits, y_true) * weight)
            total_weight += weight
        if not weighted_losses:
            return loss

        auxiliary_loss = torch.stack(weighted_losses).sum()
        if self.aux_reduction == "mean":
            auxiliary_loss = auxiliary_loss / max(total_weight, 1e-12)
        return loss + self.aux_ratio * auxiliary_loss


class bce_dice(BCEDiceLoss):
    """Alias for BCEDiceLoss."""
    pass
