"""
Auto-Generated Structural Target Extractor (AGSTE)

Automatically generates edge and soft-skeleton targets from binary crack masks,
eliminating the need for manual edge/centerline annotations.
"""
from __future__ import annotations

import torch
from torch.nn import Module
from torch.nn import functional as F


class AutoStructuralTargetExtractor(Module):
    """
    Auto-Generated Structural Target Extractor (AGSTE).

    Generates edge and soft-skeleton supervision targets from binary crack masks.
    The dataset only needs to provide original crack masks — no extra annotations required.
    """
    def __init__(
        self,
        edge_width: int = 3,
        skeleton_iter: int = 8,
        hard_skeleton: bool = True,
        skeleton_threshold: float = 0.5,
    ) -> None:
        super().__init__()
        self.edge_width = int(edge_width)
        self.skeleton_iter = int(skeleton_iter)
        self.hard_skeleton = bool(hard_skeleton)
        self.skeleton_threshold = float(skeleton_threshold)

    @staticmethod
    def _binary_mask(target: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        target = target.float()
        if target.max() > 1.0:
            target = target / 255.0
        if target.dim() == 3:
            target = target.unsqueeze(1)
        if target.shape[-2:] != reference.shape[-2:]:
            target = F.interpolate(target, size=reference.shape[-2:], mode="nearest")
        return (target > 0.5).float()

    def edge_target(self, target: torch.Tensor) -> torch.Tensor:
        pad = max(self.edge_width // 2, 1)
        dilated = F.max_pool2d(target, kernel_size=self.edge_width, stride=1, padding=pad)
        eroded = 1.0 - F.max_pool2d(1.0 - target, kernel_size=self.edge_width, stride=1, padding=pad)
        return (dilated - eroded).clamp(0.0, 1.0)

    @staticmethod
    def soft_erode(x: torch.Tensor) -> torch.Tensor:
        p1 = -F.max_pool2d(-x, kernel_size=(3, 1), stride=1, padding=(1, 0))
        p2 = -F.max_pool2d(-x, kernel_size=(1, 3), stride=1, padding=(0, 1))
        return torch.minimum(p1, p2)

    @staticmethod
    def soft_dilate(x: torch.Tensor) -> torch.Tensor:
        return F.max_pool2d(x, kernel_size=3, stride=1, padding=1)

    def soft_open(self, x: torch.Tensor) -> torch.Tensor:
        return self.soft_dilate(self.soft_erode(x))

    def soft_skeleton(self, x: torch.Tensor) -> torch.Tensor:
        x = x.clamp(0.0, 1.0)
        opened = self.soft_open(x)
        skeleton = F.relu(x - opened)
        for _ in range(self.skeleton_iter):
            x = self.soft_erode(x)
            opened = self.soft_open(x)
            delta = F.relu(x - opened)
            skeleton = skeleton + F.relu(delta - skeleton * delta)
        return skeleton.clamp(0.0, 1.0)

    def forward(self, target: torch.Tensor, reference: torch.Tensor) -> dict[str, torch.Tensor]:
        mask = self._binary_mask(target, reference)
        skeleton = self.soft_skeleton(mask)
        if self.hard_skeleton:
            skeleton = (skeleton > self.skeleton_threshold).to(mask.dtype).detach()
        return {
            "mask": mask,
            "edge": self.edge_target(mask),
            "skeleton": skeleton,
        }
