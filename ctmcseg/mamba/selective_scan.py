from __future__ import annotations
from typing import Optional
import torch
import torch.nn as nn
from .vmamba.csms6s import selective_scan_fn

class SelectiveScan2D(nn.Module):
    def __init__(
        self,
        backend: Optional[str] = None,
        oflex: bool = True,
        delta_softplus: bool = True,
    ) -> None:
        super().__init__()
        self.backend = backend
        self.oflex = oflex
        self.delta_softplus = delta_softplus

    def forward(
        self,
        u: torch.Tensor,
        delta: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        D: Optional[torch.Tensor] = None,
        delta_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:

        return selective_scan_fn(
            u,
            delta,
            A,
            B,
            C,
            D,
            delta_bias,
            self.delta_softplus,
            self.oflex,
            backend=self.backend,
        )
