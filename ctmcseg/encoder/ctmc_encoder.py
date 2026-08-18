"""
CTM Encoder (CTM Encoder)

4-stage hierarchical encoder for mine surface crack segmentation.
Each stage: N × LAGMixBlock → OverlapAwareDEGConv → PatchMerging.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from collections.abc import Sequence
import inspect
from ..degconv import DEGConv
from ..overlap_degconv import OverlapAwareDEGConv
from ..transmixer.la_gamma_mix import LAGMixBlock
from .patch_merging import PatchMerging
from .stem import Stem
from typing import Optional, Type


class CTMCEncoder(nn.Module):
    """
    CTM Encoder (CTM Encoder).

    4-stage hierarchical encoder:
      Input → Stem → [Stage 1] → [PatchMerging] → [Stage 2] → ... → [Stage 4] → [F1, F2, F3, F4]

    Each stage:
      LAGMixBlock × depth → stage-wise DEGConv/OA-DEGConv → output

    Multi-scale outputs:
      Default F1..F4 channels: [128, 256, 384, 512]
    """
    def __init__(
        self,
        in_chans: int = 3,
        embed_dims: list[int] = None,
        depths: list[int] = None,
        progressive_stem: bool = True,
        global_ratio: float = 0.5,
        ssm_d_state: int = 16,
        ssm_ratio: float = 1.0,
        degconv_nbins: int = 180,
        degconv_cell_size: tuple[int, int] = (8, 8),
        degconv_patch_grid: tuple[int, int] = (2, 2),
        use_overlap_degconv: bool | Sequence[bool] = (True, True, True, False),
        degconv_modes: str | Sequence[str] | None = None,
        local_bottleneck_cap: int | None = 192,
        global_bottleneck_cap: int | None = 512,
        attention_sr_ratios: int | Sequence[int] = (4, 2, 1, 1),
        ffn_ratio: float = 2.0,
        block_class: Optional[Type[nn.Module]] = None,
    ) -> None:
        super().__init__()
        if embed_dims is None:
            embed_dims = [128, 256, 384, 512]
        if depths is None:
            depths = [1, 1, 1, 1]

        self.num_layers = len(depths)
        self.embed_dims = embed_dims
        self.stem = Stem(
            in_channels=in_chans,
            out_channels=embed_dims[0],
            progressive=progressive_stem,
        )
        degconv_modes_resolved = self._resolve_degconv_modes(
            degconv_modes,
            use_overlap_degconv,
            self.num_layers,
        )
        attention_sr_values = self._resolve_stage_ints(
            attention_sr_ratios,
            self.num_layers,
            "attention_sr_ratios",
        )

        self.stages = nn.ModuleList()
        self.degconvs = nn.ModuleList()
        self.downsamples = nn.ModuleList()

        for i in range(self.num_layers):
            stage_dim = embed_dims[i]
            blocks = nn.ModuleList()
            block_cls = block_class if block_class is not None else LAGMixBlock
            for _ in range(depths[i]):
                block_kwargs = dict(
                    dim=stage_dim,
                    global_ratio=global_ratio,
                    ssm_d_state=ssm_d_state,
                    ssm_ratio=ssm_ratio,
                    channel_first=True,
                    local_bottleneck_cap=local_bottleneck_cap,
                    global_bottleneck_cap=global_bottleneck_cap,
                    attention_sr_ratio=attention_sr_values[i],
                    ffn_ratio=ffn_ratio,
                )
                blocks.append(block_cls(**self._filter_block_kwargs(block_cls, block_kwargs)))
            self.stages.append(blocks)

            mode = degconv_modes_resolved[i]
            if mode == "overlap":
                self.degconvs.append(OverlapAwareDEGConv(
                    in_dim=stage_dim,
                    nbins=degconv_nbins,
                    cell_size=degconv_cell_size,
                    patch_grid=degconv_patch_grid,
                    overlap_ratio=0.25,
                ))
            elif mode == "standard":
                self.degconvs.append(DEGConv(
                    in_dim=stage_dim,
                    nbins=degconv_nbins,
                    cell_size=degconv_cell_size,
                    patch_grid=degconv_patch_grid,
                ))
            elif mode == "identity":
                self.degconvs.append(nn.Identity())
            else:
                raise ValueError(f"Unsupported DEGConv mode: {mode}")

            if i < self.num_layers - 1:
                self.downsamples.append(PatchMerging(embed_dims[i], embed_dims[i + 1]))

    @staticmethod
    def _resolve_overlap_flags(use_overlap_degconv: bool | Sequence[bool], num_layers: int) -> list[bool]:
        if isinstance(use_overlap_degconv, bool):
            return [use_overlap_degconv] * num_layers
        flags = [bool(v) for v in use_overlap_degconv]
        if len(flags) != num_layers:
            raise ValueError(f"use_overlap_degconv must have {num_layers} values when passed as a list.")
        return flags

    @classmethod
    def _resolve_degconv_modes(
        cls,
        degconv_modes: str | Sequence[str] | None,
        use_overlap_degconv: bool | Sequence[bool],
        num_layers: int,
    ) -> list[str]:
        if degconv_modes is None:
            flags = cls._resolve_overlap_flags(use_overlap_degconv, num_layers)
            return ["overlap" if flag else "standard" for flag in flags]
        if isinstance(degconv_modes, str):
            modes = [degconv_modes.lower()] * num_layers
        else:
            modes = [str(mode).strip().lower() for mode in degconv_modes]
        if len(modes) != num_layers:
            raise ValueError(f"degconv_modes must have {num_layers} values.")
        aliases = {"none": "identity", "off": "identity", "base": "standard"}
        modes = [aliases.get(mode, mode) for mode in modes]
        valid = {"overlap", "standard", "identity"}
        if any(mode not in valid for mode in modes):
            raise ValueError(f"degconv_modes values must be one of {sorted(valid)}.")
        return modes

    @staticmethod
    def _resolve_stage_ints(value: int | Sequence[int], num_layers: int, name: str) -> list[int]:
        if isinstance(value, int):
            return [max(int(value), 1)] * num_layers
        values = [max(int(v), 1) for v in value]
        if len(values) != num_layers:
            raise ValueError(f"{name} must have {num_layers} values.")
        return values

    @staticmethod
    def _filter_block_kwargs(block_cls: Type[nn.Module], kwargs: dict) -> dict:
        signature = inspect.signature(block_cls.__init__)
        if any(param.kind == inspect.Parameter.VAR_KEYWORD for param in signature.parameters.values()):
            return kwargs
        return {key: val for key, val in kwargs.items() if key in signature.parameters}

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = self.stem(x)
        outs = []
        for i in range(self.num_layers):
            for block in self.stages[i]:
                x = block(x)
            x = self.degconvs[i](x)
            outs.append(x)
            if i < self.num_layers - 1:
                x = self.downsamples[i](x)
        return outs
