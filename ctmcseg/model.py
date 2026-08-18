from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn

from .decoder.bfpt_decoder import BidirectionalFPNPANTerrainDecoder
from .encoder.ctmc_encoder import CTMCEncoder


class CTMCSeg(nn.Module):
    """CNN-Transformer-Mamba model for mine-surface crack segmentation."""
    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 1,
        embed_dims: Sequence[int] = (128, 256, 384, 512),
        depths: Sequence[int] = (1, 1, 1, 1),
        progressive_stem: bool = True,
        global_ratio: float = 0.5,
        decoder_dim: int = 64,
        degconv_nbins: int = 180,
        degconv_cell_size: tuple[int, int] = (8, 8),
        degconv_patch_grid: tuple[int, int] = (2, 2),
        use_overlap_degconv: bool | Sequence[bool] = (True, True, True, False),
        degconv_modes: str | Sequence[str] | None = None,
        local_bottleneck_cap: int | None = 192,
        global_bottleneck_cap: int | None = 512,
        attention_sr_ratios: int | Sequence[int] = (4, 2, 1, 1),
        ffn_ratio: float = 2.0,
        texture_kernel_size: int = 7,
        use_aux_heads: bool = True,
        full_resolution_fusion: bool = False,
        ssm_ratio: float = 1.0,
    ) -> None:
        super().__init__()

        embed_dims = tuple(int(dim) for dim in embed_dims)
        depths = tuple(int(depth) for depth in depths)
        if len(embed_dims) != 4 or len(depths) != 4:
            raise ValueError("CTMCSeg requires four encoder dimensions and four depths.")
        if any(dim < 16 for dim in embed_dims):
            raise ValueError("Every encoder dimension must be at least 16.")
        if any(depth < 1 for depth in depths):
            raise ValueError("Every encoder depth must be positive.")
        if in_channels < 1 or num_classes < 1:
            raise ValueError("in_channels and num_classes must be positive.")
        if not 0.0 < global_ratio < 1.0:
            raise ValueError("global_ratio must be strictly between 0 and 1.")
        self.in_channels = int(in_channels)

        if degconv_modes is None and isinstance(use_overlap_degconv, (list, tuple)):
            if [bool(v) for v in use_overlap_degconv] == [True, True, True, False]:
                degconv_modes = ("overlap", "overlap", "overlap", "identity")

        self.encoder = CTMCEncoder(
            in_chans=in_channels,
            embed_dims=embed_dims,
            depths=depths,
            progressive_stem=progressive_stem,
            global_ratio=global_ratio,
            ssm_ratio=ssm_ratio,
            degconv_nbins=degconv_nbins,
            degconv_cell_size=degconv_cell_size,
            degconv_patch_grid=degconv_patch_grid,
            use_overlap_degconv=use_overlap_degconv,
            degconv_modes=degconv_modes,
            local_bottleneck_cap=local_bottleneck_cap,
            global_bottleneck_cap=global_bottleneck_cap,
            attention_sr_ratios=attention_sr_ratios,
            ffn_ratio=ffn_ratio,
        )

        self.decoder = BidirectionalFPNPANTerrainDecoder(
            embed_dims=embed_dims,
            decoder_dim=decoder_dim,
            num_classes=num_classes,
            texture_kernel_size=texture_kernel_size,
            use_aux_heads=use_aux_heads,
            full_resolution_fusion=full_resolution_fusion,
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return main logits, a texture map, and training-only auxiliary logits."""
        if x.ndim != 4:
            raise ValueError("Expected input shaped (batch, channels, height, width).")
        _, channels, height, width = x.shape
        if channels != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} input channels, received {channels}.")
        if min(height, width) < 32:
            raise ValueError("Input height and width must each be at least 32 pixels.")

        features = self.encoder(x)

        return self.decoder(features, out_size=(height, width))

CTMSegmentor = CTMCSeg


__all__ = ["CTMCSeg", "CTMSegmentor"]
