"""
BFPT解码器
Bidirectional FPN-PAN Terrain Decoder (BFPT-Decoder)

Unified bidirectional FPN+PAN decoder for mine surface crack segmentation.
Integrates terrain texture suppression, multi-scale fusion, and structural auxiliary heads.
"""
from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .bi_ms_fusion import BidirectionalMultiScaleFusionBlock
from .conv_gn_act import ConvGNAct
from .deep_context_gate import DeepContextChannelGate
from .terrain_texture_suppression import TerrainTextureSuppressionBranch


class BidirectionalFPNPANTerrainDecoder(nn.Module):
    """
    Bidirectional FPN-PAN Terrain Decoder (BFPT-Decoder).

    Input: [F1, F2, F3, F4] from encoder.
    Output: dict with 'logits', 'texture_keep', and optionally 'edge_logits', 'skeleton_logits'.

    Pipeline:
      1. Project encoder features to decoder_dim=64
      2. Terrain texture suppression on shallowest features (x1)
      3. FPN top-down (deep→shallow) with bilinear upsampling
      4. PAN bottom-up (shallow→deep) with MaxPool downsampling
      5. All 4 levels aligned to H/4, concatenated, fused
      6. Deep context channel-gating modulation
      7. Lightweight full-resolution detail refinement + segmentation head
      8. Auxiliary edge/skeleton heads (training only)
    """
    def __init__(
        self,
        embed_dims: Sequence[int],
        decoder_dim: int = 64,
        num_classes: int = 1,
        texture_kernel_size: int = 7,
        use_aux_heads: bool = True,
        use_texture_suppression: bool = True,
        use_context_gate: bool = True,
        full_resolution_fusion: bool = False,
    ) -> None:
        super().__init__()
        self.decoder_dim = int(decoder_dim)
        self.use_aux_heads = bool(use_aux_heads)
        self.use_texture_suppression = bool(use_texture_suppression)
        self.use_context_gate = bool(use_context_gate)
        self.full_resolution_fusion = bool(full_resolution_fusion)


        self.proj = nn.ModuleList(
            [ConvGNAct(int(dim), self.decoder_dim, kernel_size=1, padding=0) for dim in embed_dims]
        )

        self.texture_branch = TerrainTextureSuppressionBranch(
            channels=self.decoder_dim,
            kernel_size=texture_kernel_size,
        ) if self.use_texture_suppression else None

        self.td3 = BidirectionalMultiScaleFusionBlock(self.decoder_dim * 2, self.decoder_dim)
        self.td2 = BidirectionalMultiScaleFusionBlock(self.decoder_dim * 2, self.decoder_dim)
        self.td1 = BidirectionalMultiScaleFusionBlock(self.decoder_dim * 2, self.decoder_dim)


        self.pan2 = BidirectionalMultiScaleFusionBlock(self.decoder_dim * 2, self.decoder_dim)
        self.pan3 = BidirectionalMultiScaleFusionBlock(self.decoder_dim * 2, self.decoder_dim)
        self.pan4 = BidirectionalMultiScaleFusionBlock(self.decoder_dim * 2, self.decoder_dim)

        self.out_fuse = BidirectionalMultiScaleFusionBlock(self.decoder_dim * 4, self.decoder_dim)
        self.context_gate = DeepContextChannelGate(self.decoder_dim) if self.use_context_gate else None

        if not self.full_resolution_fusion:
            self.detail_refine = nn.Sequential(
                ConvGNAct(
                    self.decoder_dim,
                    self.decoder_dim,
                    kernel_size=3,
                    groups=self.decoder_dim,
                ),
                ConvGNAct(
                    self.decoder_dim,
                    self.decoder_dim,
                    kernel_size=1,
                    padding=0,
                    act=False,
                ),
            )
            self.detail_scale = nn.Parameter(torch.ones(self.decoder_dim))
            self.detail_scale._no_weight_decay = True
        else:
            self.detail_refine = None
            self.register_parameter("detail_scale", None)

        self.seg_head = nn.Conv2d(self.decoder_dim, num_classes, kernel_size=1)

        if self.use_aux_heads:
            hidden = max(self.decoder_dim // 2, 8)
            self.edge_head = nn.Sequential(
                ConvGNAct(self.decoder_dim, hidden, kernel_size=3),
                nn.Conv2d(hidden, num_classes, kernel_size=1),
            )
            self.skeleton_head = nn.Sequential(
                ConvGNAct(self.decoder_dim, hidden, kernel_size=3),
                nn.Conv2d(hidden, num_classes, kernel_size=1),
            )

    @staticmethod
    def _upsample_like(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        """Bilinear upsampling to reference size (FPN)."""
        return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)

    @staticmethod
    def _downsample_like(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        """MaxPool downsampling to reference size (PAN), preserving high-frequency crack peaks."""
        tgt_h, tgt_w = ref.shape[-2:]
        return F.adaptive_max_pool2d(x, output_size=(tgt_h, tgt_w))

    def forward(
        self,
        inputs: Sequence[torch.Tensor],
        out_size: tuple[int, int] | None = None,
    ) -> dict[str, torch.Tensor]:
        x1, x2, x3, x4 = [proj(x) for proj, x in zip(self.proj, inputs)]
        _, _, h1, w1 = x1.shape

        if self.texture_branch is not None:
            x1, texture_keep = self.texture_branch(x1)
        else:
            texture_keep = x1.new_ones(x1.shape[0], 1, h1, w1)

        p4 = x4
        p3 = self.td3(torch.cat([x3, self._upsample_like(p4, x3)], dim=1))
        p2 = self.td2(torch.cat([x2, self._upsample_like(p3, x2)], dim=1))
        p1 = self.td1(torch.cat([x1, self._upsample_like(p2, x1)], dim=1))

        n2 = self.pan2(torch.cat([p2, self._downsample_like(p1, p2)], dim=1))
        n3 = self.pan3(torch.cat([p3, self._downsample_like(n2, p3)], dim=1))
        n4 = self.pan4(torch.cat([p4, self._downsample_like(n3, p4)], dim=1))

        if out_size is None:
            out_size = (h1 * 4, w1 * 4)

        fusion_size = out_size if self.full_resolution_fusion else p1.shape[-2:]
        p1_out = F.interpolate(p1, size=fusion_size, mode="bilinear", align_corners=False)
        n2_out = F.interpolate(n2, size=fusion_size, mode="bilinear", align_corners=False)
        n3_out = F.interpolate(n3, size=fusion_size, mode="bilinear", align_corners=False)
        n4_out = F.interpolate(n4, size=fusion_size, mode="bilinear", align_corners=False)

        fused = self.out_fuse(torch.cat([p1_out, n2_out, n3_out, n4_out], dim=1)) # F_H/4

        if self.context_gate is not None:
            gate = self.context_gate(n4)
            fused = fused * (2.0 * gate)

        if not self.full_resolution_fusion:
            fused = F.interpolate(fused, size=out_size, mode="bilinear", align_corners=False) # 上采样
            if self.detail_refine is not None:
                detail = self.detail_refine(fused)
                fused = fused + self.detail_scale.view(1, -1, 1, 1) * detail

        logits = self.seg_head(fused)
        outputs: dict[str, torch.Tensor] = {
            "logits": logits,
            "texture_keep": texture_keep,
        }

        if self.use_aux_heads and self.training:
            edge_logits = self.edge_head(p1)
            edge_logits = F.interpolate(edge_logits, size=out_size, mode="bilinear", align_corners=False)
            skeleton_logits = self.skeleton_head(fused)
            outputs["edge_logits"] = edge_logits
            outputs["skeleton_logits"] = skeleton_logits

        return outputs


__all__ = [
    "BidirectionalFPNPANTerrainDecoder",
]
