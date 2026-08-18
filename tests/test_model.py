from __future__ import annotations

import torch

from ctmcseg import CTMCSeg


def test_small_cpu_forward() -> None:
    model = CTMCSeg(
        embed_dims=(16, 32, 64, 128),
        decoder_dim=16,
        degconv_nbins=18,
        degconv_cell_size=(2, 2),
        local_bottleneck_cap=32,
        global_bottleneck_cap=64,
        use_aux_heads=False,
    ).eval()
    image = torch.randn(1, 3, 64, 64)
    with torch.inference_mode():
        output = model(image)
    assert output["logits"].shape == (1, 1, 64, 64)
    assert output["texture_keep"].shape == (1, 1, 16, 16)
