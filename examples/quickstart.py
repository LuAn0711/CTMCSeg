from __future__ import annotations

import torch

from ctmcseg import CTMCSeg
from ctmcseg.mamba.vmamba import available_backends


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}; selective_scan_backends={available_backends()}")

    model = CTMCSeg(
        embed_dims=(16, 32, 64, 128),
        decoder_dim=16,
        degconv_nbins=18,
        local_bottleneck_cap=32,
        global_bottleneck_cap=64,
        use_aux_heads=False,
    ).to(device).eval()
    image = torch.randn(1, 3, 64, 64, device=device)

    with torch.inference_mode():
        outputs = model(image)
    print(f"logits={tuple(outputs['logits'].shape)}")


if __name__ == "__main__":
    main()
