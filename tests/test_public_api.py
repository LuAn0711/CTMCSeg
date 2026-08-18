from __future__ import annotations

import torch

import ctmcseg
from ctmcseg.mamba.vmamba import available_backends


def test_public_api_and_aliases() -> None:
    assert ctmcseg.CTMSegmentor is ctmcseg.CTMCSeg
    assert ctmcseg.MineMixerCSeg is ctmcseg.CTMCSeg
    assert ctmcseg.__version__ == "0.1.0"
    assert "torch" in available_backends()


def test_bce_dice_accepts_mapping_output() -> None:
    criterion = ctmcseg.BCEDiceLoss()
    logits = torch.zeros(2, 1, 8, 8, requires_grad=True)
    target = torch.zeros(2, 8, 8)
    loss = criterion({"logits": logits}, target)
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None


def test_structural_loss_accepts_auxiliary_outputs() -> None:
    criterion = ctmcseg.MultiTaskStructuralLoss(skeleton_iter=2)
    outputs = {
        "logits": torch.randn(1, 1, 16, 16, requires_grad=True),
        "edge_logits": torch.randn(1, 1, 16, 16, requires_grad=True),
        "skeleton_logits": torch.randn(1, 1, 16, 16, requires_grad=True),
    }
    target = torch.randint(0, 2, (1, 1, 16, 16), dtype=torch.float32)
    loss = criterion(outputs, target)
    assert torch.isfinite(loss)
    loss.backward()
    assert outputs["logits"].grad is not None
