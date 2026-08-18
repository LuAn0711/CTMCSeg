"""Public package interface for CTMCSeg."""

from .losses import BCEDiceLoss, MultiTaskStructuralLoss
from .model import CTMCSeg, CTMSegmentor

__version__ = "0.1.0"

__all__ = [
    "BCEDiceLoss",
    "CTMCSeg",
    "CTMSegmentor",
    "MultiTaskStructuralLoss",
    "__version__",
]
