# CTMCSeg

CTMCSeg is a PyTorch model for binary mine-surface crack segmentation. It
combines convolutional local modeling, Transformer global attention, a
two-dimensional selective state-space path, overlap-aware directional edge
gating, and a bidirectional FPN-PAN terrain decoder.

> **Release scope:** this repository currently contains the model architecture,
> structural losses, reference configuration, and package tests. Dataset
> preparation, the experiment-specific training/evaluation pipeline,
> pretrained weights, and paper results are not included in this code-only
> release. Consequently, this release should not yet be treated as a complete
> result-reproduction package.

## Highlights

- **Layer-adaptive Gamma mixing** balances local and global representations at
  each encoder stage.
- **Overlap-aware DEGConv** uses overlapping directional windows to reduce
  block-boundary artifacts around thin cracks.
- **Terrain-aware bidirectional decoder** combines texture suppression,
  top-down semantic propagation, and peak-preserving bottom-up fusion.
- **Structural supervision** provides automatically generated edge and
  skeleton targets, soft-clDice connectivity, skeleton recall, and Tversky
  terms.
- **Installable package** exposes stable imports while retaining aliases used
  by the original research scripts.

## Repository layout

```text
.
├── ctmcseg/              # Installable model and loss package
│   ├── decoder/
│   ├── encoder/
│   ├── losses/
│   ├── mamba/
│   └── transmixer/
├── configs/ctmcseg.yaml  # Reference architecture/loss configuration
├── docs/architecture.md  # Detailed method description
├── examples/quickstart.py
├── tests/
└── pyproject.toml
```

## Requirements

- Python 3.10 or newer
- PyTorch 2.1 or newer
- For practical full-model training/inference: Linux, an NVIDIA GPU, a
  CUDA-enabled PyTorch build, and a selective-scan CUDA extension

The repository includes a differentiable PyTorch selective-scan reference
backend. It makes CPU imports, unit tests, and small debugging runs possible,
but its sequential recurrence is too slow for normal training.

## Installation

Create an isolated environment and install the PyTorch build appropriate for
your CPU or CUDA platform first. Then install CTMCSeg:

```bash
cd CTMCSeg
python -m pip install -e .
```

For accelerated CUDA execution, install the official Mamba package after
PyTorch. Its upstream installation currently requires `--no-build-isolation`:

```bash
python -m pip install mamba-ssm --no-build-isolation
```

The model automatically prefers `selective_scan_cuda_oflex`, then the
`mamba-ssm` selective-scan extension, and otherwise uses the reference PyTorch
backend.

## Quick start

```python
import torch

from ctmcseg import CTMCSeg

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CTMCSeg().to(device).eval()
image = torch.randn(1, 3, 256, 256, device=device)

with torch.inference_mode():
    outputs = model(image)
    probability = outputs["logits"].sigmoid()

print(probability.shape)  # (1, 1, 256, 256)
```

In training mode, with auxiliary heads enabled, the returned mapping contains:

| Key | Meaning |
| --- | --- |
| `logits` | Main segmentation logits at input resolution |
| `edge_logits` | Boundary auxiliary logits |
| `skeleton_logits` | Centerline auxiliary logits |
| `texture_keep` | Shallow texture-suppression keep map |

In evaluation mode, `edge_logits` and `skeleton_logits` are omitted. Apply
`sigmoid` only when probabilities are required; training losses expect logits.

The former research-code names remain valid aliases:

```python
from ctmcseg import CTMSegmentor, MineMixerCSeg
```

## Structural loss

```python
from ctmcseg import MultiTaskStructuralLoss

criterion = MultiTaskStructuralLoss(
    edge_ratio=0.2,
    skeleton_ratio=0.2,
    cldice_ratio=0.1,
)

model.train()
outputs = model(image)
loss = criterion(outputs, binary_mask)
```

Masks may be shaped `(B, H, W)` or `(B, 1, H, W)` and may use either `[0, 1]`
or `[0, 255]` values.

## Configuration

The default model and loss parameters are recorded in
[`configs/ctmcseg.yaml`](configs/ctmcseg.yaml). The YAML file is a reference
configuration; the package does not require a configuration framework.

## Validation

Install the development extra and run the tests:

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

GitHub Actions checks package installation, Python compilation, and CPU tests
on supported Python versions. CUDA kernel correctness and paper-level
reproducibility require a separate GPU environment and are not asserted by
the lightweight CI job.

## Data and checkpoints

Datasets, model checkpoints, experiment outputs, and credentials are excluded
from version control. If weights are published later, release them as GitHub
Release assets or through a model/data archive, and document their checksum,
license, training configuration, and expected metrics.

Never load an untrusted PyTorch checkpoint. Prefer state-dict-only files and,
where supported, `torch.load(..., weights_only=True)`.

## Citation

Use the repository's **Cite this repository** control, backed by
[`CITATION.cff`](CITATION.cff). Replace the contributor entity and add the
paper DOI or final bibliographic record before the first public release if a
paper citation is available.

## License and attribution

CTMCSeg is released under the [MIT License](LICENSE). Adapted VMamba operators
retain their MIT attribution in [NOTICE](NOTICE).

## Contributing and security

See [CONTRIBUTING.md](CONTRIBUTING.md) for the development workflow. Please
report security concerns according to [SECURITY.md](SECURITY.md), not in a
public issue. Repository owners should complete the
[public-release checklist](RELEASE_CHECKLIST.md) before changing visibility.
