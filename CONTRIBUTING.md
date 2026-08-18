# Contributing

Thank you for helping improve CTMCSeg.

## Development setup

1. Create and activate a Python 3.10+ virtual environment.
2. Install a CUDA-enabled PyTorch build appropriate for your system if GPU
   execution is required.
3. Install the project and development dependencies:

   ```bash
   python -m pip install -e ".[dev]"
   ```

4. Run the test suite:

   ```bash
   python -m pytest
   ```

## Pull requests

- Keep changes focused and explain their motivation.
- Add or update tests for behavior changes.
- Document new public APIs and configuration fields.
- Do not commit datasets, checkpoints, credentials, generated caches, or
  experiment outputs.
- Preserve third-party attribution and license notices.

By contributing, you agree that your contribution is licensed under the MIT
License used by this repository.
