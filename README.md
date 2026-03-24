# ClinoMoE

Codebase for the ClinoMoE paper implementation.

## Environment

This project uses a pinned `requirements.txt` for reproducibility.

Install dependencies with:

```bash
pip install -r requirements.txt
```

Recommended setup:

- Python 3.10 or 3.11
- PyTorch 2.0.1
- CUDA environment matched to your local PyTorch installation

Some packages in `requirements.txt` are optional for specific preprocessing or visualization workflows. If you only need training and inference, keep the full requirements file for consistency unless you plan to maintain a separate minimal environment file.

## Repository Structure

```text
ClinoMoE/
|-- configs/        # experiment configs
|-- data/
|   `-- splits/     # predefined cross-validation splits
|-- scripts/        # example train/test shell scripts
|-- src/            # source code
|-- requirements.txt
`-- README.md
```

## Main Components

- `src/train.py`: training entrypoint
- `src/test.py`: evaluation / inference entrypoint
- `src/create_fold.py`: split generation utility
- `src/models/`: model definitions
- `src/dataset/`: dataset loading
- `src/process/`: training and testing loops
- `src/utils/`: loss functions and shared utilities

## Quick Start

Train:

```bash
python -m src.train --yaml_path configs/ClinoMoE.yaml
```

Test:

```bash
python -m src.test --config <path_to_saved_config.yaml> --info <path_to_metadata.xlsx> --wsi_dir <path_to_features> --fold_csv data/splits/<dataset_name>
```

## Notes Before Uploading

- `info/` patient metadata files are not included in this repository structure and should be added only if they are cleared for release.
- `log/` and `log_new/` are treated as generated outputs and are ignored by Git.
- `data/splits/` contains the current predefined split CSV files used by the project.
- Before running experiments, update paths in `configs/ClinoMoE.yaml` or pass them through CLI arguments to match your local dataset and feature directories.
