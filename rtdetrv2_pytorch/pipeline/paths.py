"""Filesystem layout for the RT-DETRv2 training pipeline.

All persistent artifacts (registered datasets, generated configs, training runs,
checkpoints, logs and metrics) live under a single workspace directory so the
whole pipeline state is self-contained and easy to back up or relocate.
"""

import os
from pathlib import Path

# Root of the rtdetrv2_pytorch package (…/RT-DETR/rtdetrv2_pytorch).
PACKAGE_ROOT = Path(__file__).resolve().parents[1]

# The workspace can be relocated with the RTDETR_PIPELINE_HOME env var; by
# default it lives inside the package so relative config includes keep working.
WORKSPACE = Path(
    os.environ.get("RTDETR_PIPELINE_HOME", PACKAGE_ROOT / "pipeline_workspace")
).resolve()

# Registered datasets: normalized annotations + metadata.
DATASETS_DIR = WORKSPACE / "datasets"
# One sub-directory per training run (config, checkpoints, logs, metrics).
RUNS_DIR = WORKSPACE / "runs"

# Existing model config files shipped with the repo, used as includes.
CONFIGS_DIR = PACKAGE_ROOT / "configs"

# tools/train.py entry point used to launch training as a subprocess.
TRAIN_SCRIPT = PACKAGE_ROOT / "tools" / "train.py"


def ensure_workspace() -> None:
    """Create the workspace directory tree if it does not yet exist."""
    for path in (WORKSPACE, DATASETS_DIR, RUNS_DIR):
        path.mkdir(parents=True, exist_ok=True)
