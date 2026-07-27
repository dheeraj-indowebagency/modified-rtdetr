"""Parametric training-config generator.

Instead of hand-writing a new YAML for every dataset, the pipeline generates a
small run config that ``__include__``-s one of the repo's proven RT-DETRv2 model
configs and overrides only the parts that change per experiment: the dataset
paths, ``num_classes`` and the training hyperparameters chosen in the UI.

This keeps the battle-tested model/backbone definitions intact while making the
whole thing fully configurable without manual YAML surgery.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import yaml

from .paths import CONFIGS_DIR
from .registry import DatasetInfo

# Supported model variants -> the base config that defines that architecture.
MODEL_VARIANTS: Dict[str, str] = {
    "rtdetrv2_r18vd": "rtdetrv2/rtdetrv2_r18vd_120e_coco.yml",
    "rtdetrv2_r34vd": "rtdetrv2/rtdetrv2_r34vd_120e_coco.yml",
    "rtdetrv2_r50vd_m": "rtdetrv2/rtdetrv2_r50vd_m_7x_coco.yml",
    "rtdetrv2_r50vd": "rtdetrv2/rtdetrv2_r50vd_6x_coco.yml",
    "rtdetrv2_r101vd": "rtdetrv2/rtdetrv2_r101vd_6x_coco.yml",
}

DEFAULT_VARIANT = "rtdetrv2_r18vd"


@dataclass
class TrainingParams:
    """User-configurable training hyperparameters."""

    epochs: int = 72
    batch_size: int = 16          # total batch size across all ranks
    learning_rate: float = 0.0001
    image_size: int = 640
    num_workers: int = 4
    use_amp: bool = True
    use_ema: bool = True
    seed: int = 0
    checkpoint_freq: int = 1
    eval_freq: int = 1
    # Optional COCO-pretrained checkpoint for transfer learning (URL or path).
    pretrained_checkpoint: Optional[str] = None

    def validate(self) -> None:
        if self.epochs < 1:
            raise ValueError("epochs must be >= 1")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be > 0")
        if self.image_size < 128 or self.image_size % 32 != 0:
            raise ValueError("image_size must be a multiple of 32 and >= 128")
        if self.num_workers < 0:
            raise ValueError("num_workers must be >= 0")


def _multiscale_sizes(image_size: int) -> List[int]:
    """Multi-scale training sizes centered on ``image_size`` (all /32)."""
    sizes = [image_size + 32 * k for k in range(-5, 9)]
    sizes = [s for s in sizes if s >= 320]
    # Bias the center size like the upstream config (repeat it a few times).
    return sorted(sizes)


def _train_transform_ops(image_size: int) -> List[Dict]:
    return [
        {"type": "RandomPhotometricDistort", "p": 0.5},
        {"type": "RandomZoomOut", "fill": 0},
        {"type": "RandomIoUCrop", "p": 0.8},
        {"type": "SanitizeBoundingBoxes", "min_size": 1},
        {"type": "RandomHorizontalFlip"},
        {"type": "Resize", "size": [image_size, image_size]},
        {"type": "SanitizeBoundingBoxes", "min_size": 1},
        {"type": "ConvertPILImage", "dtype": "float32", "scale": True},
        {"type": "ConvertBoxes", "fmt": "cxcywh", "normalize": True},
    ]


def _val_transform_ops(image_size: int) -> List[Dict]:
    return [
        {"type": "Resize", "size": [image_size, image_size]},
        {"type": "ConvertPILImage", "dtype": "float32", "scale": True},
    ]


def build_config(
    dataset: DatasetInfo,
    params: TrainingParams,
    variant: str,
    output_dir: Path,
    summary_dir: Optional[Path] = None,
) -> Dict:
    """Build the run-config dict for a dataset + params + model variant."""
    params.validate()
    if variant not in MODEL_VARIANTS:
        raise ValueError(
            f"Unknown model variant '{variant}'. "
            f"Choose one of: {', '.join(MODEL_VARIANTS)}"
        )

    base_config = (CONFIGS_DIR / MODEL_VARIANTS[variant]).resolve()
    if not base_config.is_file():
        raise FileNotFoundError(f"Base config not found: {base_config}")

    # Augmentation is disabled for the final ~10% of training (matches upstream).
    stop_epoch = max(1, int(round(params.epochs * 0.9)))

    config: Dict = {
        "__include__": [str(base_config)],
        # --- task / classes ---
        "num_classes": dataset.num_classes,
        "remap_mscoco_category": False,
        "eval_spatial_size": [params.image_size, params.image_size],
        # --- run bookkeeping ---
        "output_dir": str(output_dir),
        "epoches": params.epochs,
        "checkpoint_freq": params.checkpoint_freq,
        "use_amp": params.use_amp,
        "use_ema": params.use_ema,
        # --- data ---
        "train_dataloader": {
            "dataset": {
                "img_folder": dataset.train_img_folder,
                "ann_file": dataset.train_ann_file,
                "transforms": {
                    "ops": _train_transform_ops(params.image_size),
                    "policy": {
                        "name": "stop_epoch",
                        "epoch": stop_epoch,
                        "ops": [
                            "RandomPhotometricDistort",
                            "RandomZoomOut",
                            "RandomIoUCrop",
                        ],
                    },
                },
            },
            "collate_fn": {
                "type": "BatchImageCollateFunction",
                "scales": _multiscale_sizes(params.image_size),
                "stop_epoch": stop_epoch,
            },
            "shuffle": True,
            "total_batch_size": params.batch_size,
            "num_workers": params.num_workers,
        },
        "val_dataloader": {
            "dataset": {
                "img_folder": dataset.val_img_folder,
                "ann_file": dataset.val_ann_file,
                "transforms": {"ops": _val_transform_ops(params.image_size)},
            },
            "shuffle": False,
            "total_batch_size": max(1, params.batch_size),
            "num_workers": params.num_workers,
        },
        # --- optimization ---
        "optimizer": {"lr": params.learning_rate},
    }

    if summary_dir is not None:
        config["summary_dir"] = str(summary_dir)

    return config


def write_config(config: Dict, dest: Path) -> Path:
    """Serialize a config dict to a YAML file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w") as f:
        yaml.safe_dump(config, f, sort_keys=False, default_flow_style=False)
    return dest
