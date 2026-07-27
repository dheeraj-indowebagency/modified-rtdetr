"""Dataset registry for the RT-DETRv2 training pipeline.

A "registered dataset" is a COCO-format detection dataset (train + val image
folders and their annotation JSON files) that has been normalized into a
canonical form the pipeline can train on without any manual YAML editing:

* Category IDs are remapped to a contiguous, 0-based label space
  (``0 .. num_classes-1``). This is required by RT-DETR: the model emits labels
  in this space and the COCO evaluator compares them directly against the ground
  truth, so non-contiguous / 1-based COCO IDs otherwise cause silent mAP=0 or
  out-of-range label crashes.
* The ordered list of class names is persisted so that both training
  (``num_classes``) and inference (label -> name) adapt automatically to the
  dataset, however many classes it has.

Everything is stored under ``pipeline_workspace/datasets/<slug>/``.
"""

from __future__ import annotations

import json
import re
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from .paths import DATASETS_DIR, ensure_workspace

DATASET_META_FILE = "dataset.json"


@dataclass
class DatasetInfo:
    """Metadata describing a registered dataset."""

    slug: str
    name: str
    classes: List[str]
    num_classes: int
    train_img_folder: str
    train_ann_file: str
    val_img_folder: str
    val_ann_file: str
    num_train_images: int
    num_val_images: int
    num_train_annotations: int
    description: str = ""
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> Dict:
        return asdict(self)


def slugify(name: str) -> str:
    """Convert a human dataset name into a filesystem-safe slug."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", name.strip().lower()).strip("-")
    return slug or "dataset"


def _load_coco(ann_file: Path) -> Dict:
    if not ann_file.is_file():
        raise FileNotFoundError(f"Annotation file not found: {ann_file}")
    with ann_file.open() as f:
        data = json.load(f)
    for key in ("images", "annotations", "categories"):
        if key not in data:
            raise ValueError(
                f"{ann_file} is not a valid COCO detection file (missing '{key}')."
            )
    return data


def _build_category_mapping(categories: List[Dict]) -> tuple[Dict[int, int], List[str]]:
    """Map original category ids -> contiguous 0-based labels.

    Categories are ordered by their original id so the label space is
    deterministic. Returns (old_id -> new_label, ordered class names).
    """
    ordered = sorted(categories, key=lambda c: c["id"])
    old_to_new: Dict[int, int] = {}
    class_names: List[str] = []
    for new_label, cat in enumerate(ordered):
        old_to_new[cat["id"]] = new_label
        class_names.append(str(cat.get("name", f"class_{new_label}")))
    return old_to_new, class_names


def _normalize_split(
    data: Dict,
    old_to_new: Dict[int, int],
    class_names: List[str],
    out_file: Path,
) -> int:
    """Rewrite a COCO split with remapped, contiguous category ids.

    Returns the number of annotations kept.
    """
    new_categories = [
        {"id": label, "name": name} for label, name in enumerate(class_names)
    ]
    kept_annotations = []
    for ann in data["annotations"]:
        cat_id = ann["category_id"]
        if cat_id not in old_to_new:
            raise ValueError(
                f"Annotation references category id {cat_id} which is not present "
                f"in the training categories. Train and val splits must share the "
                f"same category definitions."
            )
        new_ann = dict(ann)
        new_ann["category_id"] = old_to_new[cat_id]
        kept_annotations.append(new_ann)

    normalized = {
        "images": data["images"],
        "annotations": kept_annotations,
        "categories": new_categories,
    }
    # Preserve optional top-level info blocks if present.
    for optional in ("info", "licenses"):
        if optional in data:
            normalized[optional] = data[optional]

    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w") as f:
        json.dump(normalized, f)
    return len(kept_annotations)


def register_dataset(
    name: str,
    train_img_folder: str,
    train_ann_file: str,
    val_img_folder: str,
    val_ann_file: str,
    description: str = "",
    overwrite: bool = False,
) -> DatasetInfo:
    """Register (and normalize) a COCO dataset for training.

    Class names and count are auto-detected from the training annotations; no
    manual configuration is required.
    """
    ensure_workspace()

    train_images = Path(train_img_folder).expanduser().resolve()
    val_images = Path(val_img_folder).expanduser().resolve()
    train_ann = Path(train_ann_file).expanduser().resolve()
    val_ann = Path(val_ann_file).expanduser().resolve()

    if not train_images.is_dir():
        raise FileNotFoundError(f"Train image folder not found: {train_images}")
    if not val_images.is_dir():
        raise FileNotFoundError(f"Val image folder not found: {val_images}")

    train_data = _load_coco(train_ann)
    val_data = _load_coco(val_ann)

    old_to_new, class_names = _build_category_mapping(train_data["categories"])
    if not class_names:
        raise ValueError("Dataset has no categories defined.")

    slug = slugify(name)
    ds_dir = DATASETS_DIR / slug
    if ds_dir.exists():
        if not overwrite:
            raise FileExistsError(
                f"A dataset with slug '{slug}' already exists. Use overwrite=True "
                f"or pick a different name."
            )
        shutil.rmtree(ds_dir)
    ds_dir.mkdir(parents=True)

    norm_train_ann = ds_dir / "train.json"
    norm_val_ann = ds_dir / "val.json"
    num_train_ann = _normalize_split(train_data, old_to_new, class_names, norm_train_ann)
    _normalize_split(val_data, old_to_new, class_names, norm_val_ann)

    info = DatasetInfo(
        slug=slug,
        name=name,
        classes=class_names,
        num_classes=len(class_names),
        train_img_folder=str(train_images),
        train_ann_file=str(norm_train_ann),
        val_img_folder=str(val_images),
        val_ann_file=str(norm_val_ann),
        num_train_images=len(train_data["images"]),
        num_val_images=len(val_data["images"]),
        num_train_annotations=num_train_ann,
        description=description,
    )

    with (ds_dir / DATASET_META_FILE).open("w") as f:
        json.dump(info.to_dict(), f, indent=2)

    return info


def list_datasets() -> List[DatasetInfo]:
    """Return metadata for every registered dataset."""
    ensure_workspace()
    datasets: List[DatasetInfo] = []
    for meta_file in sorted(DATASETS_DIR.glob(f"*/{DATASET_META_FILE}")):
        try:
            with meta_file.open() as f:
                datasets.append(DatasetInfo(**json.load(f)))
        except (json.JSONDecodeError, TypeError):
            continue
    return datasets


def get_dataset(slug: str) -> Optional[DatasetInfo]:
    """Return metadata for a single dataset, or None if unknown."""
    meta_file = DATASETS_DIR / slug / DATASET_META_FILE
    if not meta_file.is_file():
        return None
    with meta_file.open() as f:
        return DatasetInfo(**json.load(f))


def delete_dataset(slug: str) -> bool:
    """Remove a registered dataset. Returns True if it existed."""
    ds_dir = DATASETS_DIR / slug
    if ds_dir.is_dir():
        shutil.rmtree(ds_dir)
        return True
    return False
