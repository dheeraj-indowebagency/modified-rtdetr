"""Generate a tiny synthetic COCO detection dataset for smoke-testing.

Creates colored shapes on a blank canvas with matching COCO boxes, so the whole
pipeline (register -> train a couple of epochs on CPU -> infer) can be exercised
without downloading anything. Not for real training.

    python -m pipeline._make_synth_dataset /tmp/synth --num-train 12 --num-val 4
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw

# Non-contiguous, 1-based category ids on purpose, to exercise normalization.
CATEGORIES = [
    {"id": 1, "name": "red_square"},
    {"id": 5, "name": "green_circle"},
    {"id": 9, "name": "blue_triangle"},
]


def _draw_shape(draw: ImageDraw.ImageDraw, kind: str, x: int, y: int, s: int) -> None:
    if kind == "red_square":
        draw.rectangle([x, y, x + s, y + s], fill=(220, 40, 40))
    elif kind == "green_circle":
        draw.ellipse([x, y, x + s, y + s], fill=(40, 200, 90))
    else:
        draw.polygon([(x + s // 2, y), (x, y + s), (x + s, y + s)], fill=(60, 90, 230))


def build(out_dir: Path, split: str, num_images: int, size: int, seed: int) -> None:
    rng = random.Random(seed)
    img_dir = out_dir / split / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    images, annotations = [], []
    ann_id = 1
    for img_id in range(1, num_images + 1):
        im = Image.new("RGB", (size, size), (20, 20, 30))
        draw = ImageDraw.Draw(im)
        n_obj = rng.randint(1, 3)
        for _ in range(n_obj):
            cat = rng.choice(CATEGORIES)
            s = rng.randint(size // 6, size // 3)
            x = rng.randint(0, size - s - 1)
            y = rng.randint(0, size - s - 1)
            _draw_shape(draw, cat["name"], x, y, s)
            annotations.append({
                "id": ann_id, "image_id": img_id, "category_id": cat["id"],
                "bbox": [x, y, s, s], "area": s * s, "iscrowd": 0,
            })
            ann_id += 1
        fname = f"{split}_{img_id:04d}.jpg"
        im.save(img_dir / fname)
        images.append({"id": img_id, "file_name": fname, "width": size, "height": size})

    ann = {"images": images, "annotations": annotations, "categories": CATEGORIES}
    with (out_dir / split / "annotations.json").open("w") as f:
        json.dump(ann, f)
    print(f"{split}: {len(images)} images, {len(annotations)} annotations -> {img_dir}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out_dir")
    p.add_argument("--num-train", type=int, default=12)
    p.add_argument("--num-val", type=int, default=4)
    p.add_argument("--size", type=int, default=320)
    args = p.parse_args()
    out = Path(args.out_dir)
    build(out, "train", args.num_train, args.size, seed=1)
    build(out, "val", args.num_val, args.size, seed=2)
    print("done:", out)


if __name__ == "__main__":
    main()
