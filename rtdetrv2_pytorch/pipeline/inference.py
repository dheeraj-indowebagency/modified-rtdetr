"""Auto-adjusting inference for trained pipeline runs.

Given a finished (or in-progress) run, this rebuilds the exact model that was
trained — its ``num_classes`` and architecture come straight from the run's
generated config — loads a checkpoint, and returns detections whose integer
labels are mapped back to the human class names stored with the run. Nothing
about the number of classes needs to be specified by hand: it adapts to whatever
the model was trained on.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .paths import PACKAGE_ROOT, RUNS_DIR
from .trainer import RunInfo, manager

# Make the repo's ``src`` package importable (mirrors tools/train.py).
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

# Palette for rendering (cycled by class index).
_PALETTE = [
    "#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4",
    "#46f0f0", "#f032e6", "#bcf60c", "#fabebe", "#008080",
    "#e6beff", "#9a6324", "#800000", "#aaffc3", "#808000",
    "#000075", "#ff4500", "#2e8b57", "#1e90ff", "#ff1493",
]


@dataclass
class Detection:
    label: int
    class_name: str
    score: float
    box: List[float]  # [x1, y1, x2, y2] in original image coordinates

    def to_dict(self) -> Dict:
        return {
            "label": self.label,
            "class_name": self.class_name,
            "score": self.score,
            "box": self.box,
        }


class _LoadedModel:
    """A checkpoint loaded into a deploy-mode model + its class names."""

    def __init__(self, model, classes: List[str], image_size: int, device: str):
        self.model = model
        self.classes = classes
        self.image_size = image_size
        self.device = device

    def class_name(self, label: int) -> str:
        if 0 <= label < len(self.classes):
            return self.classes[label]
        return f"class_{label}"


def _resolve_checkpoint(run_id: str, checkpoint: Optional[str]) -> Path:
    out_dir = RUNS_DIR / run_id / "output"
    if checkpoint:
        path = out_dir / checkpoint
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint '{checkpoint}' not found for run {run_id}.")
        return path
    # Prefer best.pth, then last.pth, then the most recent numbered checkpoint.
    for name in ("best.pth", "last.pth"):
        cand = out_dir / name
        if cand.is_file():
            return cand
    numbered = sorted(out_dir.glob("checkpoint*.pth"))
    if numbered:
        return numbered[-1]
    raise FileNotFoundError(f"No checkpoint available for run {run_id}.")


class InferenceEngine:
    """Loads and caches trained models for prediction."""

    def __init__(self) -> None:
        self._cache: Dict[Tuple[str, str, str], _LoadedModel] = {}

    def load(
        self,
        run_id: str,
        checkpoint: Optional[str] = None,
        device: str = "cpu",
    ) -> _LoadedModel:
        import torch
        import torch.nn as nn

        from src.core import YAMLConfig  # noqa: E402  (needs sys.path setup)

        info: Optional[RunInfo] = manager.get_run(run_id)
        if info is None:
            raise ValueError(f"Unknown run '{run_id}'.")

        ckpt_path = _resolve_checkpoint(run_id, checkpoint)
        cache_key = (run_id, ckpt_path.name, device)
        if cache_key in self._cache:
            return self._cache[cache_key]

        config_path = RUNS_DIR / run_id / "config.yml"
        cfg = YAMLConfig(str(config_path), resume=str(ckpt_path))

        checkpoint_data = torch.load(str(ckpt_path), map_location="cpu")
        if "ema" in checkpoint_data:
            state = checkpoint_data["ema"]["module"]
        elif "model" in checkpoint_data:
            state = checkpoint_data["model"]
        else:
            state = checkpoint_data
        cfg.model.load_state_dict(state)

        deploy_model = cfg.model.deploy()
        postprocessor = cfg.postprocessor.deploy()

        class _DeployWrapper(nn.Module):
            def __init__(self, model, post):
                super().__init__()
                self.model = model
                self.postprocessor = post

            def forward(self, images, orig_sizes):
                return self.postprocessor(self.model(images), orig_sizes)

        wrapper = _DeployWrapper(deploy_model, postprocessor).to(device).eval()

        image_size = int(info.params.get("image_size", 640))
        loaded = _LoadedModel(wrapper, info.classes, image_size, device)
        self._cache[cache_key] = loaded
        return loaded

    def invalidate(self, run_id: Optional[str] = None) -> None:
        if run_id is None:
            self._cache.clear()
        else:
            for key in [k for k in self._cache if k[0] == run_id]:
                self._cache.pop(key, None)

    def predict(
        self,
        run_id: str,
        image_path: str,
        threshold: float = 0.5,
        checkpoint: Optional[str] = None,
        device: str = "cpu",
    ) -> List[Detection]:
        import torch
        import torchvision.transforms as T
        from PIL import Image

        loaded = self.load(run_id, checkpoint, device)
        im = Image.open(image_path).convert("RGB")
        w, h = im.size
        orig_size = torch.tensor([w, h])[None].to(device)

        transform = T.Compose(
            [T.Resize((loaded.image_size, loaded.image_size)), T.ToTensor()]
        )
        data = transform(im)[None].to(device)

        with torch.no_grad():
            labels, boxes, scores = loaded.model(data, orig_size)

        labels = labels[0].cpu().tolist()
        boxes = boxes[0].cpu().tolist()
        scores = scores[0].cpu().tolist()

        detections: List[Detection] = []
        for label, box, score in zip(labels, boxes, scores):
            if score < threshold:
                continue
            detections.append(
                Detection(
                    label=int(label),
                    class_name=loaded.class_name(int(label)),
                    score=float(score),
                    box=[float(v) for v in box],
                )
            )
        detections.sort(key=lambda d: d.score, reverse=True)
        return detections

    def render(
        self,
        image_path: str,
        detections: List[Detection],
        out_path: str,
    ) -> str:
        from PIL import Image, ImageDraw, ImageFont

        im = Image.open(image_path).convert("RGB")
        draw = ImageDraw.Draw(im)
        try:
            font = ImageFont.load_default()
        except Exception:  # pragma: no cover - font is best-effort
            font = None

        for det in detections:
            color = _PALETTE[det.label % len(_PALETTE)]
            x1, y1, x2, y2 = det.box
            draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
            caption = f"{det.class_name} {det.score:.2f}"
            ty = max(0, y1 - 12)
            draw.text((x1 + 2, ty), caption, fill=color, font=font)

        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        im.save(out_path)
        return out_path


# Module-level singleton used by the API.
engine = InferenceEngine()
