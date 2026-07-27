"""FastAPI backend + served dashboard for the RT-DETRv2 training pipeline.

Run with::

    python -m pipeline.app            # from the rtdetrv2_pytorch directory
    # or
    uvicorn pipeline.app:app --host 0.0.0.0 --port 8080

Exposes a JSON API for datasets, training runs and inference, and serves a
single-page dashboard from ``pipeline/static``.
"""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import registry
from .config_builder import MODEL_VARIANTS, TrainingParams
from .inference import engine
from .paths import WORKSPACE, ensure_workspace
from .trainer import manager

ensure_workspace()

STATIC_DIR = Path(__file__).resolve().parent / "static"
UPLOAD_DIR = WORKSPACE / "uploads"
RESULT_DIR = WORKSPACE / "results"
for _d in (UPLOAD_DIR, RESULT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="RT-DETRv2 Training Pipeline", version="1.0.0")


# --------------------------------------------------------------------------- #
# Request models
# --------------------------------------------------------------------------- #
class DatasetCreate(BaseModel):
    name: str
    train_img_folder: str
    train_ann_file: str
    val_img_folder: str
    val_ann_file: str
    description: str = ""
    overwrite: bool = False


class RunParams(BaseModel):
    epochs: int = 72
    batch_size: int = 16
    learning_rate: float = 0.0001
    image_size: int = 640
    num_workers: int = 4
    use_amp: bool = True
    use_ema: bool = True
    seed: int = 0
    checkpoint_freq: int = 1
    eval_freq: int = 1
    pretrained_checkpoint: Optional[str] = None


class RunCreate(BaseModel):
    dataset_slug: str
    variant: str = "rtdetrv2_r18vd"
    name: Optional[str] = None
    params: RunParams = RunParams()


# --------------------------------------------------------------------------- #
# Meta
# --------------------------------------------------------------------------- #
@app.get("/api/model-variants")
def model_variants() -> List[str]:
    return list(MODEL_VARIANTS.keys())


# --------------------------------------------------------------------------- #
# Datasets
# --------------------------------------------------------------------------- #
@app.get("/api/datasets")
def api_list_datasets():
    return [d.to_dict() for d in registry.list_datasets()]


@app.post("/api/datasets")
def api_register_dataset(body: DatasetCreate):
    try:
        info = registry.register_dataset(
            name=body.name,
            train_img_folder=body.train_img_folder,
            train_ann_file=body.train_ann_file,
            val_img_folder=body.val_img_folder,
            val_ann_file=body.val_ann_file,
            description=body.description,
            overwrite=body.overwrite,
        )
    except (FileNotFoundError, ValueError, FileExistsError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return info.to_dict()


@app.get("/api/datasets/{slug}")
def api_get_dataset(slug: str):
    info = registry.get_dataset(slug)
    if info is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    return info.to_dict()


@app.delete("/api/datasets/{slug}")
def api_delete_dataset(slug: str):
    if not registry.delete_dataset(slug):
        raise HTTPException(status_code=404, detail="Dataset not found.")
    return {"ok": True}


# --------------------------------------------------------------------------- #
# Runs
# --------------------------------------------------------------------------- #
@app.get("/api/runs")
def api_list_runs():
    return [r.to_dict() for r in manager.list_runs()]


@app.post("/api/runs")
def api_create_run(body: RunCreate):
    try:
        params = TrainingParams(**body.params.model_dump())
        params.validate()
        info = manager.create_run(
            dataset_slug=body.dataset_slug,
            params=params,
            variant=body.variant,
            name=body.name,
        )
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return info.to_dict()


@app.get("/api/runs/{run_id}")
def api_get_run(run_id: str):
    info = manager.get_run(run_id)
    if info is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    return info.to_dict()


@app.post("/api/runs/{run_id}/start")
def api_start_run(run_id: str):
    try:
        return manager.start_run(run_id).to_dict()
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/runs/{run_id}/stop")
def api_stop_run(run_id: str):
    try:
        return manager.stop_run(run_id).to_dict()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/runs/{run_id}/resume")
def api_resume_run(run_id: str):
    try:
        return manager.resume_run(run_id).to_dict()
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.delete("/api/runs/{run_id}")
def api_delete_run(run_id: str):
    try:
        ok = manager.delete_run(run_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if not ok:
        raise HTTPException(status_code=404, detail="Run not found.")
    engine.invalidate(run_id)
    return {"ok": True}


@app.get("/api/runs/{run_id}/metrics")
def api_run_metrics(run_id: str):
    if manager.get_run(run_id) is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    return {"metrics": manager.metrics(run_id)}


@app.get("/api/runs/{run_id}/log")
def api_run_log(run_id: str, max_bytes: int = 16384):
    if manager.get_run(run_id) is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    return {"log": manager.log_tail(run_id, max_bytes=max_bytes)}


@app.get("/api/runs/{run_id}/checkpoints")
def api_run_checkpoints(run_id: str):
    if manager.get_run(run_id) is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    return {"checkpoints": manager.checkpoints(run_id)}


# --------------------------------------------------------------------------- #
# Inference
# --------------------------------------------------------------------------- #
@app.post("/api/runs/{run_id}/predict")
async def api_predict(
    run_id: str,
    file: UploadFile = File(...),
    threshold: float = Form(0.5),
    checkpoint: Optional[str] = Form(None),
    device: str = Form("cpu"),
):
    if manager.get_run(run_id) is None:
        raise HTTPException(status_code=404, detail="Run not found.")

    token = uuid.uuid4().hex
    suffix = Path(file.filename or "image.jpg").suffix or ".jpg"
    upload_path = UPLOAD_DIR / f"{token}{suffix}"
    with upload_path.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        detections = engine.predict(
            run_id=run_id,
            image_path=str(upload_path),
            threshold=threshold,
            checkpoint=checkpoint or None,
            device=device,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:  # pragma: no cover - surfaced to the UI
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}")

    result_path = RESULT_DIR / f"{token}.jpg"
    engine.render(str(upload_path), detections, str(result_path))

    return JSONResponse(
        {
            "detections": [d.to_dict() for d in detections],
            "num_detections": len(detections),
            "result_image": f"/api/results/{token}.jpg",
        }
    )


@app.get("/api/results/{name}")
def api_result_image(name: str):
    path = RESULT_DIR / name
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Result not found.")
    return FileResponse(str(path))


# --------------------------------------------------------------------------- #
# Static dashboard (mounted last so /api/* wins)
# --------------------------------------------------------------------------- #
app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")


def main() -> None:
    import uvicorn

    uvicorn.run("pipeline.app:app", host="0.0.0.0", port=8080, reload=False)


if __name__ == "__main__":
    main()
