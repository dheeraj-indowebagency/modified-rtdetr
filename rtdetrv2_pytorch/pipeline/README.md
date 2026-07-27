# RT-DETRv2 Training & Inference Pipeline

A professional, reusable pipeline layered on top of the official **RT-DETRv2
(PyTorch)** code. Configure classes and every training hyperparameter from a web
UI, add COCO datasets in a standard way, watch training live, start/stop/resume
runs, and run inference that **auto-adapts to whatever the model was trained on**
— no hand-writing a YAML for every new dataset.

It does **not** fork the model: it drives the repo's own `tools/train.py`,
config system and solver, so results stay identical to upstream training.

## What you get

| Capability | How |
|---|---|
| Standard dataset intake (COCO) | Register train/val image folders + annotation JSONs. Classes auto-detected; category IDs normalized to contiguous 0-based labels (fixes the classic RT-DETR custom-training bug). |
| No manual YAML | One parametric template generates each run's config from a model variant + your hyperparameters. |
| Configure classes & hyperparameters in UI | Epochs, batch size, LR, image size, workers, seed, AMP, EMA, checkpoint frequency, optional COCO-pretrained transfer learning. |
| Live training view | Per-epoch loss / mAP / mAP@50 chart + streaming log + TensorBoard. |
| Start / stop / resume | Runs launch as managed processes; resume continues exactly from `last.pth` (epoch, optimizer, EMA, scaler all restored). |
| Auto-adjusting inference | Pick a run; the model rebuilds itself for that run's `num_classes` and labels detections with the real class names, regardless of class count. |

## Install

```bash
cd rtdetrv2_pytorch
pip install -r requirements.txt          # core RT-DETRv2 deps
pip install -r pipeline/requirements.txt # web app deps (fastapi, uvicorn, ...)
```

## Run the web app

```bash
cd rtdetrv2_pytorch
python -m pipeline.app          # serves http://0.0.0.0:8080
# or: uvicorn pipeline.app:app --host 0.0.0.0 --port 8080
```

Open the dashboard and use the tabs:

1. **Datasets** — register a COCO dataset (train/val image folders + annotation
   JSONs). Classes and counts are detected automatically.
2. **Train** — pick a dataset + model variant, set hyperparameters, and
   *Create & start*.
3. **Monitor** — pick a run to watch loss/mAP live, tail the log, and
   start/stop/resume.
4. **Inference** — pick a run + checkpoint, upload an image, get detections
   drawn with class names.

## Headless / scripting (CLI)

```bash
# register a dataset (COCO format)
python -m pipeline.cli dataset add --name lp \
    --train-img /data/lp/train/images --train-ann /data/lp/train/ann.json \
    --val-img   /data/lp/val/images   --val-ann   /data/lp/val/ann.json

python -m pipeline.cli dataset list

# create + start a training run
python -m pipeline.cli train --dataset lp --variant rtdetrv2_r18vd \
    --epochs 120 --batch-size 16 --lr 0.0001 --image-size 640 \
    --pretrained https://github.com/lyuwenyu/storage/releases/download/v0.1/rtdetrv2_r18vd_120e_coco.pth \
    --start

python -m pipeline.cli runs
python -m pipeline.cli stop   <run_id>
python -m pipeline.cli resume <run_id>

# inference (auto num_classes / class names from the run)
python -m pipeline.cli predict --run <run_id> --image test.jpg --out result.jpg
```

## Model variants

`rtdetrv2_r18vd`, `rtdetrv2_r34vd`, `rtdetrv2_r50vd_m`, `rtdetrv2_r50vd`,
`rtdetrv2_r101vd` — each maps to the corresponding upstream config.

## Transfer learning

Set a COCO-pretrained checkpoint (URL or path) to fine-tune instead of training
from scratch. The classification head (which depends on `num_classes`) is skipped
automatically; everything that matches is loaded — so a new dataset with a
different number of classes converges far faster.

## Dataset format

Standard **COCO detection**: an images folder and a COCO annotation JSON with
`images`, `annotations`, `categories`. Train and val must share the same
categories. On registration the pipeline writes normalized copies (contiguous
0-based category IDs) and stores the ordered class-name list; your original files
are never modified.

## Where things live

Everything is under a single workspace (default `pipeline_workspace/`, override
with `RTDETR_PIPELINE_HOME`):

```
pipeline_workspace/
  datasets/<slug>/   dataset.json, train.json, val.json (normalized)
  runs/<run_id>/     config.yml, run.json, train.log, output/ (checkpoints, log.txt), tb/
  uploads/ results/  inference inputs / rendered outputs
```

## Try it without any data

A synthetic COCO dataset generator is included for smoke tests / demos:

```bash
python -m pipeline._make_synth_dataset /tmp/synth --num-train 12 --num-val 4
python -m pipeline.cli dataset add --name synth \
    --train-img /tmp/synth/train/images --train-ann /tmp/synth/train/annotations.json \
    --val-img   /tmp/synth/val/images   --val-ann   /tmp/synth/val/annotations.json
python -m pipeline.cli train --dataset synth --epochs 2 --batch-size 2 \
    --image-size 320 --num-workers 0 --start
```
```
