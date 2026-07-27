"""Command-line interface for the RT-DETRv2 pipeline (headless / scripting).

Mirrors the web UI so the pipeline can be driven from scripts or CI:

    python -m pipeline.cli dataset add   --name lp \
        --train-img /d/train/images --train-ann /d/train/ann.json \
        --val-img /d/val/images --val-ann /d/val/ann.json
    python -m pipeline.cli dataset list
    python -m pipeline.cli train --dataset lp --variant rtdetrv2_r18vd --epochs 50 --start
    python -m pipeline.cli runs
    python -m pipeline.cli stop   <run_id>
    python -m pipeline.cli resume <run_id>
    python -m pipeline.cli predict --run <run_id> --image img.jpg --out out.jpg
"""

from __future__ import annotations

import argparse
import json

from . import registry
from .config_builder import DEFAULT_VARIANT, MODEL_VARIANTS, TrainingParams
from .trainer import manager


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, default=str))


def cmd_dataset_add(a: argparse.Namespace) -> None:
    info = registry.register_dataset(
        name=a.name,
        train_img_folder=a.train_img,
        train_ann_file=a.train_ann,
        val_img_folder=a.val_img,
        val_ann_file=a.val_ann,
        description=a.description or "",
        overwrite=a.overwrite,
    )
    _print(info.to_dict())


def cmd_dataset_list(_a: argparse.Namespace) -> None:
    _print([d.to_dict() for d in registry.list_datasets()])


def cmd_train(a: argparse.Namespace) -> None:
    params = TrainingParams(
        epochs=a.epochs,
        batch_size=a.batch_size,
        learning_rate=a.lr,
        image_size=a.image_size,
        num_workers=a.num_workers,
        seed=a.seed,
        use_amp=not a.no_amp,
        use_ema=not a.no_ema,
        checkpoint_freq=a.checkpoint_freq,
        pretrained_checkpoint=a.pretrained,
    )
    info = manager.create_run(a.dataset, params, variant=a.variant, name=a.name)
    if a.start:
        info = manager.start_run(info.run_id)
    _print(info.to_dict())


def cmd_runs(_a: argparse.Namespace) -> None:
    _print([r.to_dict() for r in manager.list_runs()])


def cmd_start(a: argparse.Namespace) -> None:
    _print(manager.start_run(a.run_id).to_dict())


def cmd_stop(a: argparse.Namespace) -> None:
    _print(manager.stop_run(a.run_id).to_dict())


def cmd_resume(a: argparse.Namespace) -> None:
    _print(manager.resume_run(a.run_id).to_dict())


def cmd_predict(a: argparse.Namespace) -> None:
    from .inference import engine

    dets = engine.predict(
        run_id=a.run,
        image_path=a.image,
        threshold=a.threshold,
        checkpoint=a.checkpoint,
        device=a.device,
    )
    if a.out:
        engine.render(a.image, dets, a.out)
    _print({"num_detections": len(dets), "detections": [d.to_dict() for d in dets]})


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="pipeline")
    sub = p.add_subparsers(dest="command", required=True)

    ds = sub.add_parser("dataset", help="dataset registry")
    dsub = ds.add_subparsers(dest="ds_command", required=True)
    add = dsub.add_parser("add", help="register a COCO dataset")
    add.add_argument("--name", required=True)
    add.add_argument("--train-img", required=True)
    add.add_argument("--train-ann", required=True)
    add.add_argument("--val-img", required=True)
    add.add_argument("--val-ann", required=True)
    add.add_argument("--description", default="")
    add.add_argument("--overwrite", action="store_true")
    add.set_defaults(func=cmd_dataset_add)
    dsub.add_parser("list", help="list datasets").set_defaults(func=cmd_dataset_list)

    tr = sub.add_parser("train", help="create a training run")
    tr.add_argument("--dataset", required=True)
    tr.add_argument("--variant", default=DEFAULT_VARIANT, choices=list(MODEL_VARIANTS))
    tr.add_argument("--name", default=None)
    tr.add_argument("--epochs", type=int, default=72)
    tr.add_argument("--batch-size", type=int, default=16)
    tr.add_argument("--lr", type=float, default=0.0001)
    tr.add_argument("--image-size", type=int, default=640)
    tr.add_argument("--num-workers", type=int, default=4)
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--checkpoint-freq", type=int, default=1)
    tr.add_argument("--pretrained", default=None)
    tr.add_argument("--no-amp", action="store_true")
    tr.add_argument("--no-ema", action="store_true")
    tr.add_argument("--start", action="store_true")
    tr.set_defaults(func=cmd_train)

    sub.add_parser("runs", help="list runs").set_defaults(func=cmd_runs)
    for verb, fn in (("start", cmd_start), ("stop", cmd_stop), ("resume", cmd_resume)):
        sp = sub.add_parser(verb, help=f"{verb} a run")
        sp.add_argument("run_id")
        sp.set_defaults(func=fn)

    pr = sub.add_parser("predict", help="run inference")
    pr.add_argument("--run", required=True)
    pr.add_argument("--image", required=True)
    pr.add_argument("--out", default=None)
    pr.add_argument("--threshold", type=float, default=0.5)
    pr.add_argument("--checkpoint", default=None)
    pr.add_argument("--device", default="cpu")
    pr.set_defaults(func=cmd_predict)

    return p


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
