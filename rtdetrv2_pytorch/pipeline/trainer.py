"""Training-run manager: create / start / stop / resume runs as subprocesses.

Each run owns a directory under ``pipeline_workspace/runs/<run_id>/`` containing:

* ``config.yml``   - the generated training config
* ``run.json``     - run metadata + status
* ``train.log``    - captured stdout/stderr of the training process
* ``returncode``   - process exit code (written when the process ends)
* ``output/``      - checkpoints (``last.pth``, ``best.pth``, …) + ``log.txt``
* ``tb/``          - TensorBoard event files

Training is launched via the repo's ``tools/train.py`` in its own process group
so it can be stopped cleanly and keeps running independently of the API process.
Resuming simply relaunches with ``-r output/last.pth``; the solver restores the
epoch, optimizer, EMA and scaler state, continuing exactly where it stopped.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from threading import Lock
from typing import Dict, List, Optional

from . import registry
from .config_builder import (
    DEFAULT_VARIANT,
    MODEL_VARIANTS,
    TrainingParams,
    build_config,
    write_config,
)
from .paths import RUNS_DIR, TRAIN_SCRIPT, ensure_workspace

# Run lifecycle states.
STATUS_CREATED = "created"
STATUS_RUNNING = "running"
STATUS_STOPPED = "stopped"
STATUS_COMPLETED = "completed"
STATUS_FAILED = "failed"

RUN_META_FILE = "run.json"


@dataclass
class RunInfo:
    run_id: str
    name: str
    dataset_slug: str
    dataset_name: str
    variant: str
    num_classes: int
    classes: List[str]
    params: Dict
    status: str = STATUS_CREATED
    pid: Optional[int] = None
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    last_epoch: int = -1
    total_epochs: int = 0
    message: str = ""

    def to_dict(self) -> Dict:
        return asdict(self)


def _run_dir(run_id: str) -> Path:
    return RUNS_DIR / run_id


def _pid_alive(pid: Optional[int]) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except (OSError, ProcessLookupError):
        return False
    return True


class TrainingManager:
    """Singleton-style manager owning all training runs."""

    def __init__(self) -> None:
        ensure_workspace()
        self._lock = Lock()
        # In-process handles for runs we launched (best-effort; survives via
        # pid + returncode file across API restarts).
        self._procs: Dict[str, subprocess.Popen] = {}

    # ---- persistence helpers -------------------------------------------------
    def _meta_path(self, run_id: str) -> Path:
        return _run_dir(run_id) / RUN_META_FILE

    def _save(self, info: RunInfo) -> None:
        path = self._meta_path(info.run_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as f:
            json.dump(info.to_dict(), f, indent=2)

    def _load(self, run_id: str) -> Optional[RunInfo]:
        path = self._meta_path(run_id)
        if not path.is_file():
            return None
        with path.open() as f:
            return RunInfo(**json.load(f))

    # ---- run creation --------------------------------------------------------
    def create_run(
        self,
        dataset_slug: str,
        params: TrainingParams,
        variant: str = DEFAULT_VARIANT,
        name: Optional[str] = None,
    ) -> RunInfo:
        dataset = registry.get_dataset(dataset_slug)
        if dataset is None:
            raise ValueError(f"Unknown dataset '{dataset_slug}'.")
        if variant not in MODEL_VARIANTS:
            raise ValueError(f"Unknown model variant '{variant}'.")

        run_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        run_dir = _run_dir(run_id)
        run_dir.mkdir(parents=True, exist_ok=True)

        output_dir = run_dir / "output"
        summary_dir = run_dir / "tb"
        config = build_config(dataset, params, variant, output_dir, summary_dir)
        write_config(config, run_dir / "config.yml")

        info = RunInfo(
            run_id=run_id,
            name=name or f"{dataset.name} · {variant}",
            dataset_slug=dataset.slug,
            dataset_name=dataset.name,
            variant=variant,
            num_classes=dataset.num_classes,
            classes=dataset.classes,
            params=asdict(params),
            total_epochs=params.epochs,
        )
        self._save(info)
        return info

    # ---- process control -----------------------------------------------------
    def _launch(self, info: RunInfo, resume: bool) -> RunInfo:
        run_dir = _run_dir(info.run_id)
        config_path = run_dir / "config.yml"
        output_dir = run_dir / "output"
        last_ckpt = output_dir / "last.pth"
        params = info.params

        cmd = [sys.executable, str(TRAIN_SCRIPT), "-c", str(config_path)]
        if params.get("seed") is not None:
            cmd += ["--seed", str(params["seed"])]
        if params.get("use_amp", True):
            cmd += ["--use-amp"]

        if resume:
            if not last_ckpt.is_file():
                raise FileNotFoundError(
                    f"Cannot resume: no checkpoint at {last_ckpt}."
                )
            cmd += ["-r", str(last_ckpt)]
        elif params.get("pretrained_checkpoint"):
            # Transfer learning: load matching weights, skip the class head.
            cmd += ["-t", str(params["pretrained_checkpoint"])]

        # Wrap so we always capture the real exit code, even across API restarts.
        returncode_file = run_dir / "returncode"
        if returncode_file.exists():
            returncode_file.unlink()
        quoted = " ".join(_shquote(c) for c in cmd)
        wrapped = f"{quoted}; echo $? > {_shquote(str(returncode_file))}"

        env = dict(os.environ)
        env.setdefault("PYTHONUNBUFFERED", "1")

        log_path = run_dir / "train.log"
        log_f = open(log_path, "a")
        log_f.write(
            f"\n===== {'RESUME' if resume else 'START'} {time.ctime()} =====\n{quoted}\n\n"
        )
        log_f.flush()

        proc = subprocess.Popen(
            ["bash", "-c", wrapped],
            cwd=str(TRAIN_SCRIPT.parent.parent),  # rtdetrv2_pytorch root
            stdout=log_f,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,  # own process group -> clean stop
        )
        self._procs[info.run_id] = proc
        info.pid = proc.pid
        info.status = STATUS_RUNNING
        info.started_at = time.time()
        info.finished_at = None
        info.message = ""
        self._save(info)
        return info

    def start_run(self, run_id: str) -> RunInfo:
        with self._lock:
            info = self._load(run_id)
            if info is None:
                raise ValueError(f"Unknown run '{run_id}'.")
            self._refresh(info)
            if info.status == STATUS_RUNNING:
                return info
            return self._launch(info, resume=False)

    def resume_run(self, run_id: str) -> RunInfo:
        with self._lock:
            info = self._load(run_id)
            if info is None:
                raise ValueError(f"Unknown run '{run_id}'.")
            self._refresh(info)
            if info.status == STATUS_RUNNING:
                return info
            return self._launch(info, resume=True)

    def stop_run(self, run_id: str) -> RunInfo:
        with self._lock:
            info = self._load(run_id)
            if info is None:
                raise ValueError(f"Unknown run '{run_id}'.")
            if info.pid and _pid_alive(info.pid):
                try:
                    os.killpg(os.getpgid(info.pid), signal.SIGTERM)
                except (OSError, ProcessLookupError):
                    pass
                # Give it a moment, then force kill if still alive.
                for _ in range(20):
                    if not _pid_alive(info.pid):
                        break
                    time.sleep(0.25)
                if _pid_alive(info.pid):
                    try:
                        os.killpg(os.getpgid(info.pid), signal.SIGKILL)
                    except (OSError, ProcessLookupError):
                        pass
            info.status = STATUS_STOPPED
            info.finished_at = time.time()
            info.message = "Stopped by user."
            self._procs.pop(run_id, None)
            self._save(info)
            return info

    def delete_run(self, run_id: str) -> bool:
        with self._lock:
            info = self._load(run_id)
            if info is None:
                return False
            if info.pid and _pid_alive(info.pid):
                raise ValueError("Stop the run before deleting it.")
            import shutil

            shutil.rmtree(_run_dir(run_id), ignore_errors=True)
            self._procs.pop(run_id, None)
            return True

    # ---- status refresh ------------------------------------------------------
    def _refresh(self, info: RunInfo) -> RunInfo:
        """Reconcile stored status with the actual process state."""
        info.last_epoch = self._latest_epoch(info.run_id)
        if info.status != STATUS_RUNNING:
            return info

        if _pid_alive(info.pid):
            return info

        # Process is gone: determine outcome.
        info.finished_at = info.finished_at or time.time()
        returncode_file = _run_dir(info.run_id) / "returncode"
        rc: Optional[int] = None
        if returncode_file.is_file():
            try:
                rc = int(returncode_file.read_text().strip())
            except ValueError:
                rc = None

        if rc == 0:
            info.status = STATUS_COMPLETED
            info.message = "Training completed."
        elif rc is None:
            # No exit code recorded — likely killed/terminated abnormally.
            info.status = STATUS_STOPPED
            info.message = "Process ended without an exit code."
        else:
            info.status = STATUS_FAILED
            info.message = f"Training process exited with code {rc}."
        self._procs.pop(info.run_id, None)
        self._save(info)
        return info

    # ---- introspection -------------------------------------------------------
    def get_run(self, run_id: str) -> Optional[RunInfo]:
        info = self._load(run_id)
        if info is None:
            return None
        with self._lock:
            return self._refresh(info)

    def list_runs(self) -> List[RunInfo]:
        ensure_workspace()
        runs: List[RunInfo] = []
        for meta in RUNS_DIR.glob(f"*/{RUN_META_FILE}"):
            try:
                with meta.open() as f:
                    info = RunInfo(**json.load(f))
            except (json.JSONDecodeError, TypeError):
                continue
            with self._lock:
                self._refresh(info)
            runs.append(info)
        runs.sort(key=lambda r: r.created_at, reverse=True)
        return runs

    def _log_file(self, run_id: str) -> Path:
        return _run_dir(run_id) / "output" / "log.txt"

    def _latest_epoch(self, run_id: str) -> int:
        metrics = self.metrics(run_id)
        return metrics[-1]["epoch"] if metrics else -1

    def metrics(self, run_id: str) -> List[Dict]:
        """Parse per-epoch metrics from the solver's ``log.txt``."""
        log_file = self._log_file(run_id)
        if not log_file.is_file():
            return []
        out: List[Dict] = []
        with log_file.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                bbox = rec.get("test_coco_eval_bbox")
                out.append(
                    {
                        "epoch": rec.get("epoch"),
                        "train_loss": rec.get("train_loss"),
                        "lr": rec.get("train_lr"),
                        "map": bbox[0] if isinstance(bbox, list) and bbox else None,
                        "map50": bbox[1] if isinstance(bbox, list) and len(bbox) > 1 else None,
                    }
                )
        return out

    def log_tail(self, run_id: str, max_bytes: int = 16384) -> str:
        """Return the tail of the training stdout log."""
        log_path = _run_dir(run_id) / "train.log"
        if not log_path.is_file():
            return ""
        size = log_path.stat().st_size
        with log_path.open("rb") as f:
            if size > max_bytes:
                f.seek(size - max_bytes)
            data = f.read()
        return data.decode("utf-8", errors="replace")

    def checkpoints(self, run_id: str) -> List[str]:
        out_dir = _run_dir(run_id) / "output"
        if not out_dir.is_dir():
            return []
        return sorted(p.name for p in out_dir.glob("*.pth"))


def _shquote(s: str) -> str:
    import shlex

    return shlex.quote(s)


# Module-level singleton used by the API.
manager = TrainingManager()
