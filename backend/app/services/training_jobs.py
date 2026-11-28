"""Runs ``python -m ml.train`` as a background subprocess so training can be started from the web UI."""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from collections import deque

from ml.paths import BACKEND_DIR

from . import model_registry

_lock = threading.Lock()
_job: dict = {"state": "idle"}
_proc: subprocess.Popen | None = None


def status() -> dict:
    with _lock:
        j = dict(_job)
        if "log" in j:
            j["log"] = list(j["log"])[-80:]
        return j


def start(task: str, arch: str, epochs: int, categories: str | None = None, synthetic: int | None = None) -> dict:
    global _proc
    with _lock:
        if _job.get("state") == "running":
            raise RuntimeError("a training job is already running")
        if task == "alphabet":  # fingerspelling: hand-shape-only isolated classifier -> alphabet.pt
            cmd = [sys.executable, "-u", "-m", "ml.train", "--task", "isolated", "--categories", "alphabet",
                   "--hand-only", "--name", "alphabet", "--seq-len", "16"]
            categories = None
        elif task in ("finetune", "finetune_alphabet"):
            # quick update of the live model with the user's own recordings (+ replay of public data);
            # architecture, sequence length and features come from the checkpoint being fine-tuned
            cmd = [sys.executable, "-u", "-m", "ml.train", "--task", "isolated", "--finetune", "--json-progress"]
            cmd += (["--categories", "alphabet", "--name", "alphabet"] if task == "finetune_alphabet"
                    else ["--categories", "word,background"])
            categories = synthetic = None
        else:
            cmd = [sys.executable, "-u", "-m", "ml.train", "--task", task]
        if task not in ("finetune", "finetune_alphabet"):
            cmd += ["--arch", arch, "--epochs", str(int(epochs)), "--json-progress"]
        if categories and task == "isolated":
            cmd += ["--categories", categories]
        if synthetic is not None and task == "ctc":
            cmd += ["--synthetic", str(int(synthetic))]
        _job.clear()
        if task in ("finetune", "finetune_alphabet"):
            epochs = 15
        _job.update(state="running", task=task, arch=arch, epochs=epochs, started_at=time.time(), epoch=0,
                    history=[], log=deque(maxlen=400), result=None, error=None, command=" ".join(cmd[2:]))
        _proc = subprocess.Popen(cmd, cwd=str(BACKEND_DIR), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, bufsize=1, encoding="utf-8", errors="replace")
    threading.Thread(target=_reader, args=(_proc,), daemon=True).start()
    return status()


def stop() -> dict:
    with _lock:
        if _proc and _job.get("state") == "running":
            _proc.terminate()
            _job["state"] = "stopped"
    return status()


def _reader(proc: subprocess.Popen):
    for line in proc.stdout:
        line = line.rstrip()
        if not line:
            continue
        with _lock:
            try:
                ev = json.loads(line)
            except ValueError:
                _job["log"].append(line)
                continue
            kind = ev.get("event")
            _job["log"].append(line)
            if kind == "epoch":
                _job["epoch"] = ev["epoch"]
                _job["history"].append(ev)
            elif kind == "done":
                _job["result"] = ev
            elif kind == "error":
                _job["error"] = ev.get("message")
            elif kind == "data":
                _job["data"] = ev
    code = proc.wait()
    with _lock:
        if _job.get("state") == "running":
            _job["state"] = "finished" if code == 0 else "failed"
            if code != 0 and not _job.get("error"):
                _job["error"] = f"training exited with code {code}"
        _job["finished_at"] = time.time()
    if code == 0:
        model_registry.reload()
