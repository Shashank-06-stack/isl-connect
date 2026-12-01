"""Automatic fine-tuning: every N hours (default 24), fine-tune the word model on the signer's own recordings,
but only when new recordings were added since the last run. It waits while a camera stream is open so live
recognition is never slowed down, and uses the same job as the "Fine-tune words" button (the training script
backs up the previous model before replacing it). Settings and history persist in a JSON file."""
from __future__ import annotations

import hashlib
import json
import threading
import time
import traceback

from ml import data_store
from ml.paths import BACKEND_DIR

from . import model_registry, training_jobs

STATE_FILE = BACKEND_DIR / "data" / "auto_finetune.json"
CHECK_EVERY_S = 120  # how often the scheduler wakes up (also the retry delay when the camera is in use)
DEFAULTS = {"enabled": True, "interval_hours": 24.0, "last_run": None, "last_fingerprint": None,
            "last_result": None, "last_checked": None, "next_reason": None}

_lock = threading.Lock()
_active_streams = 0
_thread: threading.Thread | None = None
_stop = threading.Event()


# ------------------------------------------------------------------ state
def _load() -> dict:
    try:
        return {**DEFAULTS, **json.loads(STATE_FILE.read_text(encoding="utf-8"))}
    except Exception:
        return dict(DEFAULTS)


def _save(st: dict):
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(st, indent=1), encoding="utf-8")


def _own_recordings() -> list[dict]:
    return [m for m in data_store.list_samples("word") + data_store.list_samples("background")
            if not str(m.get("source", "")).startswith("import:")]


def _fingerprint(recs: list[dict]) -> str:
    return hashlib.sha1("|".join(sorted(m["id"] for m in recs)).encode()).hexdigest()


# ------------------------------------------------------------------ camera streams
def stream_opened():
    global _active_streams
    with _lock:
        _active_streams += 1


def stream_closed():
    global _active_streams
    with _lock:
        _active_streams = max(0, _active_streams - 1)


# ------------------------------------------------------------------ public API
def status() -> dict:
    st = _load()
    recs = _own_recordings()
    new = _fingerprint(recs) != st["last_fingerprint"]
    nxt = None
    if st["enabled"]:
        nxt = max((st["last_run"] or 0) + st["interval_hours"] * 3600, time.time())
    return {**st, "own_recordings": len(recs), "new_since_last_run": new, "next_run": nxt,
            "camera_streams": _active_streams}


def configure(enabled: bool | None = None, interval_hours: float | None = None) -> dict:
    st = _load()
    if enabled is not None:
        st["enabled"] = bool(enabled)
    if interval_hours is not None:
        st["interval_hours"] = float(min(max(interval_hours, 0.1), 720.0))  # at least 6 minutes
    _save(st)
    return status()


def check(force: bool = False) -> str:
    """Start an automatic fine-tune if it is due. Returns a short reason (also stored in the state).
    force=True ignores the schedule and the "no new recordings" rule (used by "Run now")."""
    st = _load()
    now = time.time()
    st["last_checked"] = now
    recs = _own_recordings()
    fp = _fingerprint(recs)
    if not st["enabled"] and not force:
        reason = "disabled"
    elif not recs:
        reason = "no own recordings yet"
    elif fp == st["last_fingerprint"] and not force:
        reason = "no new recordings since the last fine-tune"
    elif not force and st["last_run"] and now - st["last_run"] < st["interval_hours"] * 3600:
        reason = "not due yet"
    elif _active_streams > 0 and not force:
        reason = "camera in use: will retry when it is closed"
    elif training_jobs.status().get("state") == "running":
        reason = "another training job is running"
    elif not model_registry.status().get("torch") or not model_registry.status()["isolated"]["exists"]:
        reason = "no trained word model to fine-tune"
    else:
        try:
            training_jobs.start("finetune", "lstm", 15)
            st["last_run"] = now
            st["last_fingerprint"] = fp
            st["last_result"] = {"started_at": now, "recordings": len(recs), "state": "running",
                                 "automatic": not force}
            reason = "started"
            threading.Thread(target=_watch_result, daemon=True).start()
        except Exception as exc:
            reason = f"could not start: {exc}"
    st["next_reason"] = reason
    _save(st)
    return reason


def _watch_result():
    """Record how the run ended, including the accuracy on held-out own takes."""
    while training_jobs.status().get("state") == "running":
        time.sleep(5)
    job = training_jobs.status()
    msgs = []
    for line in job.get("log", []):
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if ev.get("event") == "info" and "held-out takes" in ev.get("message", ""):
            msgs.append(ev["message"])
    st = _load()
    if st.get("last_result"):
        st["last_result"].update(state=job.get("state"), finished_at=time.time(), messages=msgs,
                                 error=job.get("error"))
        _save(st)


def _loop():
    _stop.wait(120)  # let the server finish starting up
    while not _stop.is_set():
        try:
            check()
        except Exception:
            traceback.print_exc()
        _stop.wait(CHECK_EVERY_S)


def start_scheduler():
    global _thread
    if _thread is None or not _thread.is_alive():
        _stop.clear()
        _thread = threading.Thread(target=_loop, name="auto-finetune", daemon=True)
        _thread.start()


def stop_scheduler():
    _stop.set()
