"""WebSocket /ws/stream - real-time landmark extraction and continuous recognition.

Client -> server
    binary message : one JPEG-encoded webcam frame (un-mirrored)
    text  message  : JSON command
        {"type": "config", "mode": "recognize"|"collect", "include_raw": bool, "engine": {...EngineConfig fields}}
        {"type": "reset"}      clear the recogniser state / transcript

Server -> client (JSON)
    {"type": "ready", ...}
    {"type": "frame", "landmarks": {...}, "hands": {...}, "state": ..., "live": ..., "partial": [...],
     "commits": [...], "raw": [...258] (collect mode), "latency_ms": ...}
    {"type": "error", "message": ...}

The client sends the next frame only after receiving the response to the previous one,
which keeps latency bounded on slow machines.
"""
from __future__ import annotations

import asyncio
import json
import time

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from ..recognition.engine import EngineConfig, RecognitionEngine
from ..services import auto_finetune
from pathlib import Path as _Path

LIVE_LOG_DIR = _Path(__file__).resolve().parents[2] / "data" / "live_debug"
LIVE_LOG_MAX = 40


def _framing(lm) -> str:
    """How the signer is framed compared with the training videos (shoulders ~15-20% of a 4:3 frame).
    "too_close" when the shoulders span more than 30% of the frame width, "no_body" when they are not seen."""
    pose = lm.raw[:132].reshape(33, 4)
    if pose[11, 3] < 0.5 or pose[12, 3] < 0.5:
        return "no_body"
    return "too_close" if abs(pose[11, 0] - pose[12, 0]) > 0.30 else "ok"
from ..services import model_registry
from ..vision import landmarks as vision

router = APIRouter()


MAX_STREAMS = int(__import__("os").environ.get("ISL_MAX_STREAMS", "4"))  # each camera costs ~1 CPU core


@router.websocket("/ws/stream")
async def stream(ws: WebSocket):
    await ws.accept()
    if auto_finetune._active_streams >= MAX_STREAMS:
        await ws.send_json({"type": "error", "message": f"The server is busy: {MAX_STREAMS} cameras are already "
                                                        "connected. Try again in a minute."})
        await ws.close()
        return
    if vision.MEDIAPIPE_ERROR:
        await ws.send_json({"type": "error", "message": f"MediaPipe unavailable: {vision.MEDIAPIPE_ERROR}"})
        await ws.close()
        return
    try:
        extractor = await asyncio.to_thread(vision.LandmarkExtractor, 1)
    except Exception as exc:
        await ws.send_json({"type": "error", "message": f"Could not start MediaPipe: {exc}"})
        await ws.close()
        return

    iso, ctc, alpha = model_registry.models()
    auto_finetune.stream_opened()  # automatic fine-tuning waits while the camera is in use
    via_tunnel = "cf-ray" in ws.headers  # frames from this camera prove the public link works
    engine = RecognitionEngine(iso, ctc, EngineConfig(), alphabet=alpha)
    model_version = model_registry.version()
    session = {"mode": "recognize", "include_raw": False}
    await ws.send_json({"type": "ready", "engine": engine.cfg.to_dict(), "effective_mode": engine.effective_mode,
                        "models": {"isolated": bool(iso), "ctc": bool(ctc), "alphabet": bool(alpha)}})

    live_buf: list = []
    live_commits: list = []
    t_start = [None]

    def _log_live(out, lm):
        """Keep the last LIVE_LOG_MAX signed segments (landmarks + what was recognised) for diagnosis."""
        import time
        if out.get("segment_frames") or out.get("segment_ended"):
            if not live_buf:
                t_start[0] = time.time()
            live_buf.append(lm.raw)
            live_commits.extend(c["gloss"] for c in out.get("commits", []))
        if out.get("segment_ended") and len(live_buf) >= 6:
            try:
                import json as _json
                import numpy as _np
                d = LIVE_LOG_DIR
                d.mkdir(parents=True, exist_ok=True)
                name = time.strftime("%Y%m%d_%H%M%S")
                secs = max(time.time() - t_start[0], 1e-3)
                _np.save(d / f"{name}.npy", _np.stack(live_buf).astype(_np.float32))
                (d / f"{name}.json").write_text(_json.dumps({
                    "frames": len(live_buf), "seconds": round(secs, 2), "fps": round(len(live_buf) / secs, 2),
                    "aspect": lm.aspect, "mode": engine.effective_mode, "commits": live_commits}))
                old = sorted(d.glob("*.npy"))[:-LIVE_LOG_MAX]
                for f in old:
                    f.unlink(missing_ok=True)
                    f.with_suffix(".json").unlink(missing_ok=True)
            except Exception:
                pass
        if out.get("segment_ended") or not (out.get("segment_frames") or out.get("segment_ended")):
            live_buf.clear()
            live_commits.clear()

    def process(data: bytes):
        lm = extractor.process_jpeg(data)
        if lm is None:
            return {"type": "error", "message": "could not decode frame"}
        out = {"type": "frame", "landmarks": lm.to_overlay(),
               "hands": {"left": lm.left_hand is not None, "right": lm.right_hand is not None},
               "pose": lm.pose is not None, "framing": _framing(lm)}
        if session["mode"] == "recognize":
            out.update(engine.step(lm.raw, lm.any_hand, lm.aspect))
            _log_live(out, lm)
        if session["include_raw"]:
            out["raw"] = [round(float(v), 5) for v in lm.raw]
            out["aspect"] = round(lm.aspect, 5) if lm.aspect else None
        return out

    try:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if msg.get("bytes") is not None:
                if via_tunnel:
                    from .. import tunnel

                    tunnel.note_visitor()
                if model_registry.version() != model_version:  # models retrained/reloaded
                    engine.set_models(*model_registry.models())
                    model_version = model_registry.version()
                t0 = time.perf_counter()
                out = await asyncio.to_thread(process, msg["bytes"])
                out["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
                await ws.send_json(out)
            elif msg.get("text"):
                try:
                    cmd = json.loads(msg["text"])
                except ValueError:
                    continue
                if cmd.get("type") == "config":
                    if cmd.get("mode") in ("recognize", "collect"):
                        session["mode"] = cmd["mode"]
                    if "include_raw" in cmd:
                        session["include_raw"] = bool(cmd["include_raw"])
                    if isinstance(cmd.get("engine"), dict):
                        engine.cfg.update(cmd["engine"])
                    await ws.send_json({"type": "config", "engine": engine.cfg.to_dict(),
                                        "effective_mode": engine.effective_mode, **session})
                elif cmd.get("type") == "reset":
                    engine.reset()
                    await ws.send_json({"type": "reset"})
    except WebSocketDisconnect:
        pass
    except RuntimeError:
        pass  # socket closed while sending
    finally:
        auto_finetune.stream_closed()
        extractor.close()
