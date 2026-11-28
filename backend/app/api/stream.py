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
from ..services import model_registry
from ..vision import landmarks as vision

router = APIRouter()


@router.websocket("/ws/stream")
async def stream(ws: WebSocket):
    await ws.accept()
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
    engine = RecognitionEngine(iso, ctc, EngineConfig(), alphabet=alpha)
    model_version = model_registry.version()
    session = {"mode": "recognize", "include_raw": False}
    await ws.send_json({"type": "ready", "engine": engine.cfg.to_dict(), "effective_mode": engine.effective_mode,
                        "models": {"isolated": bool(iso), "ctc": bool(ctc), "alphabet": bool(alpha)}})

    def process(data: bytes):
        lm = extractor.process_jpeg(data)
        if lm is None:
            return {"type": "error", "message": "could not decode frame"}
        out = {"type": "frame", "landmarks": lm.to_overlay(),
               "hands": {"left": lm.left_hand is not None, "right": lm.right_hand is not None},
               "pose": lm.pose is not None}
        if session["mode"] == "recognize":
            out.update(engine.step(lm.raw, lm.any_hand, lm.aspect))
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
        extractor.close()
