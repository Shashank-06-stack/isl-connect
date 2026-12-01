from __future__ import annotations

import platform
import time

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile, Depends, Request
from pydantic import BaseModel, Field

from ml import data_store
from ml.features import RAW_DIM
from nlp import registry as nlp_registry

from ..security import require_admin
from ..services import auto_finetune, model_registry, sign_library, training_jobs
from ..vision import landmarks as vision

router = APIRouter(prefix="/api")
STARTED = time.time()


# ------------------------------------------------------------------ status
@router.get("/health")
def health():
    return {"ok": True, "uptime_s": round(time.time() - STARTED, 1)}


@router.get("/whoami")
def whoami(request: Request):
    from ..security import has_admin, is_local, request_headers

    host = request.client.host if request.client else None
    h = request_headers(request)
    from ..tunnel import current_url

    try:
        from ..tls import local_ipv4

        lan = [f"https://{ip}:{request.url.port or 8443}" for ip in local_ipv4()] if request.url.scheme == "https" else []
    except Exception:
        lan = []
    public = current_url()
    return {"local": is_local(host, h), "admin": has_admin(host, dict(request.cookies), h),
            "public_url": public, "lan_urls": lan}


@router.get("/status")
def status():
    models = model_registry.status()
    lib = sign_library.catalogue()
    return {
        "backend": {"ok": True, "python": platform.python_version(), "uptime_s": round(time.time() - STARTED, 1)},
        "mediapipe": {"available": vision.MEDIAPIPE_ERROR is None, "version": vision.mediapipe_version(),
                      "error": vision.MEDIAPIPE_ERROR},
        "models": models,
        "model_message": None if models["any_loaded"] else
        "Recognition model not trained yet. Please collect data and train the model.",
        "nlp": nlp_registry.status(),
        "signs": {"counts": lib["counts"], "error": lib["error"], "asset_dir": lib["asset_dir"]},
        "dataset": data_store.summary(),
        "training": {k: v for k, v in training_jobs.status().items() if k in ("state", "task", "epoch", "epochs", "error")},
    }


@router.post("/models/reload", dependencies=[Depends(require_admin)])
def reload_models():
    return model_registry.reload()


# ------------------------------------------------------------------ dataset
class SampleIn(BaseModel):
    label: str
    category: str = "word"
    fps: float = 15.0
    signer: str = ""
    aspect: float | None = None  # camera frame height / width
    frames: list[list[float]] = Field(..., description=f"(T, {RAW_DIM}) raw landmark frames")


@router.get("/dataset/summary")
def dataset_summary():
    return data_store.summary()


@router.get("/dataset/samples")
def dataset_samples(category: str | None = None, label: str | None = None, limit: int = 200):
    items = data_store.list_samples(category, label)
    return {"total": len(items), "samples": [{k: v for k, v in m.items() if k != "path"} for m in items[:limit]]}


@router.get("/dataset/samples/{sample_id}")
def dataset_sample(sample_id: str):
    try:
        raw, meta = data_store.load_sample(sample_id)
    except KeyError:
        raise HTTPException(404, "sample not found")
    anim = sign_library.skeletal_from_raw(raw, meta["label"], meta.get("fps", 15), "dataset preview",
                                          aspect=data_store.sample_aspect(meta, raw))
    return {"meta": {k: v for k, v in meta.items() if k != "path"}, "animation": anim}


@router.post("/dataset/samples")
def dataset_add(sample: SampleIn):
    arr = np.asarray(sample.frames, dtype=np.float32)
    try:
        meta = data_store.save_sample(arr, sample.label, sample.category, sample.fps, sample.signer,
                                      aspect=sample.aspect)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    personal = model_registry.refresh_personal() if sample.category == "word" else None
    return {"sample": meta, "summary": data_store.summary(), "personal_samples": personal}


@router.delete("/dataset/samples/{sample_id}", dependencies=[Depends(require_admin)])
def dataset_delete(sample_id: str):
    if not data_store.delete_sample(sample_id):
        raise HTTPException(404, "sample not found")
    model_registry.refresh_personal()
    return {"deleted": sample_id, "summary": data_store.summary()}


# ------------------------------------------------------------------ nlp
class GlossIn(BaseModel):
    glosses: list[str]


class TextIn(BaseModel):
    text: str = Field(..., max_length=2000)
    spell_missing: bool = False  # fingerspell signs that have no animation (clearly marked as spelled)


@router.post("/nlp/gloss-to-text")
def gloss_to_text(body: GlossIn):
    try:
        return nlp_registry.gloss_to_text().translate(body.glosses).to_dict()
    except Exception as exc:
        raise HTTPException(500, f"NLP provider error: {exc}")


@router.post("/nlp/text-to-gloss")
def text_to_gloss(body: TextIn):
    if not body.text.strip():
        raise HTTPException(400, "text is empty")
    try:
        result = nlp_registry.text_to_gloss().translate(body.text).to_dict()
    except Exception as exc:
        raise HTTPException(500, f"NLP provider error: {exc}")
    playlist = sign_library.resolve(result["glosses"])
    if body.spell_missing:
        playlist = sign_library.spell_missing(playlist)
    return {"translation": result, "playlist": playlist,
            "missing": [p["gloss"] for p in playlist if p["status"] != "available"]}


@router.post("/nlp/reload", dependencies=[Depends(require_admin)])
def nlp_reload():
    nlp_registry.load(force=True)
    return nlp_registry.status()


# ------------------------------------------------------------------ sign library
@router.get("/signs")
def signs():
    return sign_library.catalogue()


@router.post("/signs/resolve")
def signs_resolve(body: GlossIn):
    return {"playlist": sign_library.resolve([{"gloss": g, "kind": "sign"} for g in body.glosses])}


@router.post("/signs/upload", dependencies=[Depends(require_admin)])
async def signs_upload(gloss: str = Form(...), asset_type: str = Form(...), verified: bool = Form(False),
                       description: str = Form(""), source: str = Form(""), author: str = Form(""),
                       file: UploadFile = File(...)):
    content = await file.read()
    if len(content) > 60 * 1024 * 1024:
        raise HTTPException(413, "file too large (max 60 MB)")
    try:
        return sign_library.add_asset(gloss, asset_type, file.filename or "", content, verified=verified,
                                      description=description, source=source, author=author)
    except (ValueError, UnicodeDecodeError) as exc:
        raise HTTPException(400, str(exc))


class FromSampleIn(BaseModel):
    sample_id: str
    gloss: str | None = None
    description: str = ""


@router.post("/signs/from-sample", dependencies=[Depends(require_admin)])
def signs_from_sample(body: FromSampleIn):
    """Turn a recorded landmark sample into a skeletal animation asset (unverified until reviewed)."""
    import json

    try:
        raw, meta = data_store.load_sample(body.sample_id)
    except KeyError:
        raise HTTPException(404, "sample not found")
    gloss = (body.gloss or meta["label"]).upper()
    doc = sign_library.skeletal_from_raw(raw, gloss, meta.get("fps", 15), f"dataset sample {meta['id']}",
                                         aspect=data_store.sample_aspect(meta, raw))
    return sign_library.add_asset(gloss, "skeletal", f"{gloss}.json", json.dumps(doc).encode(), verified=False,
                                  description=body.description or f"Captured from dataset sample {meta['id']}",
                                  source="captured-landmarks", author=meta.get("signer", ""))


class VerifyIn(BaseModel):
    verified: bool


@router.post("/signs/{gloss}/verify", dependencies=[Depends(require_admin)])
def signs_verify(gloss: str, body: VerifyIn):
    r = sign_library.set_verified(gloss, body.verified)
    if not r:
        raise HTTPException(404, "sign not in manifest")
    return r


@router.delete("/signs/{gloss}", dependencies=[Depends(require_admin)])
def signs_delete(gloss: str, delete_file: bool = False):
    if not sign_library.remove(gloss, delete_file):
        raise HTTPException(404, "sign not in manifest")
    return {"deleted": gloss}


# ------------------------------------------------------------------ training
class TrainIn(BaseModel):
    task: str = "isolated"  # isolated | ctc | alphabet | finetune | finetune_alphabet (quick update with own recordings)
    arch: str = "lstm"
    epochs: int = Field(60, ge=1, le=500)
    categories: str | None = "word,background"
    synthetic: int | None = 1500


@router.post("/training/start", dependencies=[Depends(require_admin)])
def training_start(body: TrainIn):
    if body.task not in ("isolated", "ctc", "alphabet", "finetune", "finetune_alphabet") or body.arch not in ("lstm", "gru", "transformer"):
        raise HTTPException(400, "invalid task or architecture")
    if not model_registry.status()["torch"]:
        raise HTTPException(400, "PyTorch is not installed on the backend")
    try:
        return training_jobs.start(body.task, body.arch, body.epochs, body.categories, body.synthetic)
    except RuntimeError as exc:
        raise HTTPException(409, str(exc))


@router.get("/training/status")
def training_status():
    return training_jobs.status()


@router.post("/training/stop", dependencies=[Depends(require_admin)])
def training_stop():
    return training_jobs.stop()


class AutoFinetuneIn(BaseModel):
    enabled: bool | None = None
    interval_hours: float | None = Field(None, ge=0.1, le=720)
    run_now: bool = False


@router.get("/training/auto")
def training_auto():
    return auto_finetune.status()


@router.post("/training/auto", dependencies=[Depends(require_admin)])
def training_auto_set(body: AutoFinetuneIn):
    auto_finetune.configure(body.enabled, body.interval_hours)
    if body.run_now:
        auto_finetune.check(force=True)
    return auto_finetune.status()
