"""ISL Connect backend - FastAPI application.

Run from the backend folder:
    python run.py            (or)   uvicorn app.main:app --reload --port 8000
"""
from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from contextlib import asynccontextmanager  # noqa: E402

from fastapi import FastAPI  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from ml.paths import FRONTEND_DIST, SIGN_ASSETS_DIR  # noqa: E402
from nlp import registry as nlp_registry  # noqa: E402

from .api import rest, stream  # noqa: E402
from .services import auto_finetune, model_registry  # noqa: E402


@asynccontextmanager
async def lifespan(_app: FastAPI):
    model_registry.reload()
    nlp_registry.load()
    st = model_registry.status()
    print(f"[ISL Connect] torch={st['torch']}  isolated={st['isolated']['loaded']}  ctc={st['ctc']['loaded']}")
    if not st["any_loaded"]:
        print("[ISL Connect] Recognition model not trained yet. Please collect data and train the model.")
    auto_finetune.start_scheduler()
    yield
    auto_finetune.stop_scheduler()


app = FastAPI(title="ISL Connect API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"], allow_headers=["*"],
)
app.include_router(rest.router)
app.include_router(stream.router)

SIGN_ASSETS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/assets/signs", StaticFiles(directory=str(SIGN_ASSETS_DIR)), name="signs")

# Serve the built React app (frontend/dist) when present, with SPA fallback.
if FRONTEND_DIST.is_dir():
    if (FRONTEND_DIST / "static").is_dir():
        app.mount("/static", StaticFiles(directory=str(FRONTEND_DIST / "static")), name="frontend-static")

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa(full_path: str):
        candidate = FRONTEND_DIST / full_path
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(FRONTEND_DIST / "index.html")
