"""ISL Connect backend - FastAPI application.

Run from the backend folder:
    python run.py            (or)   uvicorn app.main:app --reload --port 8000
"""
from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from contextlib import asynccontextmanager  # noqa: E402

from fastapi import FastAPI, Request  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from ml.paths import FRONTEND_DIST, SIGN_ASSETS_DIR  # noqa: E402
from nlp import registry as nlp_registry  # noqa: E402

from . import security  # noqa: E402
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
app.add_middleware(security.AccessMiddleware)  # other computers need the access code (see app/security.py)


@app.get("/login", include_in_schema=False)
def login_form(next: str = "/"):
    return HTMLResponse(security.login_page(next_path=next))


@app.post("/login", include_in_schema=False)
async def login_submit(request: Request):
    host = security.client_id(request.client.host if request.client else None, security.request_headers(request))
    form = security.parse_form(await request.body())
    nxt = form.get("next") or "/"
    if security.too_many_failures(host):
        return HTMLResponse(security.login_page("Too many attempts. Try again in 10 minutes.", nxt), status_code=429)
    access, admin, error = security.tokens_for(form.get("code", ""), form.get("admin", ""))
    if error:
        security.record_failure(host)
        return HTMLResponse(security.login_page(error, nxt), status_code=401)
    resp = RedirectResponse(nxt if nxt.startswith("/") and not nxt.startswith("//") else "/", status_code=303)
    https = request.url.scheme == "https" or request.headers.get("x-forwarded-proto") == "https"
    opts = dict(max_age=30 * 24 * 3600, httponly=True, samesite="lax", secure=https)
    resp.set_cookie(security.ACCESS_COOKIE, access, **opts)
    if admin:
        resp.set_cookie(security.ADMIN_COOKIE, admin, **opts)
    else:
        resp.delete_cookie(security.ADMIN_COOKIE)
    return resp


@app.get("/logout", include_in_schema=False)
def logout():
    resp = RedirectResponse("/login", status_code=303)
    resp.delete_cookie(security.ACCESS_COOKIE)
    resp.delete_cookie(security.ADMIN_COOKIE)
    return resp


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
