"""Access control for sharing the app on a local network.

* Requests from this computer (127.0.0.1 / ::1) are always allowed, with full admin rights.
* Other computers must enter the ACCESS CODE once on /login (stored as a cookie). They can use every
  page: recognise signs, record samples, speech to sign.
* Actions that delete data or change models (deleting recordings, training, fine-tuning settings, model
  reloads, sign library edits) also need the ADMIN CODE, entered on the same login page.

Codes are generated on first use and kept in backend/data/access.json (not committed). Change them by
editing that file or with:  python run.py --lan --new-codes
"""
from __future__ import annotations

import hashlib
import html
import json
import secrets
import time
from http.cookies import SimpleCookie
from urllib.parse import parse_qs

from fastapi import HTTPException, Request

from ml.paths import BACKEND_DIR

ACCESS_FILE = BACKEND_DIR / "data" / "access.json"
LOCAL_HOSTS = {"127.0.0.1", "::1", "localhost"}
# a tunnel (Cloudflare) or reverse proxy connects from this computer, so its requests look local;
# these headers mark a request that really came from somewhere else
PROXY_HEADERS = (b"cf-connecting-ip", b"cf-ray", b"x-forwarded-for", b"x-real-ip", b"forwarded")
_global_failures: list[float] = []
ACCESS_COOKIE, ADMIN_COOKIE = "isl_access", "isl_admin"
_ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"  # no 0/O, 1/I/L
_failures: dict[str, list[float]] = {}


# ------------------------------------------------------------------ codes
def _new_code(n: int) -> str:
    return "".join(secrets.choice(_ALPHABET) for _ in range(n))


def codes(regenerate: bool = False) -> dict:
    data = {}
    if ACCESS_FILE.exists() and not regenerate:
        try:
            data = json.loads(ACCESS_FILE.read_text(encoding="utf-8"))
        except ValueError:
            data = {}
    changed = False
    if not data.get("access_code"):
        data["access_code"], changed = _new_code(6), True
    if not data.get("admin_code"):
        data["admin_code"], changed = _new_code(10), True
    if not data.get("salt"):
        data["salt"], changed = secrets.token_hex(16), True
    if changed:
        ACCESS_FILE.parent.mkdir(parents=True, exist_ok=True)
        ACCESS_FILE.write_text(json.dumps(data, indent=1), encoding="utf-8")
    return data


def _token(kind: str) -> str:
    c = codes()
    return hashlib.sha256(f"{kind}:{c[kind + '_code']}:{c['salt']}".encode()).hexdigest()


def _check(kind: str, value: str | None) -> bool:
    return bool(value) and secrets.compare_digest(value, _token(kind))


# ------------------------------------------------------------------ who is asking
def _cookies(headers) -> dict:
    jar = SimpleCookie()
    for k, v in headers:
        if k.lower() == b"cookie":
            try:
                jar.load(v.decode("latin-1"))
            except Exception:
                pass
    return {k: m.value for k, m in jar.items()}


def _proxied(headers) -> bool:
    return any(k.lower() in PROXY_HEADERS for k, _ in headers)


def is_local(host: str | None, headers=()) -> bool:
    """True only for requests made on this computer itself (not through a tunnel or proxy)."""
    return (host or "") in LOCAL_HOSTS and not _proxied(headers)


def client_id(host: str | None, headers=()) -> str:
    """Best guess of the real client address, for rate limiting."""
    for k, v in headers:
        if k.lower() in (b"cf-connecting-ip", b"x-real-ip"):
            return v.decode("latin-1")
        if k.lower() == b"x-forwarded-for":
            return v.decode("latin-1").split(",")[0].strip()
    return host or "?"


def has_access(host: str | None, cookies: dict, headers=()) -> bool:
    return is_local(host, headers) or _check("access", cookies.get(ACCESS_COOKIE))


def has_admin(host: str | None, cookies: dict, headers=()) -> bool:
    return is_local(host, headers) or _check("admin", cookies.get(ADMIN_COOKIE))


def request_headers(request: Request):
    return request.scope.get("headers", [])


def require_admin(request: Request):
    """FastAPI dependency for actions that delete data or change models."""
    if not has_admin(request.client.host if request.client else None, dict(request.cookies), request_headers(request)):
        raise HTTPException(403, "This action needs the admin code. Sign in again at /login with the admin code, "
                                 "or use the computer that runs the server.")


# ------------------------------------------------------------------ login page
_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>ISL Connect: sign in</title>
<style>
:root{{--bg:#f5f6fa;--card:#fff;--text:#111827;--muted:#6b7280;--accent:#4f46e5;--line:#e5e7eb;--bad:#b91c1c}}
@media (prefers-color-scheme:dark){{:root{{--bg:#0f1320;--card:#171c2c;--text:#e5e7eb;--muted:#9ca3af;--line:#2a3147}}}}
*{{box-sizing:border-box}}body{{margin:0;min-height:100vh;display:grid;place-items:center;background:var(--bg);
color:var(--text);font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif;padding:16px}}
form{{width:100%;max-width:360px;background:var(--card);border:1px solid var(--line);border-radius:14px;padding:24px}}
h1{{font-size:20px;margin:0 0 4px}}p{{color:var(--muted);margin:0 0 18px;font-size:14px}}
label{{display:block;font-weight:600;margin:12px 0 6px}}small{{color:var(--muted);font-weight:400}}
input{{width:100%;padding:10px 12px;border:1px solid var(--line);border-radius:10px;font-size:16px;
background:var(--bg);color:var(--text);letter-spacing:.08em;text-transform:uppercase}}
button{{margin-top:18px;width:100%;padding:11px;border:0;border-radius:10px;background:var(--accent);color:#fff;
font-size:15px;font-weight:600;cursor:pointer}}.err{{color:var(--bad);font-size:14px;margin-top:10px}}
</style></head><body><form method="post" action="/login">
<h1>ISL Connect</h1><p>Enter the access code shown on the computer that runs the server.</p>
<label for="code">Access code</label><input id="code" name="code" autocomplete="off" required autofocus>
<label for="admin">Admin code <small>(optional: delete data, training)</small></label>
<input id="admin" name="admin" autocomplete="off">
<input type="hidden" name="next" value="{next}">
<button type="submit">Continue</button>{error}</form></body></html>"""


def login_page(error: str = "", next_path: str = "/") -> str:
    err = f'<div class="err">{html.escape(error)}</div>' if error else ""
    return _PAGE.format(error=err, next=html.escape(next_path if next_path.startswith("/") else "/"))


def too_many_failures(host: str) -> bool:
    """10 wrong codes per address, or 50 in total, within 10 minutes locks sign-in for a while."""
    now = time.time()
    recent = [t for t in _failures.get(host, []) if now - t < 600]
    _failures[host] = recent
    _global_failures[:] = [t for t in _global_failures if now - t < 600]
    return len(recent) >= 10 or len(_global_failures) >= 50


def record_failure(host: str):
    _failures.setdefault(host, []).append(time.time())
    _global_failures.append(time.time())


def tokens_for(code: str, admin: str) -> tuple[str | None, str | None, str]:
    """Returns (access_token, admin_token, error)."""
    c = codes()
    code, admin = code.strip().upper(), admin.strip().upper()
    if not secrets.compare_digest(code, c["access_code"]):
        return None, None, "Wrong access code."
    if admin and not secrets.compare_digest(admin, c["admin_code"]):
        return None, None, "Wrong admin code (leave it empty to continue without admin rights)."
    return _token("access"), (_token("admin") if admin else None), ""


# ------------------------------------------------------------------ ASGI middleware (HTTP + WebSocket)
class AccessMiddleware:
    """Blocks other computers until they have signed in with the access code."""

    OPEN_PATHS = ("/login", "/api/health")

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        host = (scope.get("client") or (None,))[0]
        path = scope.get("path", "")
        headers = scope.get("headers", [])
        if any(k.lower() == b"cf-ray" for k, _ in headers):  # came through the Cloudflare tunnel
            try:
                from . import tunnel

                tunnel.note_visitor()
            except Exception:
                pass
        if is_local(host, headers) or path in self.OPEN_PATHS or has_access(host, _cookies(headers), headers):
            return await self.app(scope, receive, send)
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 4401})
            return
        if path.startswith("/api/"):
            body = json.dumps({"detail": "Sign in with the access code at /login"}).encode()
            await send({"type": "http.response.start", "status": 401,
                        "headers": [(b"content-type", b"application/json")]})
            await send({"type": "http.response.body", "body": body})
            return
        qs = scope.get("query_string", b"").decode()
        target = path + (f"?{qs}" if qs else "")
        await send({"type": "http.response.start", "status": 303,
                    "headers": [(b"location", ("/login?next=" + target).encode())]})
        await send({"type": "http.response.body", "body": b""})


def parse_form(body: bytes) -> dict:
    return {k: v[0] for k, v in parse_qs(body.decode("utf-8", "replace")).items()}
