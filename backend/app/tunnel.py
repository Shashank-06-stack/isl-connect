"""Public internet link through a free Cloudflare quick tunnel (no account, no router changes).

cloudflared connects out to Cloudflare and forwards https://<random>.trycloudflare.com to this server.
The link changes every time the tunnel starts. Visitors still need the access code (requests that
come through the tunnel are never treated as this computer, see app/security.py).
"""
from __future__ import annotations

import re
import subprocess
import threading
import urllib.request

from ml.paths import BACKEND_DIR

BIN = BACKEND_DIR / "data" / "bin" / "cloudflared.exe"
URL_FILE = BACKEND_DIR / "data" / "public_url.txt"
DOWNLOAD = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe"
_proc: subprocess.Popen | None = None
public_url: str | None = None


def ensure_binary() -> str:
    if not BIN.exists():
        BIN.parent.mkdir(parents=True, exist_ok=True)
        print("[tunnel] downloading cloudflared (one time, about 60 MB) ...", flush=True)
        tmp = BIN.with_suffix(".part")
        urllib.request.urlretrieve(DOWNLOAD, tmp)
        tmp.replace(BIN)
    return str(BIN)


def start(local_url: str, on_url=None):
    """Start the tunnel to local_url (e.g. https://localhost:8443) in the background."""
    global _proc
    exe = ensure_binary()
    URL_FILE.unlink(missing_ok=True)
    _proc = subprocess.Popen([exe, "tunnel", "--no-autoupdate", "--no-tls-verify", "--url", local_url],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                             errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    def read():
        global public_url
        for line in _proc.stdout:
            m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)
            if m and not public_url:
                public_url = m.group(0)
                URL_FILE.write_text(public_url, encoding="utf-8")
                if on_url:
                    on_url(public_url)
        if not public_url:
            print("[tunnel] cloudflared stopped before a public link was created", flush=True)

    threading.Thread(target=read, daemon=True).start()


def stop():
    if _proc and _proc.poll() is None:
        _proc.terminate()
