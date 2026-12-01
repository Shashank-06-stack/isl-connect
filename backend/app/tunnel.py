"""Public internet link through a free Cloudflare quick tunnel (no account, no router changes).

cloudflared connects out to Cloudflare and forwards https://<random>.trycloudflare.com to this server.
Quick tunnels sometimes drop; a watchdog checks the public link every minute and restarts the tunnel
when it stops answering. The link changes every time the tunnel starts; the current one is written to
backend/data/public_url.txt and shown on the System page. Visitors still need the access code
(requests that come through the tunnel are never treated as this computer, see app/security.py).
"""
from __future__ import annotations

import re
import ssl
import subprocess
import threading
import time
import urllib.request

from ml.paths import BACKEND_DIR

BIN = BACKEND_DIR / "data" / "bin" / "cloudflared.exe"
URL_FILE = BACKEND_DIR / "data" / "public_url.txt"
DOWNLOAD = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe"
CHECK_EVERY_S = 60
FAILURES_BEFORE_RESTART = 5
RECENT_TRAFFIC_S = 300  # visitors reached us through the tunnel this recently: it works, never replace it

_proc: subprocess.Popen | None = None
_stop = threading.Event()
_lock = threading.Lock()
public_url: str | None = None
_last_visitor = 0.0


def note_visitor():
    """Called for every request that arrived through the tunnel: proof that the public link works."""
    global _last_visitor
    _last_visitor = time.time()


def ensure_binary() -> str:
    if not BIN.exists():
        BIN.parent.mkdir(parents=True, exist_ok=True)
        print("[tunnel] downloading cloudflared (one time, about 60 MB) ...", flush=True)
        tmp = BIN.with_suffix(".part")
        urllib.request.urlretrieve(DOWNLOAD, tmp)
        tmp.replace(BIN)
    return str(BIN)


def _launch(local_url: str, on_url):
    """Start cloudflared and read its output until it prints the public link."""
    global _proc, public_url
    exe = ensure_binary()
    with _lock:
        public_url = None
        URL_FILE.unlink(missing_ok=True)
        _proc = subprocess.Popen([exe, "tunnel", "--no-autoupdate", "--no-tls-verify", "--url", local_url],
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                 errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        proc = _proc

    def read():
        global public_url
        for line in proc.stdout:
            # quick-tunnel links look like https://word-word-word-word.trycloudflare.com; error messages mention
            # https://api.trycloudflare.com, which is not a link
            m = re.search(r"https://(?!api\.)[a-z0-9]+(?:-[a-z0-9]+)+\.trycloudflare\.com", line)
            if m and not public_url:
                public_url = m.group(0)
                URL_FILE.write_text(public_url, encoding="utf-8")
                if on_url:
                    on_url(public_url)

    threading.Thread(target=read, daemon=True).start()


def _healthy(url: str, verify: bool = True) -> bool:
    try:
        ctx = ssl.create_default_context()
        if not verify:  # this server's own self-signed certificate
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE
        with urllib.request.urlopen(url + "/api/health", timeout=15, context=ctx) as r:
            return r.status == 200
    except Exception:
        return False


def _watchdog(local_url: str, on_url):
    failures = 0
    _stop.wait(90)  # give the first tunnel time to come up
    while not _stop.is_set():
        if not _healthy(local_url, verify=False):  # server still starting or busy: not the tunnel's fault
            failures = 0
            _stop.wait(CHECK_EVERY_S)
            continue
        url = public_url
        dead = _proc is None or _proc.poll() is not None
        if not dead and url and time.time() - _last_visitor < RECENT_TRAFFIC_S:
            failures = 0  # real visitors are getting through; a failed self-check is a false alarm
        elif dead or not url or not _healthy(url):
            failures += 1
        else:
            failures = 0
        if failures >= FAILURES_BEFORE_RESTART:
            print("[tunnel] public link stopped working: restarting the tunnel (the link will change)", flush=True)
            stop_process()
            _launch(local_url, on_url)
            failures = 0
            _stop.wait(90)
            continue
        _stop.wait(CHECK_EVERY_S)


def start(local_url: str, on_url=None):
    """Start the tunnel to local_url (e.g. https://localhost:8443) and a watchdog that keeps it alive."""
    _stop.clear()
    _launch(local_url, on_url)
    threading.Thread(target=_watchdog, args=(local_url, on_url), daemon=True, name="tunnel-watchdog").start()


def current_url() -> str | None:
    if public_url:
        return public_url
    try:
        return URL_FILE.read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def stop_process():
    if _proc and _proc.poll() is None:
        _proc.terminate()
        try:
            _proc.wait(10)
        except Exception:
            _proc.kill()


def stop():
    _stop.set()
    stop_process()
