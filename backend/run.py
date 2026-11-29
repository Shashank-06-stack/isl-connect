"""Start the ISL Connect backend.

    python run.py                 # this computer only: http://127.0.0.1:8000
    python run.py --lan           # share on the local network (same Wi-Fi): https://<this-computer-IP>:8443
    python run.py --lan --new-codes   # generate a new access code and admin code
"""
import argparse
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

if __name__ == "__main__":
    import uvicorn

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default=None, help="default 127.0.0.1, or 0.0.0.0 with --lan")
    p.add_argument("--port", type=int, default=None, help="default 8000, or 8443 with --lan")
    p.add_argument("--lan", action="store_true", help="share on the local network over HTTPS with an access code")
    p.add_argument("--new-codes", action="store_true", help="generate a new access code and admin code")
    p.add_argument("--reload", action="store_true")
    a = p.parse_args()
    ssl = {}
    if a.lan:
        from app import security, tls

        cert, key, ips = tls.ensure_cert()
        c = security.codes(regenerate=a.new_codes)
        host, port = a.host or "0.0.0.0", a.port or 8443
        ssl = {"ssl_certfile": cert, "ssl_keyfile": key}
        line = "=" * 64
        print(f"\n{line}\n ISL Connect is shared on the local network (same Wi-Fi)\n")
        for ip in ips or ["<this-computer-IP>"]:
            print(f"   Other computers:  https://{ip}:{port}")
        print(f"   This computer:    https://localhost:{port}\n")
        print(f"   Access code:      {c['access_code']}      (give this to signers)")
        print(f"   Admin code:       {c['admin_code']}  (delete data / training; keep private)")
        print("\n   Browsers show a one-time 'not secure' warning (self-signed certificate):")
        print("   choose Advanced -> Continue / Proceed.")
        print(f"{line}\n", flush=True)
    else:
        host, port = a.host or "127.0.0.1", a.port or 8000
    uvicorn.run("app.main:app", host=host, port=port, reload=a.reload, ws_max_size=8 * 1024 * 1024, **ssl)
