"""Exercise the built Next proxy on loopback with disposable case storage."""
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

import requests


def port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return str(sock.getsockname()[1])


def check(directory):
    api, web = port(), port()
    base = "http://127.0.0.1:" + web
    env = dict(os.environ, JANE_APP_URL=base, DETECTOR_API_URL="http://127.0.0.1:" + api,
               JANE_CASE_DB=str(directory / "cases.sqlite"), JANE_VAULT_DIR=str(directory / "vault"))
    import secrets
    from src.api import identity
    from unittest.mock import patch
    password = secrets.token_urlsafe()
    with patch.dict(os.environ, env):
        identity.create("smoke","legacy","admin",password)
    processes = []
    try:
        processes.append(subprocess.Popen([sys.executable, "-m", "uvicorn", "src.api.server:app",
                         "--host", "127.0.0.1", "--port", api, "--no-access-log", "--no-proxy-headers"], env=env))
        processes.append(subprocess.Popen(["node","node_modules/next/dist/bin/next","start",
                         "--hostname","127.0.0.1","--port",web], cwd="frontend", env=env))
        with requests.Session() as client:
            client.trust_env = False
            for _ in range(100):
                if any(p.poll() is not None for p in processes):
                    raise RuntimeError("Local service stopped")
                try:
                    if client.get(base + "/api/health", timeout=3).ok:
                        break
                except requests.ConnectionError:
                    pass
                time.sleep(0.5)
            else:
                raise TimeoutError("Local health check failed")
            assert client.get(base + "/api/health", headers={"Origin":base}).status_code == 200
            assert client.get(base + "/api/health", headers={"Origin":"null"}).status_code == 403
            assert client.get(base + "/api/cases", headers={"Sec-Fetch-Site":"cross-site"}).status_code == 403
            assert client.get(base + "/api/unknown").status_code == 404
            assert client.post(base + "/api/cases", data=b"x"*262145).status_code == 413
            assert client.get(base+"/api/cases").status_code == 401
            response=client.post(base+"/api/auth/login", json=dict(username="smoke",password=password))
            response.raise_for_status()
            assert "Path=/api" in response.headers["Set-Cookie"]
            assert client.get(base+"/api/auth/session").json()["username"]=="smoke"
            env["JANE_SMOKE_COOKIE"]="jane_session="+client.cookies["jane_session"]
            assert "no-store" in client.get(base + "/api/cases").headers["cache-control"]
            assert "frame-ancestors 'none'" in client.get(base).headers["content-security-policy"]
        fixture = str(Path(sys.argv[1]).resolve())
        subprocess.run(["node","frontend/scripts/check-cases.mjs",fixture], env=env, check=True, timeout=180)
        subprocess.run(["node","node_modules/tsx/dist/cli.mjs","scripts/check-upload.tsx",fixture],
                       cwd="frontend", env=env, check=True, timeout=300)
        assert requests.post(base+"/api/auth/logout", cookies=client.cookies).ok
        assert requests.get(base+"/api/cases", cookies=client.cookies).status_code==401
    finally:
        for process in reversed(processes):
            process.terminate()
            process.wait(timeout=15)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        check(Path(tmp))
