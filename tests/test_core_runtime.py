"""Capacity and privacy unit tests plus a genuine queued ASGI analysis."""
import socket
import io
import json
import threading
import time

import requests
import uvicorn
import pytest
from PIL import Image
from fastapi import HTTPException

from src.api import server
from src.api.runtime import BoundedWorker, expired
from src.models.registry import load_app_config
from src.utils.privacy import safe_error


def test_queue_limits_release_and_timeout(monkeypatch):
    gate = threading.Event()
    worker = BoundedWorker(1)
    try:
        pending = worker.submit(gate.wait)
        with pytest.raises(HTTPException) as exc:
            worker.submit(lambda: None)
        assert exc.value.status_code == 429
        gate.set()
        pending.result(timeout=3)
        assert worker.submit(lambda: 7).result() == 7
    finally:
        gate.set()
        worker.shutdown()
    monkeypatch.setattr(server, "TIMEOUT", 1)
    job = dict(cancelled=False, _deadline=time.monotonic()-1)
    with pytest.raises(InterruptedError):
        server.check_cancel(job)
    assert job["failure"]["code"] == "timeout"
    assert not expired({"created":0}, 1) and expired({"finished":0}, 1)


def test_private_diagnostics(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "unit-secret")
    assert "unit-secret" not in safe_error("Bearer unit-secret")
    assert "signed123" not in safe_error("https://example.org/file?signature=signed123")


def test_real_upload_duplicate_cancel_and_partial(tmp_path,monkeypatch):
    monkeypatch.setenv("JANE_CASE_DB",str(tmp_path/"test.db"))
    from src.models.checkpoints import inventory
    specs = load_app_config().models
    whole = next(s for s in specs if s.architecture == "bfree")
    if not inventory(whole)["available"]:
        pytest.skip("Official B-Free checkpoint is required for this integration")
    outside = next(s for s in specs if s.architecture == "community_forensics")
    opt = dict(models=[whole.name, outside.name], fusion="combined_vote", scan_mode="quick")
    buf = io.BytesIO()
    Image.new("RGB",(256,256),(90,40,10)).save(buf,"PNG")
    binary = buf.getvalue()

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    base = f"http://127.0.0.1:{sock.getsockname()[1]}"
    service = uvicorn.Server(uvicorn.Config(server.app, lifespan="off", log_level="warning"))
    thread = threading.Thread(target=service.run, kwargs={"sockets":[sock]}, daemon=True)
    thread.start()
    try:
        for _ in range(100):
            if service.started:
                break
            time.sleep(.05)
        with requests.Session() as client:
            from src.api.identity import create
            import secrets
            password = secrets.token_urlsafe()
            create("tester","legacy","admin",password)
            client.post(base+"/auth/login",json=dict(username="tester",password=password)).raise_for_status()
            def post(name="x.png"):
                return client.post(base+"/jobs",data={"options":json.dumps(opt)},
                                         files={"file":(name,binary,"image/png")})
            assert (client.get(base+"/models",headers={"origin":"https://external.invalid"})).status_code == 403
            assert (post("x.jpg")).status_code == 415
            gate = threading.Event()
            running = server.pool.submit(gate.wait, 30)
            ids = []
            try:
                first = (post()).json()
                second = (post()).json()
                ids.extend([first["id"],second["id"]])
                assert second["evidence"]["duplicate"] and first["evidence"]["id"] != second["evidence"]["id"]
                assert "_original" not in first and server.jobs[first["id"]]["_original"].original == binary
                cancelled = client.post(base+"/jobs/"+second["id"]+"/cancel")
                assert cancelled.json()["phase"] == "cancelled"
                gate.set()
                running.result(timeout=3)
                for _ in range(600):
                    job = (client.get(base+"/jobs/"+first["id"])).json()
                    if job.get("finished"):
                        break
                    time.sleep(.1)
                assert job["phase"] == "partially_completed", job.get("error")
                assert job["status"] == "completed" and job["result"]["evidence"] == first["evidence"]
                by_name = job["detector_runs"]
                assert by_name[whole.name]["raw_score"] == job["result"]["models"][whole.name]
                assert by_name[whole.name]["inference_seconds"] > 0
                assert by_name[outside.name]["status"] == "failed"
                forensic = client.get(base+"/jobs/"+first["id"]+"/evidence")
                assert forensic.status_code == 200 and forensic.json() == job["result"]["forensic_evidence"]
                record = forensic.json()
                assert record["fingerprints"]["sha256"] == first["evidence"]["sha256"]
                assert record["credentials"]["status"] == "not_present"
                assert job["result"]["assessment"]["metadata"] == "Insufficient information"
                assert record["evidence_id"] == first["evidence"]["id"]
                assert {"ingestion","evidence_hashing","detector_execution","analysis_completion"} <= {
                    t["type"] for t in record["timeline"]}
            finally:
                gate.set()
                for key in ids:
                    client.delete(base+"/jobs/"+key)
                    assert key not in server.jobs
    finally:
        service.should_exit = True
        thread.join(5)
        sock.close()

def test_lifespan_can_restart_serial_worker(monkeypatch,tmp_path):
    monkeypatch.setenv("JANE_CASE_DB",str(tmp_path/"lifespan.db"))
    import asyncio
    async def twice():
        for _ in range(2):
            async with server.lifespan(server.app):
                assert await asyncio.wrap_future(server.pool.submit(lambda: 42)) == 42
    asyncio.run(twice())


def test_failed_localization_row_marks_partial():
    rows = [{"status":"completed"}, {"status":"failed"}]
    assert server.completion_phase("completed", {"errors":[]}, rows) == "partially_completed"
    rows[1]["status"] = "not_applicable"
    assert server.completion_phase("completed", {"errors":[]}, rows) == "completed"
