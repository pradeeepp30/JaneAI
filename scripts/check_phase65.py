"""Local failure drills. Requires a disposable account path supplied by the test."""
import os
import secrets
import time
from pathlib import Path
import torch
import requests
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tests"))
from test_phase4_cases import local_client
from deploy import observed as ops
from src.api import identity,server


def main():
    path=Path(os.environ["JANE_CASE_DB"])
    assert not path.exists() and not Path(str(path)+".accounts").exists()
    password=secrets.token_urlsafe()
    for role in ("viewer","investigator","admin"):
        identity.create(role,"isolated",role,password)
    with local_client(ops.app) as base, requests.Session() as site:
        site.trust_env=False
        url="/system/health"
        assert site.get(base+"/ready").status_code==200
        assert site.get(base+url).status_code==401
        for role in ("viewer","investigator","admin"):
            assert site.post(base+"/auth/login",json=dict(username=role,password=password)).ok
            reply=site.get(base+url)
            assert reply.status_code==(200 if role=="admin" else 403)
        assert "x-request-id" in reply.headers and "isolated" not in reply.text
        with identity.database() as db:
            old=time.time()-90
            db.execute("UPDATE sessions SET seen=?", (old,))
        assert site.get(base+"/system/metrics").status_code==200
        with identity.database() as db:
            assert db.execute("SELECT MAX(seen) FROM sessions").fetchone()[0]==old
        headers={"idempotency-key":secrets.token_hex(16)}
        assert site.post(base+"/jobs",headers=headers).status_code==422
        assert site.post(base+"/jobs",headers=headers).status_code==409
        original=ops.analysis
        def crash(job):
            raise torch.cuda.OutOfMemoryError("private-canary")
        ops.analysis=crash
        job={"filename":"private-canary"}
        server.pool.submit(ops.observed_analysis,job).result(timeout=10)
        assert job["status"]=="failed" and "private-canary" not in site.get(base+url).text
        ops.analysis=original
        assert server.pool.submit(lambda:1).result(timeout=10)==1
        ops.stats.active_since=time.monotonic()-server.TIMEOUT-61
        assert site.get(base+"/ready").status_code==503 and site.get(base+"/health").ok
        ops.stats.active_since=None
        assert site.get(base+"/ready").ok
        identity.revoke("admin")
        assert site.get(base+url).status_code==401


if __name__=="__main__":
    main()
