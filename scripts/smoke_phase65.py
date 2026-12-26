"""Exercise the local proxy, SIGKILL recovery and real inference on disposable state."""
import json
import os
from pathlib import Path
import secrets
import sys
import subprocess
import time

import requests
import yaml

from scripts.smoke_phase64 import sample


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    project="jane65"+secrets.token_hex(10)
    os.environ["JANE_PORT"]="3165"
    base="http://127.0.0.1:3165/api"
    def compose(*args,body=None):
        return subprocess.check_output(["docker","compose","-p",project,"-f","compose.yaml",
            "-f","compose.gpu.yaml",*args],text=True,input=body).strip()
    def login(name,role):
        secret=secrets.token_urlsafe()
        compose("exec","-T","backend","python","-c",
                "import sys,json;from src.api.identity import create;create(*json.load(sys.stdin))",
                body=json.dumps([name,name,role,secret]))
        client=requests.Session()
        client.trust_env=False
        client.post(base+"/auth/login",json=dict(username=name,password=secret),timeout=15).raise_for_status()
        return client
    sha,raw=sample()
    cfg=yaml.safe_load(Path("config/models.yaml").read_text(encoding="utf8"))
    settings=dict(models=[m["name"] for m in cfg["models"] if m["architecture"] in ("bfree","dda")],
                  fusion="combined_vote",scan_mode="quick")
    try:
        compose("up","--no-build","--pull","never","--wait","--wait-timeout","240","-d")
        health=base+"/system/health"
        assert requests.get(health,timeout=10).status_code==401
        admin=login("operator","admin")
        peer=login("investigator","investigator")
        assert peer.get(health,timeout=10).status_code==403
        if "--panel-only" in sys.argv:
            for role,session in (("admin",admin),("investigator",peer)):
                env=dict(os.environ,JANE_SMOKE_COOKIE="jane_session="+session.cookies["jane_session"])
                subprocess.run(["node","node_modules/tsx/dist/cli.mjs","scripts/check-health.tsx",role],
                               cwd="frontend",env=env,timeout=45,check=True)
            print("Panel role checks passed")
            return
        client=login("second","admin")
        case=base+"/cases/"+admin.post(base+"/cases",json={"title":"Private-canary"},timeout=20).json()["case_id"]
        assert client.get(case,timeout=15).status_code in (403,404)
        file=("secret-canary.jpg",raw,"image/jpeg")
        evidence=admin.post(case+"/evidence",files={"files":file},timeout=30).json()["evidence_ids"][0]
        key={"idempotency-key":secrets.token_hex(16)}
        payload=dict(evidence_ids=[evidence],options=settings)
        response=admin.post(case+"/batches",json=payload,headers=key,timeout=30)
        response.raise_for_status()
        bid=response.json()["id"]
        assert admin.post(case+"/batches",json=payload,headers=key,timeout=10).status_code==409
        # Kill the uvicorn child inside this project only. PID 1 is Docker init.
        compose("exec","-T","backend","python","-c",
                "import os,signal,psutil; p,=[p for p in psutil.Process(1).children() if 'deploy.preflight' in p.cmdline()]; os.kill(p.pid,signal.SIGKILL)")
        start=time.monotonic()
        while time.monotonic()-start<240:
            time.sleep(3)
            try:
                reply=admin.get(health,timeout=5)
                if reply.ok and reply.json()["ready"]:
                    break
            except requests.RequestException:
                pass
        else:
            raise TimeoutError("Backend did not recover")
        recovered=time.monotonic()-start
        batch=admin.get(case+"/batches/"+bid,timeout=15).json()
        assert batch["finished"] and batch["counts"]["failed"]==1,batch["counts"]
        assert admin.get(case+"/evidence/"+evidence+"/original",timeout=15).content==raw
        assert client.get(case,timeout=15).status_code in (403,404)
        def upload():
            result=admin.post(base+"/jobs",files={"file":file},data={"options":json.dumps(settings)},timeout=45)
            result.raise_for_status()
            return base+"/jobs/"+result.json()["id"],result.headers["x-request-id"]
        url,correlation=upload()
        second,_=upload()
        admin.post(second+"/cancel",timeout=10).raise_for_status()
        for _ in range(360):
            time.sleep(1)
            job=admin.get(url,timeout=15).json()
            if job.get("finished"):
                break
        assert job["status"]=="completed" and len(job["result"]["models"])==2
        assert admin.get(second,timeout=10).json()["status"]=="cancelled"
        report=client.get(health,timeout=10).json()
        logs=compose("logs","backend")
        assert correlation in logs
        for value in ["secret-canary","Private-canary",bid,evidence,sha,url.split("/")[-1]]:
            assert value not in logs and value not in json.dumps(report)
        expected=json.loads(Path("performance/phase64/native-cuda.json").read_text())["quick"]
        delta=max(abs(expected["models"][k]-v) for k,v in job["result"]["models"].items())
        assert delta<=1e-4 and expected["verdict"]==job["result"]["verdict"]
        print(json.dumps(dict(restart_seconds=recovered,max_delta=delta,verdict=job["result"]["verdict"],
                              counters=report["counters"],elapsed=job["performance"]["total_seconds"])))
    finally:
        compose("down","-v")


if __name__=="__main__":
    main()
