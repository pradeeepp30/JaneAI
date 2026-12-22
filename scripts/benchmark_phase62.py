"""Serial loopback measurements. Run one variant per fresh interpreter."""
import hashlib
import json
import os
import socket
import sys
import tempfile
import threading
import time
from collections import defaultdict
from pathlib import Path

import psutil
import requests
import torch
import uvicorn

from scripts.phase5_run import options
from src.api import server, unified

clock = time.perf_counter
process = psutil.Process()
stages = defaultdict(float)
runs = []


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def instrument(owner, name, label):
    original = getattr(owner, name)

    def timed(*args, **kwargs):
        start = clock()
        try:
            return original(*args, **kwargs)
        finally:
            stages[label] += clock() - start
    setattr(owner, name, timed)


def measure(job, *args):
    stages.clear()
    original_run(job, *args)
    result = job.get("result") or {}
    detectors = job["detector_runs"]
    outputs = {key: result.get(key) for key in ("models", "verdict", "p_fake", "review_reasons")}
    outputs["detectors"] = {k:[v["status"], v.get("raw_score")] for k,v in detectors.items()}
    outputs["local"] = {key: (result.get("local_edits") or {}).get(key)
                        for key in ("score", "review_required", "status")}
    outputs["maps"] = {str(k): hashlib.sha256(v.tobytes()).hexdigest()
                       for k,v in job.get("_localization_arrays", {}).items()}
    perf = job["performance"]
    runs.append(dict(stages=dict(stages), outputs=outputs, signature=digest(outputs),
                     device={k:v.get("device") for k,v in detectors.items()},
                     cache_hits=perf["cache_hits"], worker=perf["total_seconds"],
                     load=sum(v.get("load_seconds") or 0 for v in detectors.values()),
                     inference=sum(v.get("inference_seconds") or 0 for v in detectors.values()),
                     allocated=perf["peak_allocated_bytes"], reserved=perf["peak_reserved_bytes"]))
    if not result:
        print(job.get("error"), flush=True)


original_run = server.run_analysis


def bench(base, out):
    rows = json.loads(Path("research/phase5b1/v1/controls.json").read_text())["rows"]
    row = next(r for r in rows if r["split"]=="development" and r["arm"]=="500_jpeg")
    raw = Path(row["path"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == row["sha256"]
    doc = dict(input=row["sha256"], torch=torch.__version__, threads=torch.get_num_threads(),
               gpu=torch.cuda.get_device_name(), records=[])
    client = requests.Session()
    client.trust_env = False

    def call(method, path, **kwargs):
        r = client.request(method, base+path, timeout=120, **kwargs)
        r.raise_for_status()
        return r.json()

    if (Path("src/api/identity.py")).exists():
        from src.api.identity import create
        import secrets
        password = secrets.token_urlsafe()
        create("benchmark","legacy","admin",password)
        call("POST","/auth/login",json=dict(username="benchmark",password=password))
    file = ("control.jpg", raw, "image/jpeg")
    for mode in ("quick", "batch", "deep"):
        settings = options("B" if mode=="deep" else "A").model_dump()
        if mode == "batch":
            case = "/cases/"+call("POST","/cases",json={"title":"Timing"})["case_id"]
            ids = call("POST",case+"/evidence",files=[("files",file)]*2)["evidence_ids"]
        for index in range(4):
            runs.clear()
            samples = []
            done = threading.Event()

            def sample():
                while not done.is_set():
                    samples.append(process.memory_info().rss)
                    done.wait(.025)

            thread = threading.Thread(target=sample,daemon=True)
            thread.start()
            start = clock()
            try:
                if mode=="batch":
                    path = case+"/batches"
                    reply = call("POST",path,json={"evidence_ids":ids,"options":settings})
                else:
                    path = "/jobs"
                    reply = call("POST",path,files={"file":file},data={"options":json.dumps(settings)})
                admitted = clock()-start
                path += "/"+reply["id"]
                while not reply.get("finished"):
                    if clock()-start > 600:
                        raise TimeoutError(mode)
                    time.sleep(.1)
                    reply = call("GET",path)
                elapsed = clock()-start
            finally:
                done.set()
                thread.join()
            if mode!="batch":
                call("DELETE",path)
            assert len(runs)==(2 if mode=="batch" else 1) and all(r["outputs"]["models"] for r in runs)
            doc["records"].append(dict(mode=mode,index=index,elapsed=elapsed,admission=admitted,
                                       rss=max(samples),runs=runs.copy()))
            out.write_text(json.dumps(doc,indent=2))
            print(mode,index,round(elapsed,3),runs[0]["signature"][:8],flush=True)


if __name__ == "__main__":
    target = Path("performance/phase62") / (sys.argv[1]+".json")
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    server.run_analysis = measure
    instrument(unified,"inspect_original","inspect")
    instrument(unified,"dimensions","assessment")
    instrument(server,"complete_evidence","postprocess")
    instrument(server.ModelWrapper,"offload","offload")
    instrument(torch.nn.Module,"to","module_to")
    with tempfile.TemporaryDirectory() as tmp, socket.socket() as sock:
        os.environ.update(JANE_CASE_DB=tmp+"/db",JANE_VAULT_DIR=tmp+"/vault")
        sock.bind(("127.0.0.1",0))
        service = uvicorn.Server(uvicorn.Config(server.app,access_log=False,proxy_headers=False))
        worker = threading.Thread(target=service.run,kwargs={"sockets":[sock]})
        worker.start()
        try:
            while not service.started and worker.is_alive():
                time.sleep(.1)
            bench("http://127.0.0.1:"+str(sock.getsockname()[1]),target)
        finally:
            service.should_exit=True
            worker.join()
