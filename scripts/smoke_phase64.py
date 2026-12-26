"""Parity and workflow checks on a random disposable Compose project only."""
import argparse
import ast
import hashlib
import io
import json
import math
import os
from pathlib import Path
import secrets
import subprocess
import tempfile
import time

import numpy as np
import requests

OUT = Path("performance/phase64")
GOLD = Path("performance/phase62/before.json")


def sample():
    sha = json.loads(GOLD.read_text())["input"]
    rows = json.loads(Path("research/phase5b1/v1/controls.json").read_text())["rows"]
    row = next(r for r in rows if r["split"] == "development" and r["sha256"] == sha)
    raw = Path(row["path"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError("Development input changed")
    return sha, raw


def outputs(job):
    result = job.get("result") or {}
    out = {k: result.get(k) for k in ("models", "verdict", "p_fake", "review_reasons")}
    out["detectors"] = {k: [v["status"], v.get("raw_score")] for k,v in job["detector_runs"].items()}
    out["local"] = {k: (result.get("local_edits") or {}).get(k) for k in ("score","review_required","status")}
    out["maps"] = {str(k): hashlib.sha256(v.tobytes()).hexdigest()
                   for k,v in job.get("_localization_arrays", {}).items()}
    return out


def compare(a, b):
    """Return numeric drift separately from categorical mismatches and map equality."""
    differences, changed = [], []
    def visit(x,y,path):
        if isinstance(x,dict) and isinstance(y,dict) and x.keys()==y.keys():
            for k in x:
                visit(x[k],y[k],path+"/"+k)
        elif isinstance(x,list) and isinstance(y,list) and len(x)==len(y):
            for i,(u,v) in enumerate(zip(x,y)):
                visit(u,v,path+"/"+str(i))
        elif type(x) in (int,float) and type(y) in (int,float):
            if not math.isfinite(x-y):
                raise ValueError(path)
            differences.append(abs(x-y))
        elif x!=y or type(x)!=type(y):
            changed.append(path)
    visit({k:v for k,v in a.items() if k!="maps"},{k:v for k,v in b.items() if k!="maps"},"")
    delta=max(differences,default=None)
    return dict(max_delta=delta,changed=changed,maps_identical=a["maps"]==b["maps"],
                passed=not changed and delta is not None and delta<=1e-4)


def native(doc, raw, save):
    cuda=doc["profile"]=="native-cuda"
    if not cuda:
        os.environ["CUDA_VISIBLE_DEVICES"]="-1"
    from scripts.phase5_run import options, run_analysis, torch
    assert torch.cuda.is_available()==cuda
    doc["torch"]=torch.__version__
    doc["threads"]=torch.get_num_threads()
    if cuda:
        doc["gpu"]=torch.cuda.get_device_name()
        doc["cudnn"]=torch.backends.cudnn.version()
    for mode in ("quick","deep"):
        job=dict(id=secrets.token_hex(16),filename="control.jpg",progress=0,events=[],cancelled=False,status="queued")
        run_analysis(job,raw,".jpg",options("A" if mode=="quick" else "B"))
        doc[mode]=outputs(job)
        doc[mode+"_seconds"]=job["performance"]["total_seconds"]
        import psutil
        doc["peak_working_set_bytes"]=getattr(psutil.Process().memory_info(),"peak_wset",None)
        save()
        assert job["status"]=="completed" and not job["performance"]["failed_detectors"],job.get("error")


def smoke(profile,doc,raw,save,ui=False,ui_only=False):
    import yaml
    models=yaml.safe_load(Path("config/models.yaml").read_text(encoding="utf8"))["models"]
    gold=json.loads(GOLD.read_text())
    gpu={r["mode"]:r["runs"][0]["outputs"] for r in gold["records"]}
    same=json.loads((OUT/("native.json" if profile=="cpu" else "native-cuda.json")).read_text())
    assert same["input"]==doc["input"] and same["deep"]["maps"]
    project="jane64"+secrets.token_hex(8)
    base=["docker","compose","-p",project,"-f","compose.yaml"]
    if profile=="cuda":
        base+=["-f","compose.gpu.yaml"]
    os.environ["JANE_PORT"]=os.getenv("JANE_SMOKE_PORT","3164")
    url="http://127.0.0.1:"+os.environ["JANE_PORT"]+"/api"
    def compose(*args,stdin=None):
        return subprocess.check_output(base+list(args),input=stdin,text=True).strip()
    def execute(*args,stdin=None):
        return compose("exec","-T","backend",*args,stdin=stdin)
    def user(name):
        password=secrets.token_urlsafe()
        execute("python","-c","import sys,json;from src.api.identity import create;create(*json.load(sys.stdin))",
                stdin=json.dumps([name,name,"admin",password]))
        client=requests.Session()
        client.trust_env=False
        client.post(url+"/auth/login",json=dict(username=name,password=password),timeout=30).raise_for_status()
        return client
    def call(method,path,**kw):
        response=client.request(method,url+path,timeout=60,**kw)
        response.raise_for_status()
        return response
    def wait(path):
        start=time.monotonic()
        while time.monotonic()-start<960:
            try:
                reply=call("GET",path).json()
            except requests.HTTPError as exc:
                if exc.response.status_code!=503 or doc.get("poll_retries",0)>=3:
                    raise
                doc["poll_retries"]=doc.get("poll_retries",0)+1
                time.sleep(2)
                continue
            if reply.get("finished"):
                return reply
            time.sleep(.25)
        raise TimeoutError(path)
    start=time.monotonic()
    try:
        compose("up","-d","--no-build","--pull","never","--wait","--wait-timeout","180")
        doc["ready_seconds"]=time.monotonic()-start
        doc["torch"]=execute("python","-c","import torch;print(torch.__version__)")
        doc["image_bytes"]={image:int(subprocess.check_output(["docker","image","inspect",image,"--format","{{.Size}}"]))
                            for image in ("jane-web:local","jane-api:"+profile+"-local")}
        save()
        assert requests.get(url+"/cases",timeout=10).status_code==401
        client,other=user("alice"),user("bob")
        case="/cases/"+call("POST","/cases",json={"title":"Disposable control"}).json()["case_id"]
        assert other.get(url+case,timeout=10).status_code in (403,404)
        file=("control.jpg",raw,"image/jpeg")
        ids=call("POST",case+"/evidence",files=[("files",file)]*2).json()["evidence_ids"]
        original=case+"/evidence/"+ids[0]+"/original"
        assert other.get(url+original,timeout=10).status_code in (403,404)
        compose("restart","backend")
        compose("up","--no-build","--pull","never","-d","--wait","--wait-timeout","180")
        assert call("GET",original).content==raw
        archive=call("GET",case+"/export").content
        assert call("POST","/cases/packages/verify",data=archive).json()["state"]=="verified"
        doc["auth_isolation_restart_export"]="PASSED"
        save()
        doc["runs"]=[]
        for mode in (() if ui_only else ("quick","quick","batch","deep","deep")):
            arches={"bfree","dda"}
            if mode=="deep":
                arches.update(["gend_pe","gend_clip"])
            settings=dict(models=[m["name"] for m in models if m["architecture"] in arches],
                          fusion="combined_vote",scan_mode="deep" if mode=="deep" else "quick")
            start=time.monotonic()
            if mode=="batch":
                path=case+"/batches"
                bid=call("POST",path,json=dict(evidence_ids=ids,options=settings)).json()["id"]
                batch=wait(path+"/"+bid)
                doc["batch"]=dict(counts=batch["counts"],seconds=time.monotonic()-start)
                save()
                assert batch["counts"]["completed"]==2
                continue
            path="/jobs/"+call("POST","/jobs",files={"file":file},data={"options":json.dumps(settings)}).json()["id"]
            reply=wait(path)
            elapsed=time.monotonic()-start
            out=outputs(reply)
            if reply["status"]!="completed" or reply["performance"]["failed_detectors"]:
                doc["failure"]=dict(mode=mode,outputs=out,error=reply.get("error"),
                                    details={k:v.get("error") for k,v in reply["detector_runs"].items()})
                save()
                raise RuntimeError(doc["failure"])
            for key in same[mode]["maps"]:
                response=client.get(url+path+"/maps/"+"/".join(ast.literal_eval(key)),timeout=30)
                if not response.ok:
                    doc["failure"]=dict(mode=mode,outputs=out,map=key,status=response.status_code)
                    save()
                response.raise_for_status()
                raster=response.content
                out["maps"][key]=hashlib.sha256(np.load(io.BytesIO(raster),allow_pickle=False).tobytes()).hexdigest()
            doc["runs"].append(dict(mode=mode,seconds=elapsed,outputs=out,
                                    stages={k:{field:v.get(field) for field in ("device","fallback","load_seconds","inference_seconds","cache_hit")} for k,v in reply["detector_runs"].items()},
                                    performance=reply["performance"],
                                    parity=compare(out,same[mode]),vs_gpu=compare(out,gpu[mode])))
            doc["cgroup_peak_bytes"]=int(execute("cat","/sys/fs/cgroup/memory.peak"))
            doc["memory_events"]=execute("cat","/sys/fs/cgroup/memory.events")
            save()
            call("DELETE",path)
        if ui or ui_only:
            rows=json.loads(Path("research/phase5b1/v1/controls.json").read_text())["rows"]
            row=next(r for r in rows if r["split"]=="development" and r["arm"]=="500_png")
            fixture=Path(row["path"]).resolve()
            assert hashlib.sha256(fixture.read_bytes()).hexdigest()==row["sha256"]
            env=dict(os.environ,JANE_APP_URL=url.removesuffix("/api"),
                     JANE_SMOKE_COOKIE="jane_session="+client.cookies["jane_session"])
            cmd=["npm.cmd" if os.name=="nt" else "npm","--prefix","frontend","run","test:upload","--",str(fixture)]
            doc["ui_exit"]=subprocess.run(cmd,env=env,timeout=480).returncode
            save()
            assert not doc["ui_exit"]
            if ui_only:
                return
        assert all(r["parity"]["passed"] and not r["performance"]["failed_detectors"] for r in doc["runs"])
    except Exception:
        cid=compose("ps","-aq","backend")
        if cid:
            doc["oom_killed"]=subprocess.check_output(
                ["docker","inspect",cid,"--format","{{.State.OOMKilled}}"],text=True).strip()=="true"
            save()
        raise
    finally:
        compose("down","-v")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("profile",choices=["native","native-cuda","cpu","cuda"])
    parser.add_argument("--ui",action="store_true")
    parser.add_argument("--ui-only",action="store_true")
    args=parser.parse_args()
    profile=args.profile
    if not __debug__:
        raise RuntimeError("Assertions required")
    sha,raw=sample()
    OUT.mkdir(parents=True,exist_ok=True)
    doc=dict(input=sha,profile=profile)
    def save():
        output=Path(os.environ.get("JANE_SMOKE_RESULTS",str(OUT)))
        output.mkdir(parents=True,exist_ok=True)
        (output/(profile+("-ui" if args.ui_only else "")+".json")).write_text(json.dumps(doc,indent=2,allow_nan=False))
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["JANE_CASE_DB"]=str(Path(tmp)/"jane-cases.sqlite3")
        os.environ.pop("JANE_VAULT_DIR",None)
        if profile.startswith("native"):
            native(doc,raw,save)
        else:
            smoke(profile,doc,raw,save,args.ui,args.ui_only)
