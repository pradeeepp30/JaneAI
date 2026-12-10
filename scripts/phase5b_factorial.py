"""Complete the 2 x 2 editing-factor design with serial model-major forwards."""
import gc
import json
import time
from pathlib import Path
from PIL import Image
import torch

from scripts.phase5b_controls import OUT,ROOT,save,sha
from scripts.phase5_run import record_digest
from src.models.local_edits import LocalEditDetector
from src.models.detectivesam import DetectiveSAM
from src.models.fused import FusedDetector
from src.models.edit_device import predict_edit
from src.models.edit_ensemble import apply_edit_review,read_edit_ensemble

NAMES={"trufor":"TruFor","sota_top":"DetectiveSAM newer-editor release","fused_opensdi":"FUSED OpenSDID","fused_sofake":"FUSED So-Fake"}


def load(name):
    if name=="trufor":
        return LocalEditDetector("cuda")
    if name=="sota_top":
        return DetectiveSAM("sota","cuda")
    return FusedDetector(name.removeprefix("fused_"),"cuda")


def main():
    torch.set_num_threads(4)
    torch.manual_seed(2028)
    profile=read_edit_ensemble()
    rows=json.loads((OUT/"controls.json").read_text())["rows"]
    prior={}
    for f in (OUT/"worker").glob("*.json"):
        r=json.loads(f.read_text())
        assert record_digest(r)==r["record_sha256"]
        prior[r["family"],r["role"],r["arm"]]=r
    cases=[r for r in rows if r["arm"] in ("500_png","1024_jpeg")]
    reference=next(r for r in rows if r["arm"]=="native" and r["role"]=="source")
    worker=prior[reference["family"],reference["role"],"native"]
    sig=sha((OUT/"worker-spec.json").read_bytes()+Path(__file__).read_bytes()+(OUT/"controls.json").read_bytes())
    for name,title in NAMES.items():
        target=OUT/("factor-"+name+".json")
        cache=json.loads(target.read_text()) if target.exists() else dict(experiment=sig,rows={})
        if cache["experiment"]!=sig:
            raise ValueError("Factor study cache changed")
        network=None
        for r in [reference,*cases]:
            key=r["sha256"]
            if key in cache["rows"]:
                old=cache["rows"][key]
                if old["record_sha256"]!=record_digest(old):
                    raise ValueError("Damaged factor result")
                continue
            path=ROOT/r["path"]
            assert sha(path.read_bytes())==key
            if network is None:
                network=load(name)
            torch.cuda.reset_peak_memory_stats()
            start=time.perf_counter()
            with Image.open(path) as im:
                value=predict_edit(network,im.convert("RGB"))["score"]
            torch.cuda.synchronize()
            rec=dict(sha256=key,score=value,seconds=time.perf_counter()-start,
                     peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
            if r is reference:
                expected=next(d["raw_score"] for d in worker["detectors"] if d["name"]==title)
                rec["worker_reference_absolute_delta"]=abs(expected-value)
                if rec["worker_reference_absolute_delta"]>1e-5:
                    raise ValueError("Single-model protocol differs from worker")
            rec["record_sha256"]=record_digest(rec)
            cache["rows"][key]=rec
            save(target,cache)
        if network:
            network.offload()
        del network
        gc.collect()
        torch.cuda.empty_cache()
    outputs={name:json.loads((OUT/("factor-"+name+".json")).read_text())["rows"] for name in NAMES}
    table=[]
    for r in rows:
        if r["arm"]=="native":
            continue
        key=r["family"],r["role"],r["arm"]
        if key in prior:
            rec=prior[key]
            scores={k:next(d["raw_score"] for d in rec["detectors"] if d["name"]==title) for k,title in NAMES.items()}
            margin=rec["local"]["score"]
        else:
            scores={k:v[r["sha256"]]["score"] for k,v in outputs.items()}
            margin=apply_edit_review(scores,profile)[0]
        table.append(dict(family=r["family"],role=r["role"],arm=r["arm"],scores=scores,margin=margin))
    save(OUT/"factorial.json",table)

if __name__=="__main__":
    main()
