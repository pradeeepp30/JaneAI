"""Bounded original-resolution resource probe on one unmasked development edit."""
import time
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
import torch
from research.phase5b4.geometry import restore
from scripts.phase5b4_inputs import PRIOR,OUT,CACHE,read,checked,save,sha
from scripts.phase5b4_score import arrays
from scripts.phase5b_factorial import load


def main():
    logs=read(PRIOR/"trufor-maps.json")
    case=next(c for c in read(PRIOR/"cases.json") if c["cohort"]=="GPT-Image-1 edits"
              and max(logs[c["sha256"]]["size"])>1024 and np.prod(logs[c["sha256"]]["size"])<=1048576)
    key=case["sha256"]
    checked(case["path"],key)
    ref=logs[key]
    signature=sha(Path(__file__).read_bytes()+(OUT/"run-spec.json").read_bytes()+ref["digest"].encode())
    dest=OUT/"native-probe.json"
    if dest.exists():
        result=read(dest)
        if result["spec"]!=signature:
            raise ValueError("Native probe settings changed")
        if result.get("path"):
            checked(result["path"],result["sha256"])
            return
    with Image.open(case["path"]) as im:
        rgb=ImageOps.exif_transpose(im).convert("RGB")
    old=restore(arrays(ref)["anomaly"],rgb.size)
    net=load("trufor")
    rec=dict(spec=signature,key=key,family=case["family"],baseline_input=ref["native_input_size"],
             requested=list(rgb.size),reference="unavailable",status="failed")
    try:
        torch.cuda.reset_peak_memory_stats()
        t=time.perf_counter()
        result=net.predict(rgb,max_side=max(rgb.size))
        torch.cuda.synchronize()
        rec.update(seconds=time.perf_counter()-t,allocated=torch.cuda.max_memory_allocated(),
                   reserved=torch.cuda.max_memory_reserved(),executed=result["analyzed_size"])
        new=restore(result["anomaly"],rgb.size)
        path=CACHE/"native"/(signature+".npz")
        tmp=path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(f,anomaly=result["anomaly"],reliability=result["reliability"])
        tmp.replace(path)
        rec.update(status="completed",path=str(path),sha256=sha(path.read_bytes()),mean_abs_delta=float(np.abs(old-new).mean()),
                   max_abs_delta=float(np.abs(old-new).max()),native_response=list(result["anomaly"].shape[::-1]))
    except (RuntimeError,ValueError) as e:
        rec["reason"]=str(e)
    finally:
        net.offload()
    save(dest,rec)


if __name__=="__main__":
    main()

