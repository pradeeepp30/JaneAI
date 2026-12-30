"""Bounded local GLIDE intake. Public publisher masks are provisional edit supports."""
import csv
import gc
import hashlib
import io
import json
import re
import subprocess
import time
from pathlib import Path
import numpy as np
import psutil
import torch
from PIL import Image
from scripts.phase5b_factorial import load
from scripts.phase5b2_gpu import transform
from research.phase5b4.geometry import restore
from scripts.phase5b2_policies import read5b1,model

OUT=Path("research/phase5d3/v1")
BASE=Path("data/local_edit_benchmark")


def choose():
    licenses={r["id"]:r["license"] for r in json.loads((BASE/"licenses.json").read_text())["images"]}
    result=[]
    for row in sorted(csv.DictReader((BASE/"table.csv").open()),key=lambda r:r["real"]):
        ident=int(re.search(r"_(\d+)\.png",row["real"])[1])
        if licenses.get(ident)!=4:continue
        old=subprocess.run(["rg","--quiet","--no-ignore","-F",str(ident),"research/phase5b1","research/phase5b2","research/phase5b3","research/phase5b4","research/phase5b5","research/phase5b6","research/phase5b7","research/phase5d1","research/phase5d2","config","scripts"],capture_output=True)
        if old.returncode==0:continue
        if old.returncode!=1:raise ValueError(old.stderr)
        if any(str(ident) in (Path("results")/sub/"predictions.csv").read_text() for sub in ("advanced_edits","local_edits","fused_evaluation")):continue
        result.append(dict(row,id=ident,license="CC BY 2.0",editor="GLIDE",exposure="new to screened development ledgers; upstream unknown",review="publisher mask only"))
        if len(result)==2:break
    if len(result)!=2:raise ValueError("Insufficient screened sources")
    return result


def run():
    torch.set_num_threads(4)
    dest=OUT/"intake.json"
    pairs=json.loads(dest.read_text()) if dest.exists() else choose()
    dest.write_text(json.dumps(pairs,indent=2))
    dest=OUT/"forwards.json"
    rows=json.loads(dest.read_text()) if dest.exists() else []
    for name in ["trufor","fused_sofake"]:
        net=None
        for pair in pairs:
            for y,key in enumerate(["real","fake"]):
                payload=(BASE/pair[key]).read_bytes()
                truth=np.array(Image.open(BASE/pair["mask"]).convert("L"))>127
                for arm,side,q in [("native",None,None),("resize_png",384,None),("jpeg85",384,85)]:
                    raw=payload if side is None else transform(payload,side,q,2,False)
                    digest=hashlib.sha256(raw).hexdigest()
                    if any(r["key"]==digest and r["model"]==name for r in rows):continue
                    im=Image.open(io.BytesIO(raw)).convert("RGB")
                    if net is None:net=load(name)
                    torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
                    res=net.predict(im);torch.cuda.synchronize()
                    seconds=time.perf_counter()-start
                    pred=restore(res["anomaly"],truth.shape[::-1])>=.5
                    hit=(pred&truth).sum()
                    rows.append(dict(key=digest,source=pair["id"],edit=y,model=name,arm=arm,score=res["score"],seconds=seconds,
                        peak=torch.cuda.max_memory_allocated(),rss=psutil.Process().memory_info().rss,
                        mask_fraction=truth.mean(),highlight=pred.mean(),iou=hit/(truth|pred).sum() if y else None,
                        dice=2*hit/(truth.sum()+pred.sum()) if y else None))
                    tmp=dest.with_suffix(".tmp");tmp.write_text(json.dumps(rows,indent=2));tmp.replace(dest)
        if net:net.offload()
        del net;gc.collect();torch.cuda.empty_cache()


if __name__=="__main__":run()

