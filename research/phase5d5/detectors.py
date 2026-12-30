"""One serial detector adapter. Masks retain their native response geometry."""
from pathlib import Path
import time,io,json,gc
import numpy as np
import torch
import psutil
from PIL import Image
from scripts.phase5b2_gpu import run_catnet,load,sha
from scripts.phase5b_factorial import NAMES

INVENTORY={d["id"]:d for d in json.loads(Path("research/phase5b3/v1/detector-inventory.json").read_text())["detectors"]}
CACHE=Path("results/phase5d5/cache")


def detect(name,raw):
    if name not in [*NAMES,"catnet"]:raise ValueError(name)
    pin=INVENTORY[name]
    version=pin["model_revision"]+"@"+pin["checkpoint_digest"]
    file=CACHE/(sha(raw+version.encode()+name.encode())+".npz")
    if file.exists():
        with np.load(file,allow_pickle=False) as f:
            return dict(mask=f["mask"],**json.loads(str(f["record"])))
    im=Image.open(io.BytesIO(raw))
    if name=="catnet" and im.format!="JPEG":
        return dict(status="unsupported",score=None,mask=None,runtime=None,version=version)
    net=None
    try:
        if name!="catnet":net=load(name)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t=time.perf_counter()
        value=run_catnet(raw,"cuda",lambda:None)[0] if name=="catnet" else net.predict(im.convert("RGB"))
        torch.cuda.synchronize()
        row=dict(score=value.get("score"),runtime=time.perf_counter()-t,version=version,status="completed",
                 allocated=torch.cuda.max_memory_allocated(),rss=psutil.Process().memory_info().rss)
        mask=value["anomaly"]
        CACHE.mkdir(parents=True,exist_ok=True)
        tmp=file.with_suffix(".tmp.npz")
        np.savez_compressed(tmp,mask=mask,record=json.dumps(row))
        tmp.replace(file)
        return dict(row,mask=mask)
    finally:
        if net is not None:net.offload()
        del net
        gc.collect()
        torch.cuda.empty_cache()
