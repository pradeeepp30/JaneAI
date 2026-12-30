"""Single-family, nonfinal JPEG sensitivity screen; native-size recodes and overlapping crops."""
import gc
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from research.phase5d1.portrait import EXPECTED, OUT
from research.phase5b4.geometry import mosaic, windows
from scripts.phase5b2_gpu import region_features, transform, sha
from scripts.phase5b_factorial import load, NAMES
from src.models.edit_ensemble import apply_edit_review, read_edit_ensemble


def run(path):
    data = path.read_bytes()
    if sha(data) != EXPECTED:
        raise ValueError("Wrong development case")
    base = Image.open(io.BytesIO(data)).convert("RGB")
    arms = {str(q): transform(data,400,q,2,False) for q in (50,95)}
    summary = json.loads((OUT/"portrait.json").read_text())
    scores = {"original": {k:next(r["score"] for r in summary["local_inputs"] if r["name"]==v) for k,v in NAMES.items()}}
    record = {}
    torch.set_num_threads(4)
    for name in NAMES:
        net = load(name)
        rows = {}
        def forward(image):
            torch.cuda.synchronize()
            start=time.perf_counter()
            result=net.predict(image)
            torch.cuda.synchronize()
            field=result["anomaly"]
            return field, dict(score=result["score"],analyzed=result.get("analyzed_size"),seconds=time.perf_counter()-start,
                               map=region_features(field))
        for label,raw in arms.items():
            _,row=forward(Image.open(io.BytesIO(raw)).convert("RGB"))
            rows[label]=dict(row,sha256=sha(raw))
            scores.setdefault(label,{})[name]=row["score"]
        if name in ("trufor","fused_sofake"):
            tiles=[]
            rows["tiles"]=[]
            for box in windows(base.size,256,.25):
                field,row=forward(base.crop(box))
                tiles.append((box,field))
                rows["tiles"].append(dict(row,box=box))
            field,count,_=mosaic(base.size,tiles)
            rows["mosaic"]=dict(features=region_features(field),coverage=float((count>0).mean()))
        record[name]=rows
        net.offload()
        del net
        gc.collect()
        torch.cuda.empty_cache()
    decisions={}
    for arm,values in scores.items():
        score,branches,_=apply_edit_review(values,read_edit_ensemble())
        decisions[arm]=dict(score=score,branches=branches)
    output=dict(parent=EXPECTED,detectors=record,decisions=decisions)
    (OUT/"portrait-perturbations.json").write_text(json.dumps(output,indent=2))
    print({arm:r["score"] for arm,r in decisions.items()})


if __name__=="__main__":
    run(Path(sys.argv[1]))
