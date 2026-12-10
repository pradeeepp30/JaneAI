"""Compare release forward formulas and optional CAT-Net tiling on pinned local fixtures."""
import hashlib
import argparse
import io
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.models.catnet import FILES, ROOT, input_tensor, load_catnet, read_jpeg, run_catnet
from src.models.localization import load_trufor


@torch.inference_mode()
def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output",type=Path,default=Path("results/phase3-reference.json"))
    output=cli.parse_args().output
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    path = Path("data/hybrid_probe/Casia-v2.0-70.img")
    data = path.read_bytes()
    image = Image.open(io.BytesIO(data)).convert("RGB")
    model = load_trufor(device)
    adapted = model.predict(image)
    rgb = torch.tensor(np.asarray(image).transpose(2,0,1),dtype=torch.float,device=device)[None]/256
    logits,confidence,detection,_ = model.model(rgb)
    report = dict(file=path.name, sha256=hashlib.sha256(data).hexdigest(), device=device,
        trufor=dict(input=image.size, logits=list(logits.shape), anomaly_max_error=float(np.abs(adapted["anomaly"]-logits[0].softmax(0)[1].cpu().numpy()).max()),
                    reliability_max_error=float(np.abs(adapted["reliability"]-confidence[0,0].sigmoid().cpu().numpy()).max()),
                    detection_error=abs(adapted["score"]-detection.sigmoid().item())))
    model.offload()
    del model, rgb, logits, confidence, detection
    rgb, coefficients, qt, _, size = read_jpeg(data)
    reference_model = load_catnet(tuple((p.stat().st_size,p.stat().st_mtime_ns) for p in (ROOT/f for f in FILES))).to(device)
    try:
        logits = reference_model(input_tensor(rgb,coefficients).to(device),torch.tensor(qt,device=device)[None,None])
        native = logits[0].softmax(0)[1].cpu().numpy()
        restored = F.interpolate(logits,size=coefficients.shape,mode="bilinear",align_corners=False)[0].softmax(0)[1].cpu().numpy()
    finally:
        reference_model.cpu()
    local,_ = run_catnet(data,device,lambda:None)
    report["catnet"]=dict(input=size,native_logits=list(logits.shape),
        restore_logits_then_softmax_max_error=float(np.abs(local["anomaly"]-restored).max()),
        restore_release_probability_max_error=float(np.abs(local["anomaly"]-cv2.resize(native,size)).max()))
    path=Path("data/hybrid_probe/IMD2020-2.img")
    data=path.read_bytes()
    comparison={}
    maps=[]
    for full in (False,True):
        if device=="cuda":
            torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        measured,_=run_catnet(data,device,lambda:None,full_frame=full)
        maps.append(measured["anomaly"])
        comparison["full" if full else "tiled"]=dict(seconds=time.perf_counter()-start,windows=measured["windows"],
            peak_allocated=torch.cuda.max_memory_allocated() if device=="cuda" else None,
            peak_reserved=torch.cuda.max_memory_reserved() if device=="cuda" else None)
    comparison.update(file=path.name,sha256=hashlib.sha256(data).hexdigest(),
        mean_absolute_difference=float(np.abs(maps[0]-maps[1]).mean()),max_absolute_difference=float(np.abs(maps[0]-maps[1]).max()))
    report["catnet_context"]=comparison
    output.write_text(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
