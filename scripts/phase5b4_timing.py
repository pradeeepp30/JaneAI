"""Direct warm-worker latency on a matched edit/source pair, including coarse proposal."""
import gc
import time
import cv2
import numpy as np
import torch
from PIL import Image,ImageOps
from research.phase5b4.geometry import focused,mosaic,restore,windows
from scripts.phase5b4_inputs import OUT,PRIOR,read,save,checked
from scripts.phase5b4_run import cancelled
from scripts.phase5b_factorial import load
from scripts.phase5b4_score import arrays


def main():
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    cases=read(OUT/"cases.json")
    family=next(r["family"] for r in cases if r["cohort"]=="CocoGlide")
    samples=[r for r in cases if r["family"]==family and r["cohort"]=="CocoGlide"]
    rows=[]
    for model in ["trufor","fused_sofake"]:
        baseline=read(PRIOR/(model+"-maps.json"))
        recs=list(read(OUT/(model+"-index.json")).values())
        clock=time.perf_counter()
        net=load(model)
        load_s=time.perf_counter()-clock
        try:
            for c in samples:
                key=c["sha256"]
                for arm in ["full","focus_one","exhaustive"]:
                    cancelled()
                    torch.cuda.reset_peak_memory_stats()
                    start=time.perf_counter()
                    checked(c["path"],key)
                    with Image.open(c["path"]) as im:
                        rgb=ImageOps.exif_transpose(im).convert("RGB")
                    full=restore(net.predict(rgb)["anomaly"],rgb.size)
                    boxes=windows(rgb.size,160,.25)
                    selected=[] if arm=="full" else ([boxes[focused(boxes,full)]] if arm=="focus_one" else boxes)
                    parts=[]
                    for box in selected:
                        cancelled()
                        parts.append((box,net.predict(rgb.crop(box))["anomaly"]))
                    if parts:
                        fine,coverage,_=mosaic(rgb.size,parts)
                        field=np.where(coverage>0,np.maximum(full,fine),full)
                    else:
                        field=full
                    torch.cuda.synchronize()
                    elapsed=time.perf_counter()-start
                    archived=restore(arrays(baseline[key])["anomaly"],rgb.size)
                    cached=[(r["box"],arrays(r)["anomaly"]) for r in recs if r["key"]==key and r["scale"]=="tiles"
                            and tuple(r["box"]) in selected]
                    if cached:
                        ref,cov,_=mosaic(rgb.size,cached)
                        archived=np.where(cov>0,np.maximum(archived,ref),archived)
                    delta=float(np.max(np.abs(field-archived)))
                    rows.append(dict(key=key,family=family,model=model,arm=arm,tile_count=len(parts),load_s=load_s,
                        end_to_end_s=elapsed,max_response_delta=delta,allocated=torch.cuda.max_memory_allocated(),
                        reserved=torch.cuda.max_memory_reserved()))
                    save(OUT/"direct-timing.json",rows)
        finally:
            net.offload()
            del net
            gc.collect()
            torch.cuda.empty_cache()


if __name__=="__main__":
    main()

