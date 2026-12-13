"""Single-worker, resumable acquisition of genuine scale and crop responses."""
import gc
import io
import json
import platform
import sys
import time
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageOps, __version__ as pillow_version
import psutil
import torch
from research.phase5b4.geometry import windows
from scripts.phase5b4_inputs import CACHE, OUT, PRIOR, ROOT, checked, read, save, sha
from scripts.phase5b_factorial import load
from src.models.catnet import run_catnet


def canonical(obj):
    return sha(json.dumps(obj,sort_keys=True).encode())


def cancelled():
    if (CACHE/"CANCEL").exists():
        raise InterruptedError("Research cancellation requested")


def requests_for(model,size,fmt,cached,secondary,reg):
    w,h=size
    full=(0,0,w,h)
    if model=="catnet":
        yield "cat_full",full
        return
    if not cached:
        yield "full",full
    if model=="trufor" and max(size)>384:
        yield "lower384",full
    small=max(size)<=256
    side=reg["side_small" if small else "side_large"]
    scales=[("tiles",side,reg["overlap"])]
    if secondary:
        scales.extend([("more_overlap",side,reg["secondary_overlap"]),
                       ("larger_tile",reg["secondary_small" if small else "secondary_large"],reg["overlap"])])
    for label,side,overlap in scales:
        for box in windows(size,side,overlap,reg["max_tiles"]):
            yield label,box


def main():
    torch.set_num_threads(4)
    torch.manual_seed(2028)
    cv2.setNumThreads(1)
    reg=read(OUT/"registry.json")
    cases=read(OUT/"cases.json")
    dets={v["id"]:v for v in read(PRIOR/"detector-inventory.json")["detectors"]}
    env=dict(torch=torch.__version__,cuda=torch.version.cuda,device=torch.cuda.get_device_name(),
             python=sys.version,os=platform.platform(),numpy=np.__version__,opencv=cv2.__version__,pillow=pillow_version)
    spec=dict(env=env,registry=reg,cases=sha((OUT/"cases.json").read_bytes()),
        protocol=sha((OUT/"PROTOCOL.md").read_bytes()),prior=sha((PRIOR/"verification.json").read_bytes()),
        code={str(p.relative_to(ROOT)):sha(p.read_bytes()) for p in [Path(__file__).resolve(),
            ROOT/"research/phase5b4/geometry.py",ROOT/"scripts/phase5b4_inputs.py"]})
    spec_key=canonical(spec)
    save(OUT/"run-spec.json",spec)
    family=next(c["family"] for c in cases if c["cohort"]=="CocoGlide")
    for name in ["trufor","fused_sofake","catnet"]:
        prior=read(PRIOR/(name+"-maps.json"))
        index=OUT/(name+"-index.json")
        records=read(index) if index.exists() else {}
        net=None
        load_s=None
        try:
            for case in cases:
                key=case["sha256"]
                raw=checked(case["path"],key)
                with Image.open(io.BytesIO(raw)) as im:
                    fmt,encoded,orient=im.format,im.size,im.getexif().get(274,1)
                    rgb=ImageOps.exif_transpose(im).convert("RGB")
                size=rgb.size
                if size[0]*size[1]>reg["max_pixels"]:
                    raise ValueError("Research pixel budget exceeded")
                for arm,box in requests_for(name,size,fmt,key in prior,case["family"]==family,reg):
                    cancelled()
                    identity=dict(key=key,model=name,scale=arm,box=box,spec=spec_key,
                        revision=dets[name]["model_revision"],checkpoint=dets[name]["checkpoint_digest"],
                        precision="published wrapper defaults",size=size,encoded=encoded,orientation=orient)
                    rid=canonical(identity)
                    if rid in records:
                        old=records[rid].copy()
                        if old.pop("digest")!=canonical(old):
                            raise ValueError("Invalid cached record")
                        if old.get("path"):
                            checked(old["path"],old["sha256"])
                        if old["status"]!="failed":
                            continue
                    rec=dict(**identity,padding=[0,0,0,0])
                    if name=="catnet" and fmt!="JPEG":
                        rec.update(status="unsupported_format",reason="Native JPEG coefficients required")
                    else:
                        try:
                            if name!="catnet" and net is None:
                                started=time.perf_counter()
                                net=load(name)
                                load_s=time.perf_counter()-started
                            torch.cuda.reset_peak_memory_stats()
                            t=time.perf_counter()
                            if name=="catnet":
                                result,_=run_catnet(raw,"cuda",cancelled,full_frame=True)
                                rec.update(windows=result["windows"],jpeg=result["jpeg_coefficients"])
                                iw,ih=result["windows"][0]["input_size"]
                                rec["padding"]=[0,0,iw-encoded[0],ih-encoded[1]]
                            else:
                                crop=rgb.crop(box)
                                result=net.predict(crop,max_side=384) if arm=="lower384" else net.predict(crop)
                            torch.cuda.synchronize()
                            fields={k:result[k] for k in ("anomaly","reliability") if k in result}
                            rec.update(seconds=time.perf_counter()-t,load_s=load_s,
                                input_size=result.get("analyzed_size") or rec["windows"][0]["input_size"],
                                response_size=fields["anomaly"].shape[::-1],allocated=torch.cuda.max_memory_allocated(),
                                reserved=torch.cuda.max_memory_reserved(),rss=psutil.Process().memory_info().rss)
                            path=CACHE/"native"/(rid+".npz")
                            path.parent.mkdir(parents=True,exist_ok=True)
                            tmp=path.with_suffix(".tmp")
                            with tmp.open("wb") as f:
                                np.savez_compressed(f,**fields)
                            tmp.replace(path)
                            rec.update(path=path.relative_to(ROOT).as_posix(),sha256=sha(path.read_bytes()),status="completed")
                        except (RuntimeError,ValueError,OSError) as e:
                            if isinstance(e,InterruptedError):
                                raise
                            rec.update(status="failed",reason=str(e))
                            if isinstance(e,torch.cuda.OutOfMemoryError):
                                torch.cuda.empty_cache()
                    rec["digest"]=canonical(rec)
                    records[rid]=rec
                    save(index,records)
        finally:
            if net is not None:
                net.offload()
            del net
            gc.collect()
            torch.cuda.empty_cache()
        print(name,len(records),flush=True)


if __name__=="__main__":
    main()

