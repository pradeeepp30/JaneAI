"""Bounded model-major compression experiment, isolated from the production worker."""
import argparse
import gc
import io
import json
import time
from pathlib import Path
import cv2
import numpy as np
import PIL
from PIL import Image, JpegImagePlugin,features
import psutil
import torch
from scripts.phase5b2_policies import OUT,ROOT,read5b1,save,sha
from scripts.phase5b_factorial import load,NAMES
from scripts.phase5_run import record_digest
from src.models.catnet import run_catnet
from src.models.edit_ensemble import read_edit_ensemble,apply_edit_review

CONDS=[(500,q,2,False) for q in (50,75,85,95)]+[(500,85,0,False),(500,75,2,True),(500,None,0,False),(384,85,2,False)]


def transform(original,side,q,sub,double):
    with Image.open(io.BytesIO(original)) as src:
        im=src.convert("RGB")
    w,h=im.size
    im=im.resize((max(1,round(w*side/max(w,h))),max(1,round(h*side/max(w,h)))),Image.Resampling.LANCZOS)
    im.info.clear()
    def jpg(img,quality):
        b=io.BytesIO()
        img.save(b,"JPEG",quality=quality,subsampling=sub,progressive=False,optimize=False)
        return b.getvalue()
    if double:
        with Image.open(io.BytesIO(jpg(im,95))) as intermediate:im=intermediate.convert("RGB")
    if q is not None:return jpg(im,q)
    b=io.BytesIO();im.save(b,"PNG",compress_level=6);return b.getvalue()


def region_features(field,reliability=None):
    if field.ndim!=2 or not np.isfinite(field).all() or field.min()<0 or field.max()>1:
        raise ValueError("Invalid localization response")
    member=(field>=.5).astype("uint8")
    n,_,stats,_=cv2.connectedComponentsWithStats(member,connectivity=8)
    k=max(1,int(np.ceil(field.size*.01)))
    result=dict(mean=float(field.mean()),max=float(field.max()),top1=float(np.partition(field.ravel(),-k)[-k:].mean()),
                area=float(member.mean()),components=n-1,largest=float(stats[1:,-1].max()/field.size) if n>1 else 0.)
    if reliability is not None:
        if reliability.shape!=field.shape or not np.isfinite(reliability).all() or reliability.min()<0 or reliability.max()>1:
            raise ValueError("Incompatible reliability")
        result["reliable_mean"]=float((field*reliability).sum()/reliability.sum()) if reliability.sum()>0 else None
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--run-experimental",action="store_true")
    if not parser.parse_args().run_experimental:parser.error("Explicit research opt-in required")
    rows=read5b1("controls.json")["rows"]
    fam=list(dict.fromkeys(r["family"] for r in rows))[::5]
    cases=[]; payload={}
    for r in rows:
        if r["arm"]!="native" or r["family"] not in fam:continue
        data=(ROOT/r["path"]).read_bytes()
        if sha(data)!=r["sha256"]:raise ValueError("Original changed")
        for side,q,sub,double in CONDS:
            b=transform(data,side,q,sub,double)
            key=sha(b);payload[key]=b
            with Image.open(io.BytesIO(b)) as im:
                cases.append(dict(family=r["family"],role=r["role"],parent=r["sha256"],sha256=key,
                  condition=f"{side}-{q}-{sub}-{int(double)}",format=im.format,source_size=r["size"],size=im.size,
                  side=side,quality=q,subsampling=JpegImagePlugin.get_sampling(im) if q else None,
                  quantization=getattr(im,"quantization",None),first_jpeg_quality=95 if double else None,
                  request_mask="not scored; no verified reference"))
    if sum(map(len,payload.values()))>32*1024**2:raise ValueError("Encoded study input budget exceeded")
    protocol=OUT/"EXPERIMENT_PROTOCOL.md"
    spec=dict(cases=cases,protocol=sha(protocol.read_bytes()),runner=sha(Path(__file__).read_bytes()),
              stage1=sha((ROOT/"research/phase5b1/v1/verification.json").read_bytes()),pillow=PIL.__version__,
              jpeg=features.version("jpg"),torch=torch.__version__,gpu=torch.cuda.get_device_name())
    save(OUT/"gpu-manifest.json",spec)
    sig=record_digest(spec);torch.set_num_threads(4);torch.manual_seed(2028);cv2.setNumThreads(1)
    for name in [*NAMES,"catnet"]:
        dest=OUT/(name+".json"); records=json.loads(dest.read_text()) if dest.exists() else {}
        network=None; captured={}
        def hook(module,args,res):
            t=res["cls_logits"].detach()
            captured.update(dtype=str(t.dtype),logits=t.float().cpu().flatten().tolist())
        for r in cases:
            key=r["sha256"]
            if key in records:
                old=records[key]
                if old["experiment"]!=sig or old["digest"]!=record_digest({k:v for k,v in old.items() if k!="digest"}):raise ValueError("Invalid cached forward")
                continue
            rec=dict(experiment=sig,input=key,status="unsupported",score=None)
            if name!="catnet" or r["format"]=="JPEG":
                if name!="catnet" and network is None:
                    network=load(name)
                    if name=="fused_sofake":network.model.register_forward_hook(hook)
                torch.cuda.reset_peak_memory_stats()
                t=time.perf_counter()
                try:
                    with Image.open(io.BytesIO(payload[key])) as im:
                        result=run_catnet(payload[key],"cuda",lambda:None)[0] if name=="catnet" else network.predict(im.convert("RGB"))
                    torch.cuda.synchronize()
                    seconds=time.perf_counter()-t
                    ft=time.perf_counter()
                    rec.update(status="completed",score=result.get("score"),native_map_hw=list(result["anomaly"].shape),
                               analyzed_size=result.get("analyzed_size"),features=region_features(result["anomaly"],result.get("reliability")),
                               seconds=seconds,feature_seconds=time.perf_counter()-ft,
                               peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),
                               rss=psutil.Process().memory_info().rss)
                    if captured:rec.update(captured)
                except (RuntimeError,ValueError,OSError) as error:rec.update(status="failed",error=str(error)[:350])
            rec["digest"]=record_digest(rec);records[key]=rec;save(dest,records)
        if network:network.offload()
        del network;gc.collect();torch.cuda.empty_cache()
        print(name,len(records),flush=True)

if __name__=="__main__":main()
