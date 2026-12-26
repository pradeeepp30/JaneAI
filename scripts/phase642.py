"""Offline paired local-stack benchmark. Only Phase 5B development controls."""
import os, sys, gc, json, hashlib, time, subprocess, tempfile, ctypes
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps

OUT=Path("performance/phase642")
STREAMS=("fused_opensdi","fused_sofake","trufor","sota_top")
clock=time.perf_counter
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def select():
    from src.models.edit_ensemble import read_edit_ensemble,apply_edit_review
    profile=read_edit_ensemble()
    data=[r for r in json.loads(Path("research/phase5b1/v1/controls.json").read_text())["rows"]
          if r["split"]=="development" and r["arm"] in ("500_jpeg","500_png","1024_jpeg","1024_png")]
    cache={k:json.loads(Path(f"research/phase5b2/v1/{k}.json").read_text()) for k in STREAMS}
    control=json.loads(Path("performance/phase641/cuda.json").read_text())["input"]
    def distance(r):
        if r["sha256"]==control:return -1
        if any(r["sha256"] not in v for v in cache.values()):return 1
        return abs(apply_edit_review({k:v[r["sha256"]]["score"] for k,v in cache.items()},profile)[0]-.5)
    pool=sorted(data,key=distance)
    result=[]
    for fam in (None,"coco:393224","coco:399759","coco:341070",None,None,None,None,None,None):
        r=next(x for x in pool if (not fam or x["family"]==fam and x["role"]=="edit")
               and x["family"] not in {a["family"] for a in result}
               and sum(a["format"]==x["format"] for a in result)<5)
        result.append(r)
    return result

def probe(layer,x,y,path,doc):
    import torch
    mm=torch.backends.cuda.matmul
    doc["projection"]=dict(shape=list(x.shape),stride=list(x.stride()),autocast=torch.is_autocast_enabled(),
        tf32=mm.allow_tf32,cudnn_tf32=torch.backends.cudnn.allow_tf32,reduced=mm.allow_fp16_reduced_precision_reduction)
    views=dict(x=x,w=layer.weight,b=layer.bias,actual=y)
    old=mm.allow_fp16_reduced_precision_reduction
    try:
        for key,flag in (("repeat",old),("no_reduction",False)):
            mm.allow_fp16_reduced_precision_reduction=flag
            views[key]=torch.nn.functional.linear(x,layer.weight,layer.bias)
        with torch.autocast("cuda",enabled=False):
            views["explicit"]=torch.nn.functional.linear(x.half(),layer.weight,layer.bias)
            views["fp32_control"]=torch.nn.functional.linear(x.float(),layer.weight.float(),layer.bias.float()).half()
    finally:
        mm.allow_fp16_reduced_precision_reduction=old
    np.savez(path,**{k:v.detach().cpu().numpy() for k,v in views.items()})

def worker(root,side):
    import torch,psutil
    from deploy import telemetry
    from src.models import fused
    from src.models.detectivesam import DetectiveSAM
    from src.models.localization import load_trufor
    from src.models.edit_ensemble import read_edit_ensemble,apply_edit_review
    profile=read_edit_ensemble()
    proc=psutil.Process()
    torch.cuda.init()
    doc=dict(torch=torch.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
             gpu=torch.cuda.get_device_name(),profile=profile["profile_id"],runs={})
    lib=ctypes.CDLL("cublas64_12.dll" if os.name=="nt" else "libcublas.so.12")
    version=ctypes.c_int()
    if lib.cublasGetVersion_v2(ctypes.c_void_p(torch.cuda.current_blas_handle()),ctypes.byref(version))==0:
        doc["cublas"]=version.value
    rows=json.loads((root/"inputs.json").read_text())
    sha=fused.sha256_file
    def timed(p):
        t=clock()
        h=sha(p)
        checks[p.name]=clock()-t
        return h
    fused.sha256_file=timed
    for k in STREAMS:
        print(side,k,flush=True)
        checks={}
        before=proc.io_counters().read_bytes
        t=clock()
        model=(fused.FusedDetector(k[6:]) if k.startswith("fused") else
               DetectiveSAM() if k=="sota_top" else load_trufor("cuda"))
        d=doc["runs"][k]=dict(load=clock()-t,checks=checks,read_bytes=proc.io_counters().read_bytes-before,items=[])
        if k=="fused_opensdi":
            handle=model.model.get_submodule("encoder.blocks3.0.mlp.fc1").register_forward_hook(
                lambda m,a,y:probe(m,a[0],y,root/(side+".npz"),doc))
        for i,r in enumerate(rows):
            p=root/str(i)
            assert digest(p)==r["sha256"]
            with Image.open(p) as im:image=ImageOps.exif_transpose(im).convert("RGB")
            torch.cuda.reset_peak_memory_stats()
            t=clock()
            model.model.to("cuda")
            torch.cuda.synchronize()
            transfer=clock()-t
            t=clock()
            out=model.predict(image)
            torch.cuda.synchronize()
            elapsed=clock()-t
            if k=="fused_opensdi" and not i:handle.remove()
            np.save(root/f"{side}-{k}-{i}.npy",out["anomaly"])
            telemetry.sample(root)
            s=telemetry.snapshot()
            d["items"].append(dict(score=float(out["score"]),seconds=elapsed,transfer=transfer,
                peak=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),
                rss=proc.memory_info().rss,resources=s["resources"]))
            model.offload()
        del model
        gc.collect()
        torch.cuda.empty_cache()
        (root/(side+".json")).write_text(json.dumps(doc))
    doc["fusion"]=[]
    for i in range(len(rows)):
        score,branches,_=apply_edit_review({k:d["items"][i]["score"] for k,d in doc["runs"].items()},profile)
        doc["fusion"].append(dict(score=score,review=any(b["review_required"] for b in branches.values())))
    (root/(side+".json")).write_text(json.dumps(doc,indent=2))

if __name__=="__main__":
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    if len(sys.argv)>1:
        worker(Path(sys.argv[1]),sys.argv[2])
    else:
        root=Path(tempfile.mkdtemp(prefix="jane642-"))
        print(root,flush=True)
        rows=select()
        for i,r in enumerate(rows):
            p=Path(r["path"])
            assert digest(p)==r["sha256"]
            (root/str(i)).write_bytes(p.read_bytes())
        (root/"inputs.json").write_text(json.dumps([{k:r[k] for k in ("family","arm","role","sha256")} for r in rows]))
        for side in ("native","linux"):
            cmd=([sys.executable,"-m","scripts.phase642",str(root),side] if side=="native" else
                 ["docker","run","--rm","--network","none","--read-only","--tmpfs","/tmp","--memory","6656m","--gpus","1",
                  "-e","OMP_NUM_THREADS=4","-v","jane641_checkpoints:/app/checkpoints:ro","-v",str(root)+":/work",
                  "-v",str(Path(__file__).resolve())+":/app/p.py:ro","jane-api:cuda-local","python","p.py","/work",side])
            subprocess.run(cmd,check=True)
