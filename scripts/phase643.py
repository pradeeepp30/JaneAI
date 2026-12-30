"""Bounded offline CUDA experiment. Only the preselected Phase 5B development control."""
import ctypes, hashlib, json, os, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps

OUT=Path("performance/phase643")
BASE=Path("performance/phase642")
KEYS=("sota_top","fused_sofake","fused_opensdi")
INDEX=7
def read(p):
    return json.loads(p.read_text())

def save(p,data):
    p.write_text(json.dumps(data,indent=2,allow_nan=False))

def sha(b):
    return hashlib.sha256(b).hexdigest()

def worker(root,side):
    import torch, psutil
    from src.models.fused import FusedDetector
    from src.models.detectivesam import DetectiveSAM
    from deploy.telemetry import pressure
    torch.manual_seed(643)
    torch.cuda.init()
    mm=torch.backends.cuda.matmul
    proc=psutil.Process()
    versions=dict(torch=torch.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
        flash=torch.backends.cuda.flash_sdp_enabled(),workspace=os.getenv("CUBLAS_WORKSPACE_CONFIG"))
    for key,win,linux,fun,args in [
        ("runtime","cudart64_12.dll","libcudart.so.12","cudaRuntimeGetVersion",[]),
        ("driver_api","nvcuda.dll","libcuda.so.1","cuDriverGetVersion",[]),
        ("blas","cublas64_12.dll","libcublas.so.12","cublasGetVersion_v2",[ctypes.c_void_p(torch.cuda.current_blas_handle())])]:
        v=ctypes.c_int()
        assert getattr(ctypes.CDLL(win if os.name=="nt" else linux),fun)(*args,ctypes.byref(v))==0
        versions[key]=v.value
    p=root/"image"
    image=ImageOps.exif_transpose(Image.open(p)).convert("RGB")
    doc=dict(versions=versions,sha256=sha(p.read_bytes()),pixels=sha(image.tobytes()),models={})
    prior=root/f"{side}.json"
    if prior.exists():
        old=read(prior)
        if any(old[k]!=doc[k] for k in ("versions","sha256","pixels")):
            raise ValueError("Cannot resume a different environment or input")
        doc=old
    def record(label,a):
        if isinstance(a,torch.Tensor):
            z=a.detach().contiguous().cpu().numpy()
            trace.append([label,str(z.dtype),list(z.shape),sha(z.tobytes()),torch.is_autocast_enabled()])
        elif isinstance(a,(tuple,list)):
            for i,t in enumerate(a):record(label+f"/{i}",t)
    for key in KEYS:
        if key in doc["models"]:continue
        print(side,key,flush=True)
        start=time.perf_counter()
        detector=DetectiveSAM() if key=="sota_top" else FusedDetector(key[6:])
        model=detector.model.to("cuda")
        torch.cuda.synchronize()
        row=doc["models"][key]=dict(load_transfer=time.perf_counter()-start)
        trace=[]
        probes=[]
        handles=[]
        def hook(label):
            def collect(m,a,y):
                record(label+".in",a)
                record(label+".out",y)
                if isinstance(m,torch.nn.Linear) and ("qkv" in label or "fc1" in label) and label not in probes and len(probes)<5:
                    probes.append(label)
                    with torch.autocast("cuda",enabled=False):
                        ref=torch.nn.functional.linear(a[0].float(),m.weight.float(),m.bias.float() if m.bias is not None else None)
                    row.setdefault("fp32",{})[label]=dict(max_error=float((ref-y.float()).abs().max()),sha=sha(ref.cpu().numpy().tobytes()))
            return collect
        compact=side=="linux" and key.startswith("fused") and (root/"prefix.json").exists()
        for name,m in model.named_modules():
            if compact:break
            if not isinstance(m,torch.jit.ScriptModule) and not list(m.children()) and key!="fused_opensdi":
                handles.append(m.register_forward_hook(hook(name+" "+type(m).__name__)))
        for mode in ("trace","default","standard","deterministic"):
            if compact and mode in ("trace","deterministic"):continue
            mm.allow_fp16_reduced_precision_reduction=mode not in ("standard","deterministic")
            torch.use_deterministic_algorithms(mode=="deterministic")
            torch.cuda.reset_peak_memory_stats()
            start=time.perf_counter()
            try:
                pred=detector.predict(image)
                torch.cuda.synchronize()
                row[mode]=dict(seconds=time.perf_counter()-start,score=pred["score"],rss=proc.memory_info().rss,
                    peak=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),
                    cgroup=pressure(),tf32=mm.allow_tf32,cudnn_tf32=torch.backends.cudnn.allow_tf32)
                np.save(root/f"{side}-{key}-{mode}.npy",pred["anomaly"])
            except RuntimeError as exc:
                if mode!="deterministic":raise
                row[mode]=dict(error=str(exc).splitlines()[0][:250])
            if mode=="trace":
                for h in handles:h.remove()
                save(root/f"{side}-{key}.json",trace)
        torch.use_deterministic_algorithms(False)
        mm.allow_fp16_reduced_precision_reduction=True
        detector.offload()
        del detector,model
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        save(root/f"{side}.json",doc)

def main():
    r=read(BASE/"comparison.json")[INDEX]
    assert r["family"]=="coco:122896"
    src=next(x for x in read(Path("research/phase5b1/v1/controls.json"))["rows"]
             if x["split"]=="development" and x["sha256"]==r["sha256"] and x["family"]==r["family"])
    raw=Path(src["path"]).read_bytes()
    assert sha(raw)==r["sha256"]
    root=Path(tempfile.mkdtemp(prefix="jane643-"))
    print(root,flush=True)
    (root/"image").write_bytes(raw)
    os.environ.update(OMP_NUM_THREADS="4",CUBLAS_WORKSPACE_CONFIG=":4096:8")
    from scripts.guard643 import guarded
    guarded([sys.executable,"-m","scripts.phase643",str(root),"native"])
    linux(root)

def linux(root):
    from scripts.guard643 import guarded
    guarded(["docker","run","--network","none","--rm","--read-only","--tmpfs","/tmp","--memory","6656m",
        "--gpus","1","-e","OMP_NUM_THREADS=4","-e","CUBLAS_WORKSPACE_CONFIG=:4096:8","-v",
        "jane641_checkpoints:/app/checkpoints:ro","-v",str(root)+":/work","-v",str(Path(__file__).resolve())+
        ":/app/p.py:ro","jane-api:cuda-local","python","p.py","/work","linux"])

if __name__=="__main__":
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    if len(sys.argv)==1:main()
    else:worker(Path(sys.argv[1]),sys.argv[2])

