"""Bounded CUDA trace of frozen OpenSDID, saving hashes only."""
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
os.environ["HF_HUB_OFFLINE"]=os.environ["TRANSFORMERS_OFFLINE"]="1"
from PIL import Image,ImageOps
import torch
from src.models.fused import FusedDetector


def trace(raw):
    digest=lambda data:hashlib.sha256(data).hexdigest()
    image=ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
    rows=[]
    def record(name,x):
        if isinstance(x,torch.Tensor):
            rows.append([name,str(x.dtype),list(x.shape),digest(x.detach().contiguous().cpu().numpy().tobytes())])
    start=time.perf_counter()
    detector=FusedDetector("opensdi","cuda")
    loaded=time.perf_counter()
    detector.model.to("cuda")
    torch.cuda.synchronize()
    transfer=time.perf_counter()-loaded
    detector.model.register_forward_pre_hook(lambda _,xs:record("input",xs[0]))
    for name,module in detector.model.named_modules():
        if name and not list(module.children()):
            def capture(layer,args,out,label=name):
                if args:
                    record(label+".in",args[0])
                    record(label+".out",out)
            module.register_forward_hook(capture)
    out=detector.predict(image)
    return dict(input=digest(raw),pixels=digest(image.tobytes()),torch=torch.__version__,
                cudnn=torch.backends.cudnn.version(),load=loaded-start,transfer=transfer,
                score=out["score"],rows=rows)


if __name__=="__main__":
    if "--stdin" in sys.argv:
        print(json.dumps(trace(sys.stdin.buffer.read())))
    else:
        from scripts.smoke_phase64 import sample
        import subprocess
        raw=sample()[1]
        root=Path("performance/phase641")
        root.mkdir(exist_ok=True,parents=True)
        for mode in ("native","linux"):
            dest=root/(mode+("-no-lt.json" if mode=="linux" and "--no-lt" in sys.argv else "-full.json"))
            if dest.exists():
                continue
            if mode=="native":
                result=trace(raw)
                torch.cuda.empty_cache()
            else:
                data=subprocess.check_output(["docker","run","--rm","-i","--network","none","--read-only",
                    "--gpus","1",*(["-e","DISABLE_ADDMM_CUDA_LT=1"] if "--no-lt" in sys.argv else []),"-e","OMP_NUM_THREADS=4","--tmpfs","/tmp","-v","jane641_checkpoints:/app/checkpoints:ro",
                    "-v",str(Path(__file__).resolve())+":/app/trace641.py:ro",
                    "jane-api:cuda-local","python","trace641.py","--stdin"],input=raw)
                result=json.loads(data.splitlines()[-1])
            dest.write_text(json.dumps(result,indent=2))
