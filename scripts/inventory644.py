"""Passive import inventory. Never create a CUDA context or execute a tensor op."""
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import platform
import sys

def inventory():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Mask CUDA devices before import")
    import torch
    import psutil
    def relevant(p):
        return p.name.lower().removeprefix("lib").startswith(
            ("torch_cuda","torch_cpu","c10_cuda","cudnn","cublas","cudart","nvcuda","cuda.so","nvrtc"))
    loaded={Path(m.path).resolve() for m in psutil.Process().memory_maps()
            if m.path and relevant(Path(m.path))}
    site=Path(torch.__file__).resolve().parent.parent
    paths=set(loaded)
    for folder in [site/"torch/lib",*(site/"nvidia").glob("*/lib")]:
        paths.update(p.resolve() for p in folder.iterdir() if relevant(p) and
                     (p.suffix==".dll" or ".so" in p.name) and p.is_file())
    files=[]
    for p in sorted(paths):
        if not p.is_file():continue
        with p.open("rb") as stream:
            digest=hashlib.file_digest(stream,"sha256").hexdigest()
        files.append(dict(path=str(p.relative_to(site)) if p.is_relative_to(site) else p.name,
                          mapped_after_import=p in loaded,size=p.stat().st_size,sha256=digest))
    cuda=torch.backends.cuda
    def flags():
        return dict(flash=cuda.flash_sdp_enabled(),efficient=cuda.mem_efficient_sdp_enabled(),
                    math=cuda.math_sdp_enabled(),reduced=cuda.matmul.allow_fp16_reduced_precision_reduction,
                    matmul_tf32=cuda.matmul.allow_tf32,cudnn_tf32=torch.backends.cudnn.allow_tf32,
                    deterministic=torch.are_deterministic_algorithms_enabled(),
                    autocast=torch.is_autocast_enabled(),autocast_dtype=str(torch.get_autocast_gpu_dtype()))
    profiles={}
    if torch.version.cuda:
        profiles["import"]=flags()
        with cuda.sdp_kernel(enable_flash=False,enable_math=True,enable_mem_efficient=True):
            profiles["no_flash"]=flags()
        with cuda.sdp_kernel(enable_flash=False,enable_math=False,enable_mem_efficient=True):
            profiles["efficient_only"]=flags()
        if flags()!=profiles["import"]:raise RuntimeError("Flags leaked")
    if torch.cuda.is_initialized():raise RuntimeError("Unexpected CUDA initialization")
    return dict(os=platform.system(),python=platform.python_version(),torch=torch.__version__,
        git=torch.version.git_version,compiled_cuda=torch.version.cuda,build=torch.__config__.show(),
        requirements=[x for x in md.requires("torch") or [] if any(
            k in x for k in ("cuda-runtime","cublas","cudnn"))],
        packages={d.name:d.version for d in md.distributions() if d.name.lower().startswith(
        ("nvidia-cuda-runtime","nvidia-cublas","nvidia-cudnn","torch","triton"))},
        flags=profiles,files=files,cuda_initialized=False)

if __name__=="__main__":
    if "--probe" in sys.argv:
        print(json.dumps(inventory()))
    else:
        import subprocess
        out=Path("performance/phase644")
        out.mkdir(exist_ok=True,parents=True)
        for target in ("native","cuda","cpu"):
            if target=="native":
                data=json.loads(subprocess.check_output([sys.executable,"-I",__file__,"--probe"],
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES="")))
            else:
                image=subprocess.check_output(["docker","image","inspect",f"jane-api:{target}-local",
                                               "--format","{{.Id}}"],text=True).strip()
                data=json.loads(subprocess.check_output(["docker","run","--rm","--pull","never",
                    "--runtime","runc","--network","none","--read-only","--tmpfs","/tmp","--cap-drop","ALL",
                    "--memory","2g","--cpus","2","-e","CUDA_VISIBLE_DEVICES=","-e","NVIDIA_VISIBLE_DEVICES=void",
                    "-v",str(Path(__file__).resolve())+":/probe.py:ro",image,"python","-I","/probe.py","--probe"]))
                data["image"]=image
            (out/f"{target}.json").write_text(json.dumps(data,indent=2))
            print(target,data["torch"],len(data["files"]))
