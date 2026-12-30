"""Stream release bytes from local storage without downloading or loading a model."""
import hashlib
from pathlib import Path
from huggingface_hub import try_to_load_from_cache
from src.models.catnet import FILES
from src.models.fused import SEMANTIC_SHA
from src.models.detectivesam import SAM_SHA
from .evidence import ROOT,OUT,read,save


def verify_weight(path,expected):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for buf in iter(lambda:f.read(4*1024**2),b""):
            h.update(buf)
    if h.hexdigest()!=expected:
        raise ValueError("checkpoint bytes differ: "+str(path))
    return h.hexdigest()


def main():
    candidates=read(OUT/"registry.json")
    pins={k:v for r in candidates for k,v in r["pins"].items()}
    paths={"trufor":"trufor/model.safetensors","catnet":"catnet/model.safetensors",
           "sota_top":"detectivesam/checkpoints/detective_sam_sota.pth","fused_sofake":"fused/fused_sofake.pth",
           "fused_opensdi":"fused/fused_opensdi.pth"}
    parts=[(h,ROOT/"checkpoints"/p,pins[h]["checkpoint"]) for h,p in paths.items()]
    parts.extend([("FUSED semantic",ROOT/"checkpoints/fused/model.safetensors",SEMANTIC_SHA),
                  ("SAM backbone",ROOT/"checkpoints/detectivesam/sam2configs/sam2.1_hiera_base_plus.pt",SAM_SHA)])
    for name,expected in FILES.items():
        if name!="model.safetensors":
            parts.append(("CAT-Net auxiliary",ROOT/"checkpoints/catnet"/name,expected))
    for model,pin in pins.items():
        if model in paths:continue
        for fname,spec in pin["files"].items():
            if len(spec["digest"])!=64:continue
            path=(ROOT/model/fname if model.startswith("checkpoints/") else
                  try_to_load_from_cache(model,fname,revision=pin["revision"]))
            parts.append((model+"/"+fname,path,spec["digest"]))
    results=[]
    for name,path,expected in parts:
        present=isinstance(path,(str,Path)) and Path(path).is_file()
        results.append(dict(asset=name,expected_sha256=expected,
                            status="verified bytes" if present and verify_weight(path,expected) else "release pin only; unavailable locally"))
    save("checkpoint-audit.json",results)
    print(len(results),"release files;",sum(r["status"]=="verified bytes" for r in results),"verified locally")


if __name__=="__main__":
    main()
