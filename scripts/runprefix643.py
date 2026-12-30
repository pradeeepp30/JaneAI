"""Thermally bounded Linux encoder diagnostic."""
from scripts.guard643 import guarded
from scripts.phase643 import OUT,read,save
import sys
from pathlib import Path
root=Path(sys.argv[1]).resolve()
guarded(["docker","run","--rm","--network","none","--gpus","1","--memory","6656m","--read-only","--tmpfs","/tmp",
         "-e","CUBLAS_WORKSPACE_CONFIG=:4096:8","-e","OMP_NUM_THREADS=4","-v","jane641_checkpoints:/app/checkpoints:ro",
         "-v",str(root)+":/work","-v",str(Path(__file__).with_name("prefix643.py").resolve())+":/app/prefix.py:ro",
         "jane-api:cuda-local","python","prefix.py"])
result=read(root/"prefix.json")
result["native_fp32"]=read(root/"native.json")["models"]["fused_sofake"]["fp32"]["encoder.blocks3.0.mlp.fc1 Linear"]
save(OUT/"sofake-prefix.json",result)
