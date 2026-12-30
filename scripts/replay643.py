"""Run the bounded dispatch check on a Phase 6.4.3 scratch directory."""
from scripts.guard643 import guarded
from scripts.phase643 import OUT,read,save,linux
from scripts.compare642 import diff
import os,sys,numpy as np
from pathlib import Path
root=Path(sys.argv[1]).resolve()
os.environ.update(OMP_NUM_THREADS="4",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",CUBLAS_WORKSPACE_CONFIG=":4096:8")
script=Path(__file__).with_name("attention643.py").resolve()
guarded([sys.executable,"-m","scripts.attention643",str(root),"native"])
guarded(["docker","run","--rm","--network","none","--read-only","--tmpfs","/tmp","--gpus","1","--memory","6656m",
         "-e","CUBLAS_WORKSPACE_CONFIG=:4096:8","-v",str(root)+":/work","-v",str(script)+":/app/a.py:ro",
         "jane-api:cuda-local","python","a.py","/work","linux"])
report={s:read(root/f"{s}-attention.json") for s in ("native","linux")}
report["errors"]={m:diff(*(np.load(root/f"{s}-{m}.npy") for s in ("native","linux"))) for m in report["native"]}
OUT.mkdir(exist_ok=True,parents=True)
save(OUT/"attention.json",report)
if "--resume" in sys.argv:linux(root)
