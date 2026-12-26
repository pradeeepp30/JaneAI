"""Create immutable, model-only Docker volumes from a local authorized cache."""
import os
import json
from pathlib import Path
import shutil
import subprocess
import sys
from deploy.readiness import PINS,verify

VOLUMES={"hub":"jane641_hub","checkpoints":"jane641_checkpoints"}


def copy_models():
    errors=[]
    for name,entry in PINS.items():
        kind,relative=name.split("/",1)
        source=Path("/input")/name
        dest=Path("/output")/name
        try:
            if not dest.exists():
                root=Path("/input")/kind
                if kind=="hub":
                    root=root/relative.split("/")[0]
                if not source.resolve(strict=True).is_relative_to(root):
                    raise ValueError("out-of-tree link")
                dest.parent.mkdir(parents=True,exist_ok=True)
                tmp=dest.with_suffix(dest.suffix+".part")
                with source.open("rb") as src,tmp.open("xb") as out:
                    shutil.copyfileobj(src,out,4<<20)
                try:
                    verify(tmp,entry)
                    tmp.rename(dest)
                finally:
                    tmp.unlink(missing_ok=True)
            else:
                verify(dest,entry)
            print("verified",name,flush=True)
        except (ValueError,OSError) as error:
            print(entry["role"],name,error,flush=True)
            if entry["role"]=="required":
                errors.append(name)
    if errors:
        raise SystemExit("Provisioning incomplete: "+str(errors))


def provision():
    cmd=["docker","run","--rm","--pull","never","--network","none","--read-only",
         "--user","0:0","--cap-drop","ALL","--security-opt","no-new-privileges"]
    for kind,name in VOLUMES.items():
        if subprocess.check_output(["docker","ps","-q","--filter","volume="+name]).strip():
            raise RuntimeError("Stop users of "+name+" before provisioning")
        subprocess.run(["docker","volume","create",name],check=True)
        cmd.extend(["-v",name+":/output/"+kind])
    hub=Path(os.environ.get("JANE_HUB",Path.home()/".cache/huggingface/hub"))
    models=Path(os.environ.get("JANE_CHECKPOINTS","checkpoints"))
    for folder in sorted({"/".join(k.split("/")[:2]) for k in PINS}):
        kind,repo=folder.split("/")
        path=(hub if kind=="hub" else models)/repo
        if path.is_dir():
            cmd.extend(["-v",str(path.resolve())+":/input/"+folder+":ro"])
    for file in ["provision.py","readiness.py","models.lock.json"]:
        cmd.extend(["-v",str(Path(__file__).resolve().with_name(file))+":/app/deploy/"+file+":ro"])
    subprocess.run(cmd+["jane-api:cpu-local","python","-m","deploy.provision","--inside"],check=True)


if __name__=="__main__":
    if sys.argv[1:]==["--inside"] and Path("/output/hub").is_dir():
        copy_models()
    else:
        provision()
