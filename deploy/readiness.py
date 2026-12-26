"""Read-only admission checks for the pinned offline Linux model volumes."""
import hashlib
import json
import os
from pathlib import Path

PINS=json.loads(Path(__file__).with_name("models.lock.json").read_text())


def verify(path, entry):
    size=path.stat().st_size
    if size!=entry["size"]:
        raise ValueError("size mismatch")
    h=hashlib.sha1(f"blob {size}\0".encode()) if len(entry["digest"])==40 else hashlib.sha256()
    with path.open("rb") as f:
        while chunk:=f.read(4<<20):
            h.update(chunk)
    if h.hexdigest()!=entry["digest"]:
        raise ValueError("digest mismatch")


def audit(roots,pins=PINS):
    rows=[]
    for name,entry in pins.items():
        kind,relative=name.split("/",1)
        root=roots[kind].resolve()
        path=root/relative
        try:
            if not path.resolve(strict=True).is_relative_to(root):
                raise ValueError("external link")
            verify(path,entry)
            status="ready"
        except (OSError,ValueError) as error:
            status=error.strerror if isinstance(error,OSError) else str(error)
        rows.append(dict(file=name,role=entry["role"],status=status,symlink=path.is_symlink()))
    return rows


def check():
    if any(os.getenv(k)!="1" for k in ("HF_HUB_OFFLINE","TRANSFORMERS_OFFLINE")):
        raise RuntimeError("Offline environment required")
    rows=audit(dict(hub=Path(os.environ["HF_HUB_CACHE"]),checkpoints=Path("/app/checkpoints")))
    for row in rows:
        if row["status"]!="ready":
            print(row["role"],row["file"],row["status"],"Check the pinned cache and rerun offline provisioning.")
    if any(r["role"]=="required" and r["status"]!="ready" for r in rows):
        raise RuntimeError("Required models unavailable. Run python -m deploy.provision before startup.")
    return rows


if __name__=="__main__":
    print(json.dumps(check()))
