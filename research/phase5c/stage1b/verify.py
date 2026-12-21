"""Verify the fixed public inventory and offline replay. Never enumerate private intake."""
import argparse
import json

from research.phase5c.stage1.acquire import OUT as PRIOR
from .acquire import OUT,BASE,DATA,ROOT,fetch,read,save,sha
from .study import asset_path,public_study


def transfers():
    files=[BASE/"cm.tar.prefix.receipt"]
    for folder in ("mb-first","mb","coco","terms","credits"):
        files.extend(sorted((BASE/folder).glob("*.receipt")))
    result={}
    for receipt in files:
        data=receipt.with_suffix("")
        meta=read(receipt)
        if sha(data)!=meta["sha256"]:raise ValueError("transfer mismatch: "+data.name)
        result[data.relative_to(ROOT).as_posix()]={**meta,"size_bytes":data.stat().st_size}
    return result


def main(seal=False):
    transfer=transfers()
    if seal:save(OUT/"transfers.json",transfer)
    elif read(OUT/"transfers.json")!=transfer:raise ValueError("transfer inventory changed")
    for row in read(OUT/"assets.json"):asset_path(row)
    for name,data in public_study().items():
        if read(OUT/name)!=data:raise ValueError("offline replay mismatch: "+name)
    paths=list(OUT.parent.glob("*.py"))+[p for p in OUT.iterdir() if p.is_file() and p.name!="integrity.json"]
    paths += [ROOT/"tests/test_phase5c_stage1b.py",ROOT/"PHASE_5C_STAGE1B_REPORT.md",
              ROOT/"PHASE_5C_EVALUATION_PROTOCOL.md",PRIOR/"integrity.json",PRIOR/"CUSTODY.md"]
    files={p.relative_to(ROOT).as_posix():sha(p) for p in paths}
    if seal:save(OUT/"integrity.json",files)
    elif read(OUT/"integrity.json")!=files:raise ValueError("package digest mismatch")
    print(len(files),"sealed files;",len(transfer),"verified transfers; offline replay matched")


def restore():
    manifest=OUT/"transfers.json"
    if read(OUT/"integrity.json")[manifest.relative_to(ROOT).as_posix()]!=sha(manifest):
        raise ValueError("transfer manifest digest mismatch")
    for name,r in read(manifest).items():
        path=(ROOT/name).resolve()
        if not path.is_relative_to(BASE.resolve()):raise ValueError("unexpected transfer root")
        fetch(path.relative_to(DATA).as_posix(),r["url"],r["size_bytes"],r["sha256"],r["span"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seal",action="store_true")
    parser.add_argument("--restore",action="store_true")
    args=parser.parse_args()
    if args.restore:restore()
    else:main(args.seal)
