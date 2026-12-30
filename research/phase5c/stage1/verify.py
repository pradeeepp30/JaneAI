"""Check the sealed public intake. Private custody is outside these directories."""
import argparse
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from . import inventory
from .acquire import OUT, ROOT, DATA, read, save, sha
from .governance import staging_path,validate

INPUTS=("traditional-intake.json","camera-intake.json","coco-lineage.json")
OUTPUTS=("rights.json","assets.json","family-links.json","overlap.json","mask-audit.json",
         "admission.json","partitions.json","enrollment.json")


def receipts():
    result={}
    # Enumerate only explicitly named public transfer-cache directories.
    for name in ("camera","coco","cg"):
        for p in sorted((DATA/name).rglob("*.receipt")):
            meta=read(p)
            content=p.with_suffix("")
            if sha(content)!=meta["sha256"]:raise ValueError("transfer cache mismatch: "+p.name)
            result[content.relative_to(ROOT).as_posix()]={**meta,"bytes":content.stat().st_size}
    return result


def verify(seal=False):
    transfer=receipts()
    if seal:save(OUT/"transfers.json",transfer)
    elif transfer!=read(OUT/"transfers.json"):raise ValueError("transfer inventory mismatch")
    rows=read(OUT/"assets.json")
    validate(rows)
    for r in rows:
        if sha(staging_path(ROOT,r))!=r["sha256"]:raise ValueError("asset changed")
    for r in read(OUT/"camera-intake.json")["assets"]:
        if transfer[r["exif_path"]]["sha256"]!=r["exif_sha256"]:raise ValueError("camera metadata changed")
    with TemporaryDirectory() as tmpdir:
        tmp=Path(tmpdir)
        for name in INPUTS:copyfile(OUT/name,tmp/name)
        try:
            inventory.OUT=tmp
            inventory.main()
        finally:inventory.OUT=OUT
        for name in OUTPUTS:
            if sha(tmp/name)!=sha(OUT/name):raise ValueError("replay mismatch: "+name)
    files=[p for p in OUT.iterdir() if p.is_file() and p.name!="integrity.json"]
    files+=list(OUT.parent.glob("*.py"))
    files += [ROOT/"tests/test_phase5c_stage1.py",ROOT/"PHASE_5C_EVALUATION_PROTOCOL.md",
              ROOT/"research/phase5b7/v1/integrity.json",ROOT/"PHASE_5C_STAGE1_REPORT.md"]
    digests={p.relative_to(ROOT).as_posix():sha(p) for p in files}
    if seal:save(OUT/"integrity.json",digests)
    elif digests!=read(OUT/"integrity.json"):raise ValueError("package seal mismatch")
    print(len(digests),"sealed files;",len(rows),"asset records;",len(transfer),"verified transfers")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seal",action="store_true")
    verify(parser.parse_args().seal)
