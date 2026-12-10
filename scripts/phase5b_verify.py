"""Final consistency check on the research artifacts and preserved originals."""
import json
import subprocess
from pathlib import Path
from scripts.phase5b_controls import DEST,OUT,ROOT,sha,save
from scripts.phase5_run import record_digest


def main():
    intake=json.loads((DEST/"manifest.json").read_text())["families"]
    count=0
    for family in intake:
        for item in family["assets"].values():
            assert sha((ROOT/item["path"]).read_bytes())==item["sha256"]
            count+=1
    rows=json.loads((OUT/"controls.json").read_text())["rows"]
    index={(r["family"],r["role"],r["arm"]):r for r in rows}
    assert len(index)==170
    for r in rows:
        assert sha((ROOT/r["path"]).read_bytes())==r["sha256"]
    spec=json.loads((OUT/"worker-spec.json").read_text())
    exp=sha(json.dumps(spec,sort_keys=True).encode())
    for name,digest in spec["files"].items():
        assert sha((ROOT/name).read_bytes())==digest
    output=list((OUT/"worker").glob("*.json"))
    assert len(output)==102
    for p in output:
        r=json.loads(p.read_text())
        ref=index[r["family"],r["role"],r["arm"]]
        assert r["experiment"]==exp and record_digest(r)==r["record_sha256"] and r["sha256"]==ref["sha256"]
    subprocess.run(["git","diff","--quiet","v0.4.0","--","config","src/models"],check=True)
    snap={}
    for p in sorted(OUT.rglob("*")):
        if p.is_file() and p.name!="verification.json":
            snap[p.relative_to(OUT).as_posix()]=sha(p.read_bytes())
    save(OUT/"verification.json",dict(input_digests=count,control_rows=len(rows),worker_records=len(output),
         worker_experiment=exp,experiment_files=len(spec["files"]),frozen_git_comparison="clean",artifacts=snap))
    print(count,len(rows),len(output),"verified")

if __name__=="__main__":
    main()
