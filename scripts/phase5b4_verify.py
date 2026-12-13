"""Check original bytes, signed run records, valid views, geometry, and frozen archives."""
import argparse
from pathlib import Path
import subprocess
import numpy as np
from scripts.phase5b4_inputs import OUT,CACHE,PRIOR,ROOT,read,save,checked,sha
from scripts.phase5b4_run import canonical,requests_for


def verify(seal=False):
    subprocess.run(["git","diff","--exit-code","v0.4.0","--","config","src/models"],check=True)
    previous=read(PRIOR/"verification.json")
    for path,digest in previous["artifacts"].items():
        checked(PRIOR/path,digest)
    for path,digest in previous["code"].items():
        checked(ROOT/path,digest)
    spec=read(OUT/"run-spec.json")
    for path,digest in spec["code"].items():
        checked(ROOT/path,digest)
    checked(OUT/"cases.json",spec["cases"])
    checked(OUT/"PROTOCOL.md",spec["protocol"])
    signature=canonical(spec)
    reg=read(OUT/"registry.json")
    assert reg==spec["registry"]
    cases=read(OUT/"cases.json")
    keys={r["sha256"] for r in cases}
    assert len(keys)==len(cases)==30
    first=next(c["family"] for c in cases if c["cohort"]=="CocoGlide")
    completed=unsupported=0
    from PIL import Image,ImageOps
    for c in cases:
        checked(c["path"],c["sha256"])
        if c["mask"]:
            checked(c["mask"],c["mask_sha256"])
        geom=read(OUT/"geometry"/(c["sha256"]+".json"))
        checked(CACHE/"display"/(c["sha256"]+".npz"),geom["display_sha256"])
    for name in ["trufor","fused_sofake","catnet"]:
        records=read(OUT/(name+"-index.json"))
        actual=set()
        expected=set()
        archive=read(PRIOR/(name+"-maps.json"))
        for c in cases:
            key=c["sha256"]
            with Image.open(c["path"]) as im:
                size=ImageOps.exif_transpose(im).size
                expected.update((key,arm,tuple(box)) for arm,box in requests_for(name,size,im.format,key in archive,c["family"]==first,reg))
        for rid,r in records.items():
            body=dict(r)
            if canonical({k:body[k] for k in ("key","model","scale","box","spec","revision","checkpoint","precision","size","encoded","orientation")})!=rid:
                raise ValueError("Invalid request identity")
            digest=body.pop("digest")
            if digest!=canonical(body) or r["spec"]!=signature:
                raise ValueError("Record changed")
            actual.add((r["key"],r["scale"],tuple(r["box"])))
            if r["status"]=="completed":
                checked(r["path"],r["sha256"])
                with np.load(r["path"],allow_pickle=False) as f:
                    for v in f.values():
                        assert v.ndim==2 and v.shape[::-1]==tuple(r["response_size"]) and np.isfinite(v).all() and v.min()>=0 and v.max()<=1
                completed+=1
            elif r["status"]=="unsupported_format":
                assert name=="catnet" and "path" not in r
                unsupported+=1
            else:
                assert r["reason"] and "path" not in r
        assert actual==expected
    if (OUT/"native-probe.json").exists():
        native=read(OUT/"native-probe.json")
        if native["status"]=="completed":
            checked(native["path"],native["sha256"])
    files={p.relative_to(OUT).as_posix():sha(p.read_bytes()) for p in sorted(OUT.rglob("*")) if p.is_file() and p.name!="verification.json"}
    code=[*sorted((ROOT/"scripts").glob("phase5b4_*.py")),*sorted((ROOT/"research/phase5b4").glob("*.py")),ROOT/"tests/test_phase5b_stage4.py"]
    result=dict(files=files,code={p.relative_to(ROOT).as_posix():sha(p.read_bytes()) for p in code},
                inputs=len(keys),native_completed=completed,unsupported=unsupported,
                previous_verification=sha((PRIOR/"verification.json").read_bytes()))
    if seal:
        save(OUT/"verification.json",result)
    elif result!=read(OUT/"verification.json"):
        raise ValueError("Stage 4 archive changed")
    print(len(files),"files verified;",completed,"completed native records;",unsupported,"unsupported")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seal",action="store_true")
    verify(parser.parse_args().seal)

