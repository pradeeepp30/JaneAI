"""Read back map, metric, baseline and production pins; verify the research archive."""
import argparse
import json
import subprocess
from collections import Counter
from scripts.phase5_run import record_digest
from scripts.phase5b3_maps import OUT, ROOT, MODELS, read, checked, save, sha


def main(seal=False):
    previous=ROOT/"research/phase5b2/v1"
    stage2=read(previous/"verification.json")
    for path,digest in stage2["artifacts"].items():
        checked(previous/path,digest)
    for model in MODELS:
        frozen=read(previous/(model+".json"))
        assert len(frozen)==64
        for r in frozen.values():
            assert r["experiment"]==stage2["gpu_experiment_signature"]
            assert r["digest"]==record_digest({k:v for k,v in r.items() if k!="digest"})
    subprocess.run(["git","diff","--exit-code","v0.4.0","--","config","src/models"],check=True)
    cases=read(OUT/"cases.json")
    keys={r["sha256"] for r in cases}
    assert len(keys)==72 and len(cases)==76
    statuses={}
    for model in MODELS:
        logs=read(OUT/(model+"-maps.json"))
        assert set(logs)==keys
        for key,r in logs.items():
            assert r["input"]==key and record_digest({k:v for k,v in r.items() if k!="digest"})==r["digest"]
            if r["status"]=="completed":
                checked(r["path"],r["sha256"])
            else:
                assert r["status"]=="unsupported_format" and model=="catnet" and r["format"]!="JPEG"
        statuses[model]=dict(Counter(r["status"] for r in logs.values()))
    for case in cases:
        key=case["sha256"]
        checked(case["path"],key)
        metric=read(OUT/"per-input"/(key+".json"))
        digest=metric.pop("digest")
        assert sha(json.dumps(metric,sort_keys=True).encode())==digest
        if case["mask"]:
            checked(case["mask"],metric["reference_sha256"])
        assert metric["sha256"]==key
        assert all(not r["metrics"] for r in metric["observations"] if r["mask_sha256"] is None)
    replay=read(OUT/"replay.json")
    assert replay["compared"]==len(read(previous/"component-pixels.json")) and not replay["mismatches"]
    paths=list(OUT.rglob("*"))
    artifact_pins={p.relative_to(OUT).as_posix():sha(p.read_bytes()) for p in sorted(paths) if p.is_file() and p.name!="verification.json"}
    code=[*sorted((ROOT/"scripts").glob("phase5b3_*.py")),ROOT/"research/phase5b3/spatial_fusion.py",ROOT/"tests/test_phase5b_stage3.py"]
    result=dict(statuses=statuses,phase2_files=len(stage2["artifacts"]),phase2_worker_records=320,
                replay=replay,artifacts=artifact_pins,code={p.relative_to(ROOT).as_posix():sha(p.read_bytes()) for p in code})
    if seal:
        save(OUT/"verification.json",result)
    elif result!=read(OUT/"verification.json"):
        raise ValueError("Archive differs from recorded integrity manifest")
    print("Verified",len(keys),"inputs,",len(artifact_pins),"artifacts,",replay["matched"],"baseline comparisons")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seal",action="store_true")
    main(parser.parse_args().seal)
