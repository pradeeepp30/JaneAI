"""Read back every registered route and validate all archived artifact digests."""
import argparse
import subprocess
import json
import pandas as pd
from .study import BASE, OUT, POLICIES, Study, read, save, sha


def inventory():
    files=[p for p in OUT.iterdir() if p.is_file() and p.name!="integrity.json"]
    files+=list(OUT.parent.glob("*.py"))+[BASE/"tests/test_phase5b_stage6.py"]
    files+=[BASE/f"research/phase5b{i}/v1/verification.json" for i in range(1,6)]
    return {p.relative_to(BASE).as_posix():sha(p) for p in sorted(files)}


def verify(seal=False):
    subprocess.run(["git","diff","--exit-code","v0.4.0","--","config","src/models"],check=True)
    hashes=inventory()
    if not seal and hashes!=read(OUT/"integrity.json"):
        raise ValueError("archive integrity mismatch")
    study=Study()
    traces=read(OUT/"traces.json")
    replay=[study.replay(r,p) for r in study.records for p in POLICIES]
    if json.loads(json.dumps(replay))!=traces or len(traces)!=1360:
        raise ValueError("sequential trace replay mismatch")
    gpu=read(OUT/"genuine.json")
    if len(gpu)!=12 or not all(r["matched"] and r["raw_max_delta"]<=1e-5 for r in gpu):
        raise ValueError("genuine inference parity mismatch")
    cases=read(OUT/"intake.json")
    if any(sha(BASE/c["path"])!=c["sha256"] for c in cases):
        raise ValueError("quarantined input changed")
    single=pd.read_csv(OUT/"per-image.csv")
    if len(single)!=len(traces) or any(a!=b["final"] for a,b in zip(single.decision,traces)):
        raise ValueError("decision table mismatch")
    if seal:
        save("integrity.json",hashes)
    print(len(hashes),"digests;",len(traces),"image traces;",len(read(OUT/"spatial-traces.json")),"spatial traces;",len(gpu),"genuine runs")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seal",action="store_true")
    verify(parser.parse_args().seal)
