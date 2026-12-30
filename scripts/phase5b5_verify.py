"""Verify source pins, role isolation, profile identity and all held-family decisions."""
import argparse
from pathlib import Path
import subprocess
import numpy as np
import pandas as pd
from scipy.special import expit
from scripts.phase5b5_study import OUT,ROOT,read,save,sha,checked,read5b1
from research.phase5b5.calibration import apply_profile,disjoint,digest
from research.phase5b5.admission import audit


def verify(seal=False):
    subprocess.run(["git","diff","--exit-code","v0.4.0","--","config","src/models"],check=True)
    data=read(OUT/"decisions.json")
    profiles={p["id"]:p for p in read(OUT/"profiles.json")}
    folds=read(OUT/"folds.json")
    for f in folds:
        disjoint(f.values())
    factorial={(r["family"],r["arm"],int(r["role"]=="edit")):r for r in read5b1("factorial.json")}
    controls={(r["family"],r["arm"],int(r["role"]=="edit")):r["sha256"] for r in read5b1("controls.json")["rows"]}
    if len(data)!=816 or len(profiles)!=28:
        raise ValueError("Incomplete study")
    for d in data:
        p=profiles[d["profile"]]
        family,arm,y=d["family"],d["arm"],d["y"]
        source=factorial[family,arm,y]
        if d["key"]!=controls[family,arm,y] or family not in folds[p["fold"]]["evaluation"]:
            raise ValueError("Source or fold mismatch")
        s=source["scores"]
        if d["signal"]=="two_plus_jpeg":
            a,b=s["trufor"],s["fused_sofake"]
            j=float(arm.endswith("jpeg"));base=p["base"]
            z=(np.array([a,b,j,a*j,b*j])-base["mean"])/base["scale"]
            raw=expit(z@base["coef"]+base["intercept"])
        else:
            raw=source["margin"] if d["signal"]=="margin" else s[d["signal"]]
        replay=apply_profile(p,p["context"],raw,actual_format=d["format"],arm=arm,expected_id=d["profile"])
        if not np.isclose(raw,d["raw"],rtol=0,atol=1e-12) or abs(replay["forecast"]-d["forecast"])>1e-12 or replay["decision"]!=d["decision"]:
            raise ValueError("Decision replay mismatch")
    admission=read(OUT/"admission.json");audit(admission)
    for r in admission:
        checked(ROOT/r["path"],r["sha256"])
    inputs=[ROOT/"results/combined_evaluation/predictions.csv",ROOT/"results/phase5a/archival-calibration.json",
        ROOT/"research/phase5b4/v1/verification.json",ROOT/"research/phase5b1/v1/verification.json"]
    for phase,files in [("phase5b2",["gpu-manifest.json","fused_sofake.json","cv-predictions.json"]),
                        ("phase5b3",["per-image.csv","cases.json","trufor-maps.json","detector-inventory.json"]),
                        ("phase5b4",["per-image.csv","cases.json"])]:
        prior=ROOT/"research"/phase/"v1"
        manifest=read(prior/"verification.json")
        pins=manifest.get("files",manifest.get("artifacts"))
        for file in files:
            checked(prior/file,pins[file])
            inputs.append(prior/file)
    code=[*sorted((ROOT/"scripts").glob("phase5b5_*.py")),*sorted(OUT.parent.glob("*.py")),ROOT/"tests/test_phase5b_stage5.py"]
    result=dict(inputs={p.relative_to(ROOT).as_posix():sha(p.read_bytes()) for p in inputs},
        code={p.relative_to(ROOT).as_posix():sha(p.read_bytes()) for p in code},
        artifacts={p.name:sha(p.read_bytes()) for p in sorted(OUT.iterdir()) if p.is_file() and p.name!="verification.json"},
        forecasts=len(data),profiles=len(profiles),independent_profiles=0)
    if seal:save(OUT/"verification.json",result)
    elif result!=read(OUT/"verification.json"):raise ValueError("Archive differs from recorded run")
    print(len(result["artifacts"]),"artifacts verified;",len(data),"forecasts replayed")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seal",action="store_true")
    verify(parser.parse_args().seal)

