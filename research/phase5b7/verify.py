"""Read-only by default. Bind the development package and compare regenerated selections."""
import argparse
import subprocess
from .evidence import ROOT,OUT,sha,read,save,upstream
from .registry import registry
from .freeze import decisions,freeze,screens


def inventory():
    paths=[p for p in OUT.iterdir() if p.is_file() and p.name!="integrity.json"]
    paths+=list(OUT.parent.glob("*.py"))+[ROOT/"tests/test_phase5b_stage7.py",ROOT/"PHASE_5C_EVALUATION_PROTOCOL.md",
                                         ROOT/"PHASE_5A_REPORT.md"]
    paths+=[ROOT/f"PHASE_5B_STAGE{i}_REPORT.md" for i in range(1,7)]
    paths+=[ROOT/f"research/phase5b{i}/v1/verification.json" for i in range(1,6)]
    paths.append(ROOT/"research/phase5b6/v1/integrity.json")
    for stage,names in [(2,["cv-predictions.json"]),(3,["per-image.csv","cases.json","detector-inventory.json","candidate-registry.json"]),
                        (4,["per-image.csv","cases.json","registry.json","direct-timing.json"]),
                        (5,["decisions.json","metrics.csv","profiles.json","risk-coverage.csv","temperature-shift.csv","origin-face-metrics.csv"]),
                        (6,["per-image.csv","metrics.csv","spatial-images.csv","paired-intervals.csv","production-assessments.json","cost-comparison.csv"])]:
        paths.extend(upstream(stage,n) for n in names)
    return {p.relative_to(ROOT).as_posix():sha(p) for p in paths}


def verify(seal=False):
    subprocess.run(["git","diff","--exit-code","v0.4.0","--","config","src/models"],check=True)
    artifacts=inventory()
    for name,obj in [("registry.json",registry()),("architecture.json",freeze()),("budget-screens.json",screens()),("decisions.json",decisions())]:
        if obj!=read(OUT/name):raise ValueError("reproduction mismatch in "+name)
    intake=read(OUT/"intake.json")
    for r in list(intake["catalog"].values())+intake["assets"]:
        if sha(ROOT/r["path"])!=r.get("sha256",r.get("key")):raise ValueError("intake digest mismatch")
    for pair in intake["edit_mask_links"]:
        if sha(ROOT/"data/phase5b7-intake"/(pair["mask"]+".png"))!=pair["mask"]:raise ValueError("publisher mask digest mismatch")
    if seal:save("integrity.json",artifacts)
    elif artifacts!=read(OUT/"integrity.json"):raise ValueError("artifact integrity mismatch")
    print(len(artifacts),"digests;",len(registry()),"candidate contracts; four independent roles pending")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seal",action="store_true")
    verify(p.parse_args().seal)
