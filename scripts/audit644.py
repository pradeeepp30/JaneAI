"""CPU-only parity and sensitivity audit. Reads only named performance archives."""
import hashlib
import json
import math
from pathlib import Path

from src.models.edit_ensemble import apply_edit_review, read_edit_ensemble

BASE=Path("performance")
OUT=BASE/"phase644"
LIMIT=0.0001
KEYS={"trufor","fused_opensdi","fused_sofake","sota_top"}


def gate(a,b):
    """Deep contract for the archived production control, including unscored CAT-Net."""
    required={"TruFor","FUSED OpenSDID","FUSED So-Fake","DetectiveSAM newer-editor release",
              "B-Free DINOv2-B/14 (CVPR 2025, research)","DDA DINOv2-L/14 (NeurIPS 2025)"}
    expected=required|{"GenD PE-L/14 (WACV 2026)","GenD CLIP-L/14 (WACV 2026)","CAT-Net v2"}
    def eligible(d):
        return set(d)==expected and all(
            (status=="completed" and (score is None if k=="CAT-Net v2" else score is not None))
            if k in required or k=="CAT-Net v2" else (status=="not_applicable" and score is None)
            for k,(status,score) in d.items())
    left,right=a["detectors"],b["detectors"]
    if not all(eligible(d) for d in (left,right)):
        return dict(status="FAIL",eligibility=False)
    def scores(x):
        return {**{k:x["detectors"][k][1] for k in sorted(required)},"origin":x["p_fake"],"local":x["local"]["score"]}
    x,y=scores(a),scores(b)
    if not all(type(v) in (int,float) and math.isfinite(v) and 0<=v<=1 for v in (*x.values(),*y.values())):
        return dict(status="FAIL",reason="invalid score")
    drift={k:abs(v-y[k]) for k,v in x.items()}
    decisions=all(a[k]==b[k] for k in ("verdict","review_reasons")) and all(
        a["local"][k]==b["local"][k] for k in ("review_required","status"))
    return dict(status="PASS" if decisions and max(drift.values())<=LIMIT else "FAIL",
                eligibility=True,decisions=decisions,drift=drift,map_hashes_equal=a["maps"]==b["maps"])


def audit():
    inputs={}
    def load(name):
        raw=(BASE/name).read_bytes()
        inputs[name]=hashlib.sha256(raw).hexdigest()
        return json.loads(raw)
    profile=read_edit_ensemble()
    def fusion(x):
        return apply_edit_review(x,profile)[0]
    ref=load("phase64/native-cuda.json")
    variants={}
    for label,folder in (("default",""),("disable_lt","retry/"),("disable_lt_flash","both/")):
        data=load(f"phase641/{folder}cuda.json")
        if data["input"]!=ref["input"]:raise ValueError("control mismatch")
        variants[label]=[gate(ref["deep"],r["outputs"]) for r in data["runs"] if r["mode"]=="deep"]
        if len(variants[label])!=2:raise ValueError("missing runs")
    docs=[load(f"phase642/{s}.json") for s in ("native","linux")]
    rows=load("phase642/comparison.json")
    if len(rows)!=10 or len({r["family"] for r in rows})!=10:raise ValueError("families")
    for d in docs:
        if d["profile"]!=profile["profile_id"] or set(d["runs"])!=KEYS:raise ValueError("profile")
    paired=[]
    for i,row in enumerate(rows):
        x,y=[{k:v["items"][i]["score"] for k,v in d["runs"].items()} for d in docs]
        a,b=fusion(x),fusion(y)
        for d,value in zip(docs,(a,b)):
            f=d["fusion"][i]
            if abs(value-f["score"])>1e-12 or (value>.5)!=f["review"]:raise ValueError("fusion")
        drift={k:abs(x[k]-y[k]) for k in x}
        drift["fusion"]=abs(a-b)
        if any(abs(v-row["drift"][k])>1e-12 for k,v in drift.items()):raise ValueError("drift")
        effects={k:fusion({**x,k:y[k]})-a for k in x}
        paired.append(dict(family=row["family"],sha256=row["sha256"],delta=drift,
                           same_review=(a>.5)==(b>.5),within_limit=max(drift.values())<=LIMIT,
                           replace_one=effects,interaction=b-a-sum(effects.values())))
    synth=load("phase643/sensitivity.json")["synthetic"]
    for row in synth.values():
        x,y=map(fusion,(row["before"],row["after"]))
        if abs((y-x)-row["delta"])>1e-12 or ((x>.5)!=(y>.5))!=row["flip"]:raise ValueError("sensitivity")
    attn=load("phase643/attention.json")
    proj=load("phase642/projection.json")
    prefix=load("phase643/sofake-prefix.json")
    paired643=load("phase643/comparison.json")
    version={s:load(f"phase643/{s}.json")["versions"] for s in ("native","linux")}
    return dict(limit=LIMIT,profile=profile["profile_id"],deep=variants,local=paired,
                full_eligibility_for_local=None,synthetic=synth,archived_versions=version,
                efficient_matches_native=attn["linux"]["efficient"]["digest"]==attn["native"]["default"]["digest"],
                opensdi_no_reduction_vs_native=proj["no_reduction_vs_native"],
                sofake_linux_reduction_changed=prefix["no_reduction"]!=prefix["linux"][3],
                standard_linux_complete="linux_standard" in paired643["scores"],inputs=inputs)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True,parents=True)
    result=audit()
    (OUT/"audit.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print({k:[r["status"] for r in rows] for k,rows in result["deep"].items()})
    print("Local failures",sum(not r["within_limit"] for r in result["local"]))


