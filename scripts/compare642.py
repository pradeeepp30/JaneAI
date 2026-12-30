"""Pair saved development runs. Never export pixels or activations."""
import json
import sys
from pathlib import Path
import numpy as np
from scripts.phase642 import OUT, STREAMS, select

LIMIT=1e-4

def diff(a,b):
    if a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Noncomparable arrays")
    error=np.abs(a.astype(float)-b)
    return dict(n=int(error.size),different=int(np.count_nonzero(error)),
                mean=float(error.mean()),maximum=float(error.max()))

def gate(row):
    return row["same_review"] and all(np.isfinite(x) and 0<=x<=LIMIT for x in row["drift"].values())

def compare(root):
    from src.models.edit_ensemble import read_edit_ensemble
    from src.models.local_edits import needs_local_review
    profile=read_edit_ensemble()
    rows=json.loads((root/"inputs.json").read_text())
    if rows!=[{k:r[k] for k in ("family","arm","role","sha256")} for r in select()] or len({r["family"] for r in rows})!=10:
        raise ValueError("Unexpected development cohort")
    a,b=[json.loads((root/f"{s}.json").read_text()) for s in ("native","linux")]
    for doc in (a,b):
        if doc["profile"]!=profile["profile_id"]:raise ValueError("Profile mismatch")
        for item in doc["fusion"]:
            if item["review"]!=needs_local_review(item["score"],profile["review_threshold"]):
                raise ValueError("Decision mismatch")
    with np.load(root/"native.npz") as x,np.load(root/"linux.npz") as y:
        projection={k:diff(x[k],y[k]) for k in x}
        for k in ("repeat","no_reduction","explicit","fp32_control"):
            projection[k+"_vs_native"]=diff(x["actual"],y[k])
            projection[k+"_native_change"]=diff(x["actual"],x[k])
        if any(projection[k]["different"] for k in ("x","w","b")):
            raise ValueError("Projection operands differ")
    for i,r in enumerate(rows):
        r["maps"]={}
        r["drift"]={}
        for k in STREAMS:
            r["maps"][k]=diff(*(np.load(root/f"{side}-{k}-{i}.npy") for side in ("native","linux")))
            u,v=[doc["runs"][k]["items"][i]["score"] for doc in (a,b)]
            r["drift"][k]=abs(u-v)
        u,v=a["fusion"][i],b["fusion"][i]
        r["drift"]["fusion"]=abs(u["score"]-v["score"])
        r["same_review"]=u["review"]==v["review"]
        r["passed"]=gate(r)
    summary={}
    for name,doc in (("native",a),("linux",b)):
        summary[name]={}
        for k,d in doc["runs"].items():
            items=d["items"]
            summary[name][k]=dict(load=d["load"],verify=sum(d["checks"].values()),
                first=items[0]["seconds"],warm_median=float(np.median([j["seconds"] for j in items[1:]])),
                transfer_median=float(np.median([j["transfer"] for j in items[1:]])),
                peak=max(j["peak"] for j in items),sampled_rss=max(j["rss"] for j in items))
    OUT.mkdir(exist_ok=True,parents=True)
    for name,obj in dict(native=a,linux=b,comparison=rows,projection=projection,summary=summary).items():
        (OUT/f"{name}.json").write_text(json.dumps(obj,indent=2,allow_nan=False))
    print("Passed",sum(r["passed"] for r in rows),"of",len(rows))

if __name__=="__main__":
    compare(Path(sys.argv[1]))
