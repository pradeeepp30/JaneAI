"""Compare isolated replays without replacing the frozen Windows reference."""
import sys
from pathlib import Path
import numpy as np
from scipy.special import expit,logit
from scripts.phase643 import OUT,BASE,KEYS,INDEX,read,save
from scripts.compare642 import diff,LIMIT
from src.models.edit_ensemble import apply_edit_review,read_edit_ensemble

def first(a,b):
    for i,(x,y) in enumerate(zip(a,b,strict=True)):
        if x[:3]!=y[:3] or x[4:]!=y[4:]:raise ValueError(f"Different traces at {i}")
        if x[3]!=y[3]:return dict(index=i,previous=a[max(0,i-1):i],native=x,linux=y)
    return None

def sensitivity(p):
    def score(values):return apply_edit_review(values,p)[0]
    def compare(x,y):
        a,b=score(x),score(y)
        return dict(before=x,after=y,a=a,b=b,delta=b-a,flip=(a>.5)!=(b>.5))
    base={k:.5 for k in KEYS}
    cutoff=p["specialist_cutoffs"]["fused_sofake"]
    cases={}
    for label,name,t in [("middle","fused_opensdi",.5),("saturated","fused_opensdi",.99999),
                          ("specialist","fused_sofake",cutoff)]:
        context=dict(base,sota_top=.001) if label=="specialist" else base
        cases[label]=compare({**context,name:t-1e-6},{**context,name:t+1e-6})
    t=expit((logit(p["stack_review_threshold"])-p["intercept"])/p["coefficients"]["sota_top"])
    cases["stack"]=compare(dict(base,sota_top=t-1e-6),dict(base,sota_top=t+1e-6))
    a,b=[read(BASE/(s+".json")) for s in ("native","linux")]
    impacts=[]
    for i in range(10):
        x,y=[{k:z["runs"][k]["items"][i]["score"] for k in KEYS} for z in (a,b)]
        impacts.append({k:score({**x,k:y[k]})-score(x) for k in KEYS})
    return dict(synthetic=cases,cached_single_stream_deltas=impacts)

def summarize(root):
    p=read_edit_ensemble()
    OUT.mkdir(exist_ok=True,parents=True)
    save(OUT/"sensitivity.json",sensitivity(p))
    sides=("native","linux")
    docs={s:read(root/f"{s}.json") for s in sides}
    if docs["native"]["pixels"]!=docs["linux"]["pixels"]:raise ValueError("Decode mismatch")
    archive=read(BASE/"comparison.json")[INDEX]
    for s,z in docs.items():
        if z["sha256"]!=archive["sha256"]:raise ValueError("Wrong image")
        save(OUT/f"{s}.json",z)
    traces={k:first(*(read(root/f"{s}-{k}.json") for s in sides))
            for k in KEYS[:-1] if all((root/f"{s}-{k}.json").exists() for s in sides)}
    save(OUT/"boundaries.json",traces)
    scores={}
    maps={}
    for s in sides:
        ref=read(BASE/f"{s}.json")
        if ref["profile"]!=p["profile_id"]:raise ValueError("Profile mismatch")
        scores[s+"_archive"]={k:ref["runs"][k]["items"][INDEX]["score"] for k in KEYS}
        for m in ("trace","default","standard","deterministic"):
            key=s+"_"+m
            entries={k:docs[s]["models"].get(k,{}).get(m,{"error":"missing"}) for k in KEYS}
            if any("error" in e for e in entries.values()):continue
            scores[key]={k:v["score"] for k,v in entries.items()}
            maps[key]={k:np.load(root/f"{s}-{k}-{m}.npy") for k in KEYS}
    for v in scores.values():
        v["fusion"]=apply_edit_review(v,p)[0]
    result={}
    for key in maps:
        s,mode=key.split("_")
        for ref in dict.fromkeys(["native_archive",s+"_archive","native_default","native_"+mode]):
            if ref==key or ref not in scores:continue
            delta={k:abs(v-scores[ref][k]) for k,v in scores[key].items()}
            same=(scores[key]["fusion"]>.5)==(scores[ref]["fusion"]>.5)
            result[key+" vs "+ref]=dict(delta=delta,decision_equal=same,
                passed=same and max(delta.values())<=LIMIT,
                maps={k:diff(maps[key][k],maps[ref][k]) for k in KEYS} if ref in maps else None)
    paired={}
    for k in KEYS:
        for mode in ("default","standard","deterministic"):
            entries=[docs[s]["models"].get(k,{}).get(mode,{}) for s in sides]
            if all("score" in e for e in entries):
                paired[k+"_"+mode]=dict(delta=abs(entries[0]["score"]-entries[1]["score"]),
                    map=diff(*(np.load(root/f"{s}-{k}-{mode}.npy") for s in sides)))
    save(OUT/"comparison.json",dict(scores=scores,comparisons=result,paired=paired))

if __name__=="__main__":summarize(Path(sys.argv[1]))

