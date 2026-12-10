"""Replay the frozen stack on prior measured features. Paired exploratory comparisons."""
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from scripts.phase5_manifest import asset, digest
from scripts.summarize_scientific import calibration,classify,write_csv
from src.models.calibration import apply_calibration
from src.models.combined import apply_combined
from src.models.edit_ensemble import apply_edit_review,read_edit_ensemble


def family_interval(values,seed=2028):
    """Equal-family mean difference. All images of each source move together."""
    values=np.asarray(values,dtype=float)
    if len(values)<2:
        return None
    rng=np.random.default_rng(seed)
    means=rng.choice(values,(5000,len(values)),replace=True).mean(axis=1)
    return np.quantile(means,[.025,.975]).tolist()


def holm(p):
    order=np.argsort(p)
    adjusted=np.zeros(len(p))
    previous=0
    for j,i in enumerate(order):
        previous=max(previous,(len(p)-j)*p[i])
        adjusted[i]=min(previous,1.)
    return adjusted.tolist()


def main():
    out=Path("results/phase5a")
    out.mkdir(exist_ok=True)
    folder=Path("results/combined_evaluation")
    profile=Path("config/combined.json")
    if digest(profile)!=digest(folder/"combined.json"):
        raise ValueError("Archival stack differs from production")
    data=pd.read_csv(folder/"predictions.csv",dtype={"group":str})
    params=json.loads(profile.read_text())
    names=list(params["models"])
    for col in ("group","sha256"):
        if data.groupby(col).split.nunique().max()>1:
            raise ValueError("Historical split leakage")
    for _,r in data.iterrows():
        if digest(asset(r.path))!=r.sha256:
            raise ValueError("Historical image changed")
        replay=apply_combined({n:r[n] for n in names if pd.notna(r[n])},bool(r.has_face),params)[0]
        if not np.isclose(replay,r.combined,rtol=0,atol=1e-12):
            raise ValueError("Frozen stack replay mismatch")
    rows,paired=[],[]
    for domain,part in data[data.split=="test"].groupby("domain"):
        models=["combined"]+[n for n in names if params["models"][n]["scope"]==("face" if domain=="face_manipulation" else "image")]
        for name in models:
            obs=[dict(label=r.label,score=None if pd.isna(r[name]) else r[name],pred=None if pd.isna(r[name]) else int(r[name]>=.5),
                      status="unsupported" if pd.isna(r[name]) else "accepted") for _,r in part.iterrows()]
            stats,_=classify(obs)
            rows.append(dict(domain=domain,model=name,**stats))
        for a,b in combinations(models,2):
            sub=part.dropna(subset=[a,b]).copy()
            ca=(sub[a]>=.5)==sub.label
            cb=(sub[b]>=.5)==sub.label
            dif=(ca.astype(int)-cb.astype(int)).groupby(sub.group).mean()
            groups_verified=domain!="synthetic_probe"
            ci=family_interval(dif) if groups_verified else None
            # Exact paired sign test on non-tied family-average differences.
            plus=int((dif>0).sum())
            non_tied=int((dif!=0).sum())
            p=binomtest(plus,non_tied,.5).pvalue if groups_verified and non_tied>=10 else None
            paired.append(dict(domain=domain,a=a,b=b,n=len(sub),groups=len(dif) if groups_verified else None,
                family_delta=float(dif.mean()) if groups_verified else None,ci95=ci,p=p,
                a_only=int((ca & ~cb).sum()),b_only=int((cb & ~ca).sum()),both_wrong=int((~ca & ~cb).sum())))
    tested=[r for r in paired if r["p"] is not None]
    for r,p in zip(tested,holm([r["p"] for r in tested])):
        r["holm_p"]=p
    write_csv(out/"legacy-frozen-metrics.csv",rows)
    face_profile=Path("config/ensemble.json")
    candidates=Path("results/gpu_candidates")
    if digest(face_profile)!=digest(candidates/"ensemble.json"):
        raise ValueError("Archived face calibration differs")
    frozen=json.loads(face_profile.read_text())
    raw=pd.read_csv(candidates/"predictions.csv")
    selected=raw[(raw.split=="test") & (raw.variant=="original")]
    forecasts={}
    for _,row in selected.iterrows():
        score,detail=apply_calibration({name:row[name] for name in frozen["models"]},frozen)
        if not np.isclose(score,row.robust_ensemble,rtol=0,atol=1e-9):
            raise ValueError("Calibration replay mismatch")
        for name,value in {**detail["calibrated_probabilities"],"weighted face ensemble":score}.items():
            forecasts.setdefault(name,[]).append(value)
    report={name:calibration(selected.label,values) for name,values in forecasts.items()}
    (out/"archival-calibration.json").write_text(json.dumps(dict(n=len(selected),profile=digest(face_profile),
        cohort="Consumed candidate face test partition, original inputs",metrics=report),indent=2))
    (out/"paired-families.json").write_text(json.dumps(dict(source_sha256=digest(folder/"predictions.csv"),
        profile_sha256=digest(profile),replayed=len(data),comparisons=paired),indent=2))
    print("Verified historical inputs and frozen scores",len(data))
    edits=pd.read_csv("results/fused_evaluation/predictions.csv")
    profile=read_edit_ensemble()
    evidence=[]
    for _,r in edits[edits.split=="test"].iterrows():
        sha=digest(asset(r.path))
        if pd.notna(r.sha256) and r.sha256!=sha:
            raise ValueError("Historical edit input changed")
        score,branches,_=apply_edit_review({k:r[k] for k in profile["features"]},profile)
        if not np.isclose(score,r.review_strength,atol=1e-8,rtol=0):
            raise ValueError("Edit review score replay mismatch")
        evidence.append(dict(sha256=sha,family=r.group,domain=r.domain,label=r.label,score=score,
             pred=int(score>profile["review_threshold"]),status="accepted",task=r.task if pd.notna(r.task) else None,
             triggers=",".join(k for k,v in branches.items() if v["review_required"])))
    write_csv(out/"archival-edit-review.csv",evidence)
    summaries=[]
    for domain in sorted({r["domain"] for r in evidence}):
        metrics,_=classify([r for r in evidence if r["domain"]==domain])
        summaries.append(dict(domain=domain,**metrics))
    write_csv(out/"archival-edit-metrics.csv",summaries)


if __name__=="__main__":
    main()
