"""Offline, family-held-out research policies. Importing this module starts no model."""
from pathlib import Path
import json
from collections import defaultdict
import numpy as np
from scipy.stats import beta
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss

from scripts.phase5b_controls import ROOT,OUT as PRIOR,save,sha
OUT=ROOT/"research/phase5b2/v1"


def read5b1(name):
    data=(PRIOR/name).read_bytes()
    inventory=json.loads((PRIOR/"verification.json").read_text())["artifacts"]
    if sha(data)!=inventory[name]:
        raise ValueError("Stage 1 evidence changed: "+name)
    return json.loads(data)


def interval(k,n):
    if not n:return None
    return [float(beta.ppf(.025,k,n-k+1)) if k else 0.,float(beta.ppf(.975,k+1,n-k)) if k<n else 1.]


def metrics(rows):
    actual=[r for r in rows if r["decision"] is not None]
    scored=[r for r in rows if r["score"] is not None]
    pos=sum(r["y"] for r in rows); neg=len(rows)-pos
    tp=sum(r["y"]==1 and r["decision"] for r in actual); fp=sum(r["y"]==0 and r["decision"] for r in actual)
    errors=sum(r["decision"]!=r["y"] for r in actual)
    y=[r["y"] for r in scored]; s=[r["score"] for r in scored]
    return dict(n=len(rows),positive=pos,negative=neg,tp=int(tp),fp=int(fp),abstain=len(rows)-len(actual),
                coverage=len(actual)/len(rows),recall_per_eligible=tp/pos if pos else None,
                fpr_per_eligible=fp/neg if neg else None,recall_ci=interval(tp,pos),fpr_ci=interval(fp,neg),
                correct=len(actual)-errors,incorrect=errors,risk=errors/len(actual) if actual else None,
                auc=float(roc_auc_score(y,s)) if len(set(y))==2 else None,
                ap=float(average_precision_score(y,s)) if len(set(y))==2 else None)


def rank(ref,x):
    ref=np.sort(ref)
    return (np.searchsorted(ref,x,"left")+np.searchsorted(ref,x,"right"))/(2*len(ref))


def model():
    return make_pipeline(StandardScaler(),LogisticRegression(C=1.,max_iter=500))


def calibration(train,validation):
    for rows,split,minimum in ((train,"calibration",59),(validation,"validation",59)):
        if any(r.get("partition")!=split or not r.get("cleared") or not r.get("family") for r in rows):
            raise ValueError("Uncleared calibration or validation partition")
        for y,required in [(0,minimum),(1,97)]:
            if len({r["family"] for r in rows if r["y"]==y})<required:
                raise ValueError("Insufficient independent families")
        if len({r["family"] for r in rows})!=len(rows):
            raise ValueError("One family-level observation per endpoint is required")
    if {r["family"] for r in train}&{r["family"] for r in validation}:
        raise ValueError("Family leakage")
    fitted=model().fit([[r["score"]] for r in train],[r["y"] for r in train])
    p=fitted.predict_proba([[r["score"]] for r in validation])[:,1]
    y=np.array([r["y"] for r in validation])
    bins=np.minimum((p*10).astype(int),9)
    reliability=[dict(n=int((bins==b).sum()),forecast=float(p[bins==b].mean()),observed=float(y[bins==b].mean())) for b in np.unique(bins)]
    return dict(brier=brier_score_loss(y,p),log_loss=log_loss(y,p),bins=reliability,
                ece=sum(r["n"]*abs(r["forecast"]-r["observed"]) for r in reliability)/len(y))


def run():
    rows=read5b1("factorial.json")
    controls={(r["family"],r["role"],r["arm"]):r for r in read5b1("controls.json")["rows"]}
    profile=json.loads((ROOT/"config/advanced_edits.json").read_text())
    specs=["trufor","fused_sofake","fused_opensdi","sota_top"]
    x=np.array([[r["scores"][k] for k in specs] for r in rows])
    y=np.array([int(r["role"]=="edit") for r in rows])
    arms=np.array([r["arm"] for r in rows]); families=np.array([r["family"] for r in rows])
    nuisance=np.array([[v["width"] if "width" in v else v["size"][0],int(v["format"]=="JPEG"),np.log1p(v["bytes"])] for v in
                       (controls[r["family"],r["role"],r["arm"]] for r in rows)])
    features={"two":x[:,:2],"four":x,"two_plus_jpeg":np.column_stack([x[:,:2],nuisance[:,1],x[:,:2]*nuisance[:,1,None]]),
              "nuisance":nuisance,"trufor_fitted":x[:,:1],"sofake_fitted":x[:,1:2]}
    out=[]
    for fam in sorted(set(families)):
        tr=families!=fam; te=~tr
        candidates={}
        for name,X in features.items():
            net=model().fit(X[tr],y[tr])
            candidates[name]=net.predict_proba(X)[:,1]
        candidates["mean_rank"]=np.mean([rank(x[tr,i],x[:,i]) for i in (0,1)],axis=0)
        for name,score in candidates.items():
            # A family is a unit. Control the maximum response across training variants.
            maxima=[score[(families==f)&(y==0)].max() for f in set(families[tr])]
            cutoff=float(np.quantile(maxima,.95,method="higher"))
            for i in np.flatnonzero(te):
                out.append(dict(policy=name,family=fam,arm=arms[i],y=int(y[i]),score=float(score[i]),
                                decision=bool(score[i]>cutoff),cutoff=cutoff))
    for i,r in enumerate(rows):
        for k,s in {**r["scores"],"frozen":r["margin"]}.items():
            cut=.5 if k=="frozen" else profile["test"][k]["threshold"]
            out.append(dict(policy=k,family=r["family"],arm=r["arm"],y=int(y[i]),score=s,decision=s>cut,cutoff=cut))
    groups=defaultdict(list)
    for r in out:groups[r["policy"],r["arm"]].append(r)
    save(OUT/"cv-predictions.json",out)
    save(OUT/"cv-metrics.json",{k+" / "+a:metrics(v) for (k,a),v in groups.items()})
    print("Reviewed",len(rows),"cached image conditions;",len(out),"policy observations")


if __name__=="__main__":run()
