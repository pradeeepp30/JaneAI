"""CPU-only grouped replay. No final data or production configuration writes."""
import json
import sys
from pathlib import Path
from importlib.metadata import version
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_curve
from scripts.phase5b2_policies import model,read5b1

sys.path.insert(0,str(Path("results/phase5d5/packages").resolve()))
from lightgbm import LGBMClassifier
OUT=Path("research/phase5d5/v1")
B=Path("research/phase5b2/v1")
CONFIG=json.loads((OUT/"config.json").read_text())
SEED=CONFIG["seed"]
HEADS=["trufor","fused_sofake","sota_top","fused_opensdi"]


def matrix(r,meta):
    a,b,c,d=[r[k] for k in HEADS]
    j=float(meta["format"]=="JPEG")
    return [a,b,j,a*j,b*j,c,d,c*j,d*j,np.log(max(meta["size"]))]


def predict(name,x,y,g,z):
    if name=="reference": return model().fit(x[:,:5],y).predict_proba(z[:,:5])[:,1]
    if name=="extended": return model().fit(x[:,:9],y).predict_proba(z[:,:9])[:,1]
    if name=="boost":
        tree=LGBMClassifier(n_estimators=35,num_leaves=4,max_depth=2,learning_rate=.06,min_child_samples=16,
            reg_lambda=5,reg_alpha=.4,monotone_constraints=[1,1,0,0,0,1,1,0,0,0],random_state=SEED,n_jobs=1,verbosity=-1)
        return tree.fit(x,y).predict_proba(z)[:,1]
    # Group-disjoint inner forecasts for calibration or stacking.
    views=[[0,1,2,3,4],[5,6,2,7,8]] if name=="stack" else [list(range(10))]
    inner=np.zeros((len(x),len(views)))
    external=[]
    for i,cols in enumerate(views):
        base=make_pipeline(StandardScaler(),LogisticRegression(C=.25,penalty="l1" if name=="l1" else "l2",
            solver="liblinear",random_state=SEED,max_iter=1000))
        for tr,te in GroupKFold(4).split(x,y,g):
            inner[te,i]=base.fit(x[tr][:,cols],y[tr]).decision_function(x[te][:,cols])
        external.append(base.fit(x[:,cols],y).decision_function(z[:,cols]))
    return LogisticRegression(C=1,random_state=SEED).fit(inner,y).predict_proba(np.array(external).T)[:,1]


def measure(y,s,d):
    pos=s[y];neg=s[~y]
    wins=(pos[:,None]>neg).mean()+.5*(pos[:,None]==neg).mean()
    tp=d[y].sum()
    return np.array([d[y].mean(),d[~y].mean(),wins,np.mean((s-y)**2),2*tp/(y.sum()+d.sum()),
                     *[np.mean(pos>np.sort(neg)[-1-int(len(neg)*rate)]) for rate in (.01,.02)]])


def run():
    rows=read5b1("factorial.json")
    controls={(r["family"],r["arm"],r["role"]):r for r in read5b1("controls.json")["rows"]}
    g=np.array([r["family"] for r in rows]);y=np.array([r["role"]=="edit" for r in rows])
    x=np.array([matrix(r["scores"],controls[r["family"],r["arm"],r["role"]]) for r in rows])
    groups=np.unique(g)
    archive={(r["family"],r["arm"],r["y"]):r for r in json.loads((B/"cv-predictions.json").read_text()) if r["policy"]=="two_plus_jpeg"}
    rng=np.random.default_rng(SEED)
    draws=np.stack([np.flatnonzero(g==f) for f in groups])[rng.integers(len(groups),size=(CONFIG["bootstrap"],len(groups)))].reshape(-1,len(y))
    arms=json.loads((B/"gpu-manifest.json").read_text())["cases"]
    heads={k:json.loads((B/(k+".json")).read_text()) for k in HEADS}
    z=np.array([matrix({k:heads[k][r["sha256"]]["score"] for k in HEADS},r) for r in arms])
    results=[];predictions=[];compression=[]
    for name in CONFIG["policies"]:
        s=np.zeros(len(y));d=np.zeros(len(y),bool)
        for fam in groups:
            tr=g!=fam
            idx=[i for i,r in enumerate(arms) if r["family"]==fam]
            scores=predict(name,x[tr],y[tr],g[tr],np.vstack([x,z[idx]]))
            cut=np.quantile([scores[:len(y)][(g==f)&~y].max() for f in groups if f!=fam],.95,method="higher")
            s[~tr]=scores[:len(y)][~tr];d[~tr]=s[~tr]>cut
            for i,v in zip(idx,scores[len(y):]):
                r=arms[i]
                compression.append(dict(policy=name,family=fam,arm=r["condition"],edit=r["role"]=="edit",score=v,flag=v>cut))
        for i,r in enumerate(rows):
            ref=archive[g[i],r["arm"],int(y[i])]
            if name=="reference" and (abs(ref["score"]-s[i])>1e-9 or ref["decision"]!=d[i]):raise ValueError("Reference mismatch")
            predictions.append(dict(policy=name,family=g[i],arm=r["arm"],edit=y[i],score=s[i],flag=d[i]))
        boot=np.array([measure(y[i],s[i],d[i]) for i in draws])
        if name=="reference": baseline=boot
        for k,(metric,value) in enumerate(zip(["recall","FPR","AUROC","Brier","F1","R@1%","R@2%"],measure(y,s,d))):
            lo,hi=np.quantile(boot[:,k],[.025,.975]);dl,dh=np.quantile((boot-baseline)[:,k],[.025,.975])
            results.append(dict(policy=name,metric=metric,value=value,low=lo,high=hi,delta_low=dl,delta_high=dh))
        print(name,measure(y,s,d).round(3),flush=True)
    pd.DataFrame(results).to_csv(OUT/"metrics.csv",index=False)
    pd.DataFrame(predictions).to_csv(OUT/"predictions.csv",index=False)
    pd.DataFrame(compression).to_csv(OUT/"compression.csv",index=False)
    (OUT/"versions.json").write_text(json.dumps({p:version(p) for p in ["lightgbm","numpy","pandas","scikit-learn","torch","pillow"]},indent=2))


if __name__=="__main__":run()
