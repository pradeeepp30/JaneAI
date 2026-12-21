"""Summaries and paired bootstrap conditional on archived folds."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.metrics import roc_curve
from research.phase5d5.study import B,OUT,SEED,CONFIG

def report():
    rng=np.random.default_rng(SEED)
    frame=pd.read_csv(OUT/"predictions.csv")
    compression=pd.read_csv(OUT/"compression.csv")
    metrics=pd.read_csv(OUT/"metrics.csv")
    group=json.loads(open("research/phase5b1/v1/instruction-groups.json").read())
    mapping={"coco:"+x:k for k,v in group.items() for x in v}
    frame["intent"]=frame.family.map(mapping)
    for df,k in [(frame,"intent"),(compression,"arm")]:
        df.groupby(["policy",k,"edit"]).agg(n=("flag","size"),families=("family","nunique"),rate=("flag","mean")).to_csv(OUT/(k+".csv"))
    spatial=pd.read_csv("research/phase5b4/v1/per-image.csv")
    spatial=spatial[(spatial.cohort=="CocoGlide")&(spatial.condition=="original")&(spatial.label==1)]
    results=[]
    for (m,p),df in spatial.groupby(["model","policy"]):
        if p not in ("full","hann","intersection","scale_intersection"):continue
        v=df.groupby("family")[["iou","dice"]].mean().dropna().to_numpy()
        if not len(v):continue
        ci=np.quantile(v[rng.integers(len(v),size=(2000,len(v)))].mean(axis=1),[.025,.975],axis=0)
        results.append([m,p,len(v),*v.mean(axis=0),*ci.ravel()])
    loc=pd.DataFrame(results,columns="head method families iou dice iou_lo dice_lo iou_hi dice_hi".split())
    loc.to_csv(OUT/"localization.csv",index=False)
    differences=[]
    for head in ["trufor","fused_sofake"]:
        a=spatial[spatial.model==head]
        for metric in ["iou","dice"]:
            table=a.pivot_table(values=metric,index="family",columns="policy")
            for policy in ["hann","scale_intersection"]:
                d=(table[policy]-table["full"]).dropna().to_numpy()
                lo,hi=np.quantile(rng.choice(d,(2000,len(d))).mean(axis=1),[.025,.975])
                differences.append([head,metric,policy,len(d),d.mean(),lo,hi])
    pd.DataFrame(differences,columns="head metric policy n delta low high".split()).to_csv(OUT/"spatial-paired.csv",index=False)
    resources=[]
    for model in ("trufor","fused_sofake","fused_opensdi","sota_top","catnet"):
        for key,r in json.loads((B/(model+".json")).read_text()).items():
            resources.append([key,model,r["status"],r.get("seconds"),r.get("peak_allocated"),r.get("rss")])
    pd.DataFrame(resources,columns="sha256 head status seconds allocated_bytes sampled_rss_bytes".split()).to_csv(OUT/"resources.csv",index=False)
    fig,ax=plt.subplots(2,2,figsize=(13,9),layout="constrained")
    for name,d in frame.groupby("policy",sort=False):
        f,t,_=roc_curve(d.edit,d.score)
        ax[0,0].step(f,t,where="post",label=name)
        a=metrics[(metrics.policy==name)&metrics.metric.str.startswith("R@")]
        ax[0,1].plot([1,2],a.value,"o-",label=name)
        v=compression[(compression.policy==name)&compression.edit]
        ax[1,0].plot([50,75,85,95],[v[v.arm==f"500-{q}-2-0"].flag.mean() for q in (50,75,85,95)],"o-",label=name)
    for a,title,x in [(ax[0,0],"Out-of-fold ROC - 17 families","False-positive rate"),(ax[0,1],"Pooled recall at empirical FPR caps","FPR cap (%)"),(ax[1,0],"500 px JPEG 4:2:0 - four families","JPEG quality")]:
        a.set(title=title,xlabel=x,ylabel="Recall",ylim=(-.03,1.04));a.grid(alpha=.2)
    ax[0,0].legend(fontsize=8)
    loc.set_index(loc["head"]+" / "+loc.method)[["iou","dice"]].plot.barh(ax=ax[1,1],title="Localization - publisher support masks")
    fig.savefig(OUT/"results.png",dpi=145)


if __name__=="__main__":report()

