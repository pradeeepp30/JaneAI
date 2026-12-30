"""Matched family, coverage and cost comparisons using frozen route decisions."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from .study import OUT, read


def metrics(g):
    pos,neg = g.y==1,g.y==0
    yes,no = g.decision=="positive",g.decision=="negative"
    keep=yes|no
    tp,tn,fp,fn=[int(v.sum()) for v in (pos&yes,neg&no,neg&yes,pos&no)]
    scored=g.dropna(subset=["score"])
    return dict(n=len(g),positive=pos.sum(),negative=neg.sum(),tp=tp,fp=fp,tn=tn,fn=fn,
                recall=tp/pos.sum(),specificity=tn/neg.sum(),fpr=fp/neg.sum(),fnr=fn/pos.sum(),
                balanced_accuracy=.5*(tp/pos.sum()+tn/neg.sum()),coverage=keep.mean(),abstentions=(~keep).sum(),
                positive_coverage=keep[pos].mean(),negative_coverage=keep[neg].mean(),
                risk=(fp+fn)/keep.sum() if keep.any() else np.nan,
                auc=roc_auc_score(scored.y,scored.score) if scored.y.nunique()==2 else np.nan,auc_n=len(scored),
                heads=g.heads.mean(),escalation=(g.heads>1).mean(),estimated_s=g.estimated_s.mean(),
                estimated_median=g.estimated_s.median(),estimated_p95=g.estimated_s.quantile(.95),
                **{k:g[k].sum() for k in ("resolved_single","new_errors_single","resolved_pair","new_errors_pair")})


def main():
    df=pd.read_csv(OUT/"per-image.csv")
    df["error"]=((df.decision=="positive")&(df.y==0))|((df.decision=="negative")&(df.y==1))
    keys=["family","arm","y"]
    for name,ref in [("pair","always_two"),("single","single")]:
        sub=df[df.policy==ref][keys+["decision","error"]]
        joined=df.merge(sub,on=keys,validate="many_to_one",suffixes=("","_ref"))
        df["resolved_"+name]=(joined.decision_ref=="inconclusive")&joined.decision.isin(["positive","negative"])
        df["new_errors_"+name]=joined.error&~joined.error_ref
    stats=[]; families=[]
    for policy,g in df.groupby("policy"):
        for arm,sub in [("all",g),*g.groupby("arm")]:
            stats.append(dict(policy=policy,arm=arm,**metrics(sub)))
        for family,sub in g.groupby("family"):
            families.append(dict(policy=policy,family=family,**metrics(sub)))
    stats=pd.DataFrame(stats)
    stats.to_csv(OUT/"metrics.csv",index=False)
    families=pd.DataFrame(families)
    families.to_csv(OUT/"per-family.csv",index=False)
    ref=families[families.policy=="always_two"].set_index("family").sort_index()
    draws=np.random.default_rng(2028).integers(0,len(ref),size=(5000,len(ref)))
    intervals=[]
    for p,sub in families.groupby("policy"):
        for col in ("recall","fpr","coverage","heads"):
            d=(sub.set_index("family").sort_index()[col]-ref[col]).to_numpy()
            lo,hi=np.quantile(d[draws].mean(axis=1),[.025,.975])
            intervals.append(dict(policy=p,metric=col,delta=d.mean(),lo=lo,hi=hi))
    pd.DataFrame(intervals).to_csv(OUT/"paired-intervals.csv",index=False)
    summary=stats[stats.arm=="all"].copy()
    x=summary[["recall","coverage","fpr","risk","heads"]].to_numpy()*[1,1,-1,-1,-1]
    summary["pareto"]=[not ((x>=v).all(axis=1)&(x>v).any(axis=1)).any() for v in x]
    summary.to_csv(OUT/"risk-coverage-cost.csv",index=False)
    rows=[]
    for r in read(OUT/"genuine.json"):
        forward=sum(a["predict_s"] for a in r["actions"])
        rows.append(dict(policy=r["policy"],role=r["role"],repeat=r["repeat"],cold=any(a["cold"] for a in r["actions"]),
                         elapsed=r["elapsed_s"],load=sum(a["load_s"] for a in r["actions"]),forward=forward,
                         forward_error=forward-r["trace"]["estimated_s"],allocated=r["allocated"],reserved=r["reserved"],rss=r["rss"]))
    pd.DataFrame(rows).to_csv(OUT/"cost-comparison.csv",index=False)
    selected=summary.set_index("policy").loc[["single","dual","format","disagreement","always_two","four","production_local"]]
    fig,axes=plt.subplots(1,2,figsize=(8.5,3.5),constrained_layout=True)
    for ax,col,title in zip(axes,["coverage","heads"],["Decision coverage (%)","Mean detectors executed"]):
        ax.barh(["TruFor","Dual exit","Format exit","Disagreement","Always two","Four + profile","Production local"],
                selected[col]*(100 if col=="coverage" else 1),color="#187e82")
        ax.set_title(title); ax.invert_yaxis()
    fig.savefig(OUT/"accuracy-cost.png",dpi=150)
    plt.close(fig)
    print(summary[["policy","tp","fp","fn","coverage","risk","heads","resolved_pair","new_errors_pair"]].round(3).to_string(index=False))


if __name__=="__main__":
    main()
