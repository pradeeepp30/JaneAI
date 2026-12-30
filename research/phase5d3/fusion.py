"""One prespecified simplification of 5B.2: remove both format-score interactions."""
import json
import numpy as np
from sklearn.metrics import brier_score_loss,roc_auc_score,roc_curve
from research.phase5d3.intake import OUT,read5b1,model
from pathlib import Path


def features(a,b,j,interactions):
    return [a,b,j]+([a*j,b*j] if interactions else [])


def fit(x,y,g):
    est=model().fit(x,y)
    s=est.predict_proba(x)[:,1]
    cutoff=np.quantile([s[(g==f)&(y==0)].max() for f in set(g)],.95,method="higher")
    return est,cutoff


def run():
    rows=read5b1("factorial.json");g=np.array([r["family"] for r in rows]);y=np.array([r["role"]=="edit" for r in rows])
    prod=json.loads(Path("research/phase5b6/v1/production-assessments.json").read_text())
    pr={(r["family"],r["arm"],r["y"]):r["assessment"]["integrity"] for r in prod}
    matched=np.array([(r["family"],r["arm"],int(l)) in pr for r,l in zip(rows,y)])
    truth=[r["assessment"]["integrity"] for r in prod]
    pf=sum(r["y"]==0 and t=="Suspected manipulation" for r,t in zip(prod,truth))/sum(r["y"]==0 for r in prod)
    report={"production":dict(n=len(prod),fpr=pf,recall=sum(r["y"]==1 and t=="Suspected manipulation" for r,t in zip(prod,truth))/sum(r["y"] for r in prod),
                              coverage=sum(t in ("Suspected manipulation","No manipulation detected") for t in truth)/len(prod))}
    exposure={r["id"]:r["exposure"] for r in json.loads((OUT/"intake.json").read_text())}
    fresh=json.loads((OUT/"forwards.json").read_text())
    for interaction in [True,False]:
        X=np.array([features(r["scores"]["trufor"],r["scores"]["fused_sofake"],int(r["arm"].endswith("jpeg")),interaction) for r in rows])
        s=np.zeros(len(y));d=np.zeros(len(y),bool)
        for fam in sorted(set(g)):
            test=g==fam;net,cut=fit(X[~test],y[~test],g[~test]);s[test]=net.predict_proba(X[test])[:,1];d[test]=s[test]>cut
        f,t,_=roc_curve(y[matched],s[matched],drop_intermediate=False)
        est,cut=fit(X,y,g)
        new=[]
        for r in fresh:
            if r["model"]!="trufor":continue
            b=next(v["score"] for v in fresh if v["model"]=="fused_sofake" and v["key"]==r["key"])
            score=float(est.predict_proba([features(r["score"],b,int(r["arm"]=="jpeg85"),interaction)])[0,1])
            new.append(dict(family=r["source"],exposure=exposure[r["source"]],arm=r["arm"],edit=r["edit"],forecast=score,flag=bool(score>cut)))
        report["reference" if interaction else "additive"]=dict(n=len(y),coverage=1.,auc=roc_auc_score(y,s),brier=brier_score_loss(y,s),recall=d[y].mean(),fpr=d[~y].mean(),
                    matched_n=int(matched.sum()),descriptive_recall_at_production_fpr=t[f<=pf].max(),fresh_cut=cut,probe_predictions=new)
    (OUT/"fusion.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":run()
