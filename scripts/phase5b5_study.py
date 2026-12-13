"""Replay consumed scores on CPU and separate each fitting and selection role by family."""
import json
import platform
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from scipy.special import xlogy
from sklearn.metrics import roc_auc_score,average_precision_score,matthews_corrcoef
from research.phase5b5.calibration import fit,predict,apply_profile,decision,conformal_q,upper_bound,disjoint,digest
from scripts.phase5b2_policies import model,read5b1
from scripts.phase5b_controls import ROOT,save,sha
from scripts.phase5b3_maps import read,checked

OUT=ROOT/"research/phase5b5/v1"


def reliability(y,p,edges):
    bins=np.searchsorted(edges[1:-1],p,side="right")
    return [dict(left=float(l),right=float(h),n=int((bins==i).sum()),
                 forecast=float(p[bins==i].mean()) if (bins==i).any() else None,
                 observed=float(y[bins==i].mean()) if (bins==i).any() else None)
            for i,(l,h) in enumerate(zip(edges,edges[1:]))]


def metrics(g):
    y=g.y.to_numpy()
    p=g.forecast.to_numpy()
    bins=reliability(y,p,np.linspace(0,1,6))
    adaptive=reliability(y,p,np.unique(np.r_[0,np.quantile(p,[.2,.4,.6,.8]),1]))
    def ece(b):
        return sum(r["n"]*abs(r["observed"]-r["forecast"]) for r in b if r["n"])/len(y)
    err=p-y
    q=np.clip(p,1e-12,1-1e-12)
    yes=p>.5
    tp=int(sum(yes & (y==1))); fp=int(sum(yes & (y==0)))
    tn=int(sum(~yes & (y==0))); fn=int(sum(~yes & (y==1)))
    z=np.log(q/(1-q))
    slope=intercept=None
    if np.ptp(z)>1e-6:
        from sklearn.linear_model import LogisticRegression
        net=LogisticRegression(C=1e4,max_iter=1000).fit(z[:,None],y)
        slope=float(net.coef_[0,0]); intercept=float(net.intercept_[0])
    return dict(n=len(y),families=g.family.nunique(),prevalence=y.mean(),brier=np.mean(err**2),
                nll=-np.mean(y*np.log(q)+(1-y)*np.log1p(-q)),ece=ece(bins),adaptive_ece=ece(adaptive),
                mce=max(abs(r["observed"]-r["forecast"]) for r in bins if r["n"]),auc=roc_auc_score(y,p),
                ap=average_precision_score(y,p),sensitivity=tp/(tp+fn),specificity=tn/(tn+fp),fpr=fp/(tn+fp),
                fnr=fn/(tp+fn),balanced_accuracy=.5*(tp/(tp+fn)+tn/(tn+fp)),mcc=matthews_corrcoef(y,yes),
                ppv=tp/(tp+fp) if tp+fp else None,npv=tn/(tn+fn) if tn+fn else None,
                slope=slope,intercept=intercept,bins=bins,adaptive_bins=adaptive)


def main():
    stamp=datetime.now(timezone.utc).isoformat()
    configs=read(ROOT/"research/phase5b3/v1/detector-inventory.json")["detectors"]
    pins={r["id"]:(r["model_revision"],r["checkpoint_digest"]) for r in configs}
    records=read5b1("factorial.json")
    controls={(r["family"],r["arm"],r["role"]):r for r in read5b1("controls.json")["rows"]}
    df=pd.DataFrame([dict(**r["scores"],family=r["family"],arm=r["arm"],y=int(r["role"]=="edit"),
        key=controls[r["family"],r["arm"],r["role"]]["sha256"],margin=r["margin"]) for r in records])
    df["format"]=np.where(df.arm.str.endswith("jpeg"),"JPEG","PNG")
    groups=sorted(df.family.unique(),key=digest)
    blocks=[groups[i::4] for i in range(4)]
    disjoint(blocks)
    rows=[];profiles=[];splits=[]
    profile_cfg=digest(read(ROOT/"config/advanced_edits.json"))
    for k in range(4):
        training,calibration,selection,evaluation=[blocks[(k+j)%4] for j in range(4)]
        splits.append(dict(base=training,calibration=calibration,selection=selection,evaluation=evaluation))
        a,b,c,d=[df.family.isin(v) for v in (training,calibration,selection,evaluation)]
        jpeg=(df.format=="JPEG").astype(float)
        X=np.column_stack([df.trufor,df.fused_sofake,jpeg,jpeg*df.trufor,jpeg*df.fused_sofake])
        net=model().fit(X[a],df.y[a])
        df["two_plus_jpeg"]=net.predict_proba(X)[:,1]
        scaler,lr=net.steps[0][1],net.steps[1][1]
        stack=dict(mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),coef=lr.coef_[0].tolist(),
                   intercept=float(lr.intercept_[0]),features=["trufor","fused_sofake","jpeg","jpeg*trufor","jpeg*fused_sofake"],
                   fit_keys=sorted(df.key[a]))
        for signal,method,domain in [("two_plus_jpeg","identity","pooled"),("two_plus_jpeg","platt","pooled"),
              ("trufor","platt","pooled"),("trufor","platt","JPEG"),("trufor","platt","PNG"),
              ("fused_sofake","platt","pooled"),("margin","platt","pooled")]:
            use=(df.format==domain) if domain!="pooled" else pd.Series(True,index=df.index)
            bb,cc,dd=[df[v & use] for v in (b,c,d)]
            semantics="forecast" if signal=="two_plus_jpeg" else "bounded_score"
            fitted=fit(bb[signal],bb.y,method,semantics)
            val=cc.assign(p=predict(fitted,cc[signal]))
            high=max(.5,float(val.p[val.y==0].max()))
            low=min(.5,float(val.p[val.y==1].min()))
            fam_errors=np.where(val.y==1,1-val.p,val.p)
            q=conformal_q(val.assign(error=fam_errors).groupby("family").error.max())
            required=[signal] if signal in pins else (["trufor","fused_sofake"] if signal=="two_plus_jpeg" else list(records[0]["scores"]))
            ctx=dict(schema=1,task="image_integrity",signal=signal,domain=domain,formats=[domain] if domain!="pooled" else ["JPEG","PNG"],
                scope="MagicBrush matched 500/1024 development arms",engine=profile_cfg,
                checkpoints={m:pins[m] for m in required},semantics=semantics,positive="local edit")
            profile=dict(context=ctx,fit=fitted,cutoffs=[low,high],conformal_q=q,method=method,status="development",
                fit_manifest=digest(bb[["family","key","y"]].values.tolist()),family_digest=digest(calibration),
                fold=k,positive=int(bb.y.sum()),negative=int((bb.y==0).sum()),prevalence=float(bb.y.mean()),
                base=stack if signal=="two_plus_jpeg" else None,fit_utc=stamp,seed=2028,software=[platform.python_version(),sklearn.__version__],
                configuration=sha((OUT/"PROTOCOL.md").read_bytes()),selection_manifest=digest(sorted(cc.key)))
            profile["id"]=digest(profile)
            profiles.append(profile)
            for _,r in dd.iterrows():
                result=apply_profile(profile,ctx,float(r[signal]),actual_format=r.format,arm=r.arm,expected_id=profile["id"])
                p=result["forecast"]
                rows.append(dict(profile=profile["id"],fold=k,family=r.family,key=r.key,arm=r.arm,format=r.format,y=r.y,
                    signal=signal,method=method,domain=domain,raw=r[signal],forecast=p,decision=result["decision"],
                    entropy=float(-xlogy(p,p)-xlogy(1-p,1-p)),margin=abs(2*p-1),disagreement=float(np.std([r.trufor,r.fused_sofake])),
                    conformal=[i for i,s in enumerate([p,1-p]) if s<=q]))
    save(OUT/"folds.json",splits);save(OUT/"profiles.json",profiles);save(OUT/"decisions.json",rows)
    data=pd.DataFrame(rows)
    stats=[];risks=[];family=[];diagrams=[]
    for labels,g in data.groupby(["signal","method","domain"]):
        key=dict(zip(["signal","method","domain"],labels))
        for fmt,sub in [("all",g),*g.groupby("format"),*g.groupby("arm")]:
            m=metrics(sub)
            for typ in ["bins","adaptive_bins"]:
                diagrams.extend(dict(**key,condition=fmt,binning=typ,**r) for r in m.pop(typ))
            stats.append(dict(**key,condition=fmt,**m))
        for group,sub in g.groupby("family"):
            family.append(dict(**key,family=group,brier=((sub.forecast-sub.y)**2).mean(),n=len(sub)))
        for gate in ["dual",0.,.2,.4,.6,.8]:
            keep=g.decision.ne("abstain") if gate=="dual" else g.margin.ge(gate)
            sub=g[keep]
            risks.append(dict(**key,gate=gate,n=len(g),accepted=len(sub),coverage=keep.mean(),risk=((sub.forecast>.5)!=sub.y).mean() if len(sub) else None))
    for name,v in [("metrics",stats),("risk-coverage",risks),("family-comparisons",family),("reliability",diagrams)]:
        pd.DataFrame(v).to_csv(OUT/(name+".csv"),index=False)
    print(len(rows),"held-family forecasts;",len(profiles),"development profiles")


if __name__=="__main__":
    main()

