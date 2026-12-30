"""Matched CPU selection tables. No detector inference or threshold optimization."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .evidence import OUT,ROOT,LIMITS,sha,read,upstream,save,require_match,eligible,frontier
from .registry import JPEG,PNG


def table(stage,name):
    return pd.read_csv(upstream(stage,name))


def image():
    data=table(6,"per-image.csv")
    ref=data[data.policy=="always_two"]
    keys=["family","arm","key","y"]
    stats=table(6,"metrics.csv")
    for name,g in data.groupby("policy"):
        require_match(ref,g,keys)
        truth=g.y.eq(1)
        yes=g.decision.eq("positive")
        row=stats[(stats.policy==name)&(stats.arm=="all")].iloc[0]
        if row.tp!=sum(yes&truth) or row.fp!=sum(yes&~truth) or row.n!=len(g):
            raise ValueError("image count mismatch")
    stats["abstention_rate"]=stats.abstentions/stats.n
    stats["missing_scores"]=stats.n-stats.auc_n
    for limit in LIMITS:
        stats[f"fpr_within_{int(limit*100)}pct"]=[eligible(v,limit,True) for v in stats.fpr]
    stats["pareto"]=False
    for _,g in stats.groupby("arm"):
        stats.loc[g.index,"pareto"]=frontier(g[["recall","coverage","risk","fpr","heads"]].to_numpy()*[1,1,-1,-1,-1])
    stats.to_csv(OUT/"integrity.csv",index=False)
    early=table(6,"paired-intervals.csv")
    early.to_csv(OUT/"image-paired-deltas.csv",index=False)
    historical=pd.DataFrame(read(upstream(2,"cv-predictions.json")))
    a=historical[historical.policy=="two"].copy()
    b=historical[historical.policy=="two_plus_jpeg"].copy()
    cols=["family","arm","y"]
    require_match(a,b,cols)
    joined=a.merge(b,on=cols,suffixes=("_two","_jpeg"),validate="one_to_one")
    results=[]
    for arm,g in joined.groupby("arm"):
        for y,grp in g.groupby("y"):
            delta=grp.decision_jpeg.astype(float)-grp.decision_two.astype(float)
            ci=bootstrap(delta)
            results.append(dict(arm=arm,endpoint="recall" if y else "fpr",families=len(grp),
                                two=grp.decision_two.mean(),two_plus_jpeg=grp.decision_jpeg.mean(),
                                difference=delta.mean(),lo=ci[0],hi=ci[1]))
    pd.DataFrame(results).to_csv(OUT/"jpeg-feature-ablation.csv",index=False)
    return stats


def bootstrap(d):
    d=np.asarray(d,dtype=float)
    draws=np.random.default_rng(2028).integers(0,len(d),size=(5000,len(d)))
    return np.quantile(d[draws].mean(axis=1),[.025,.975])


def spatial():
    routes=table(6,"spatial-images.csv")
    j=table(3,"per-image.csv")
    p=table(4,"per-image.csv")
    records=[];cases=[]
    for fmt,stage,options in [("JPEG",3,JPEG),("PNG",4,PNG)]:
        baseline=routes[(routes.format==fmt)&(routes.policy=="full")].copy()
        if len(baseline)!=(30 if stage==3 else 12):
            raise ValueError("unsupported spatial cohort")
        inputs={r["sha256"]:r for r in read(upstream(stage,"cases.json")) if r["condition"]=="original" and r["group"]=="probe"}
        for key in baseline.key:
            case=inputs[key]
            if stage==3:
                mask=read(upstream(3,"per-input/"+key+".json"))["reference_sha256"]
            else:
                mask=case["mask_sha256"]
            if case["mask"] and sha(ROOT/case["mask"])!=mask:
                raise ValueError("reference mask changed")
            cases.append(dict(key=key,format=fmt,label=int(case["label"]),family=case["family"],reference_sha256=mask))
        for policy in options:
            for row in baseline.itertuples():
                if fmt=="JPEG":
                    chosen=policy
                    if policy=="selective":
                        chosen=routes[(routes.key==row.key)&(routes.policy=="selective")].iloc[0].choice
                        chosen={"full":"trufor","strict":"cand_c_high_only"}[chosen]
                    g=j[(j.key==row.key)&(j.group=="probe")&(j.condition=="original")&(j.arm=="pair8")&(j.policy==chosen)]
                    fine=tiles=0
                    heads=1 if chosen in {"trufor","catnet"} else 2
                else:
                    model,chosen=PNG[policy]
                    if policy=="selective":
                        chosen=routes[(routes.key==row.key)&(routes.policy=="selective")].iloc[0].choice
                    g=p[(p.key==row.key)&(p.model==model)&(p.arm==("full" if chosen=="full" else "tiles"))&(p.policy==chosen)]
                    heads=1
                    tiles=int(g.iloc[0].tiles) if len(g)==1 else None
                    fine=0. if chosen=="full" else float(g.iloc[0].coverage) if len(g)==1 else None
                    if chosen=="focus_one":
                        fine=routes[(routes.key==row.key)&(routes.policy=="focus")].iloc[0].fine_coverage
                if len(g)!=1 or int(g.iloc[0].label)!=row.y or g.iloc[0].family!=row.family:
                    raise ValueError("nonunique or incompatible spatial evidence")
                r=g.iloc[0]
                if pd.isna(r.highlighted) or (row.y and pd.isna(r.iou)):
                    raise ValueError("missing registered spatial result")
                records.append(dict(format=fmt,policy=policy,key=row.key,family=row.family,y=row.y,dataset=r.cohort,
                                    heads=heads,tiles=tiles,coarse=1.,fine=fine,
                                    **{c:r[c] for c in ("iou","dice","recall","region_recall","highlighted","false_regions")}))
    save("spatial-cohorts.json",cases)
    df=pd.DataFrame(records)
    df.to_csv(OUT/"spatial-observations.csv",index=False)
    result=[]; intervals=[]
    for (fmt,policy),g in df.groupby(["format","policy"]):
        ref=df[(df.format==fmt)&(df.policy==("trufor" if fmt=="JPEG" else "fused_full"))]
        require_match(ref,g,["key","family","y","dataset"])
        for cohort,s in [("all",g),*g.groupby("dataset")]:
            a=s[s.y==1]; b=s[s.y==0]
            area=b.highlighted.mean()
            result.append(dict(format=fmt,policy=policy,dataset=cohort,edits=len(a),controls=len(b),iou=a.iou.mean(),
                               dice=a.dice.mean(),pixel_recall=a.recall.mean(),region_recall=a.region_recall.mean(),
                               benign_mean=area,benign_max=b.highlighted.max(),false_regions=b.false_regions.mean(),
                               heads=s.heads.mean(),tiles=s.tiles.mean(),coarse=s.coarse.mean(),fine=s.fine.mean(),
                               **{f"mean_within_{int(l*100)}pct":eligible(area,l,len(b)>0) for l in LIMITS},
                               **{f"violations_{int(l*100)}pct":int((b.highlighted>l).sum()) if len(b) else None for l in LIMITS}))
        if fmt=="PNG":
            for label,col in [(1,"iou"),(0,"highlighted")]:
                u=g[g.y==label].set_index("family").sort_index()[col]
                v=ref[ref.y==label].set_index("family").sort_index()[col]
                if len(u)!=6 or not u.index.is_unique:raise ValueError("PNG family count")
                dif=u-v
                lo,hi=bootstrap(dif)
                intervals.append(dict(policy=policy,metric=col,families=6,delta=dif.mean(),lo=lo,hi=hi))
    result=pd.DataFrame(result)
    result["pareto"]=None
    for fmt,s in result[result.dataset=="all"].groupby("format"):
        result.loc[s.index,"pareto"]=frontier(s[["iou","pixel_recall","benign_mean","benign_max","false_regions","heads","tiles"]].to_numpy()*[1,1,-1,-1,-1,-1,-1])
    result.to_csv(OUT/"spatial.csv",index=False)
    pd.DataFrame(intervals).to_csv(OUT/"png-paired-deltas.csv",index=False)
    return result


def main():
    i=image(); s=spatial()
    measured=table(6,"cost-comparison.csv")
    cost=[]
    for policy,rows in measured.groupby("policy"):
        warm=rows[rows["repeat"]==1]
        cost.append(dict(policy=policy,executions=len(rows),warm_n=len(warm),families=1,format="500 JPEG",
                         cold_first_wall_s=rows.iloc[0].elapsed,warm_mean_s=warm.elapsed.mean(),
                         warm_p95_s=warm.elapsed.quantile(.95),peak_allocated_bytes=rows.allocated.max(),
                         peak_reserved_bytes=rows.reserved.max(),max_sampled_rss=rows.rss.max(),
                         forward_minus_estimated_s=warm.forward_error.mean()))
    pd.DataFrame(cost).to_csv(OUT/"measured-cost.csv",index=False)
    case=pd.read_csv(OUT/"spatial-observations.csv")
    area={}
    for stage,col in [(3,"area"),(4,"truth_area")]:
        original=table(stage,"per-image.csv").query("group=='probe' and condition=='original' and label==1")
        for key,fraction in original[["key",col]].dropna().drop_duplicates().itertuples(index=False,name=None):
            area[key]="below 1%" if fraction<.01 else "1% to 5%" if fraction<=.05 else "above 5%"
    case["mask_size"]=case.key.map(area)
    case[case.y==1].groupby(["format","policy","mask_size"]).agg(images=("key","size"),iou=("iou","mean"),
            pixel_recall=("recall","mean")).to_csv(OUT/"edit-size.csv")
    cal=table(5,"metrics.csv")
    cal[cal.condition=="all"].to_csv(OUT/"local-calibration.csv",index=False)
    current=table(5,"risk-coverage.csv")
    current[current.signal=="two_plus_jpeg"].to_csv(OUT/"abstention.csv",index=False)
    compare=i[i.arm=="all"].set_index("policy")
    fig,axes=plt.subplots(1,2,figsize=(9,3.6),constrained_layout=True)
    selected=compare.loc[["always_two","single_fused","dual","disagreement"]]
    labels=["Fixed pair","FUSED alone","Dual exit","Disagreement"]
    for ax,col,title in zip(axes,["fp","tp"],["False alarms / 68 controls","Edits detected / 68 edits"]):
        ax.barh(labels,selected[col],color="#286a76")
        ax.invert_yaxis(); ax.set_title(title)
        for k,v in enumerate(selected[col]):ax.text(v,k," "+str(v),va="center")
        ax.set_xlim(0,max(selected[col])*1.18)
    fig.savefig(OUT/"matched-integrity.png",dpi=150);plt.close(fig)
    print(s[s.dataset=="all"][["format","policy","iou","benign_mean","benign_max","false_regions"]].round(4).to_string(index=False))


if __name__=="__main__":
    main()
