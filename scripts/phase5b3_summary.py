"""Produce matched development comparisons, uncertainty estimates and a measured figure."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scripts.phase5b3_maps import OUT, CACHE, MODELS, ROOT, read, save, sha
from research.phase5b3.spatial_fusion import paired_family_bootstrap


def summary(df):
    records=[]
    for (arm,policy),grp in df.groupby(["arm","policy"]):
        edits=grp[grp.label==1]
        controls=grp[grp.label==0]
        records.append(dict(arm=arm,policy=policy,edits=edits.iou.count(), controls=controls.highlighted.count(),
            iou=edits.iou.mean(),recall=edits.recall.mean(),dice=edits.dice.mean(),
            benign_area=controls.highlighted.mean(),benign_regions=controls.false_regions.mean(),
            region_recall=edits.region_recall.mean(), median_ms=1000*grp.total_s.median()))
    return pd.DataFrame(records)


def probe_missing(cases):
    return sum(c["group"]=="probe" and int(c["label"])==1 and not c["mask"] for c in cases)


def main():
    cases=read(OUT/"cases.json")
    rows=[]
    for case in cases:
        key=case["sha256"]
        record=read(OUT/"per-input"/(key+".json"))
        frac=record["truth_fraction"]
        for r in record["observations"]:
            t=r["timings"]
            rows.append(dict(group=case["group"],cohort=case["cohort"],family=case["family"],
                family_known=bool(case.get("source_group")) or case["group"]=="fixture",key=key,
                condition=case["condition"],label=int(case["label"]),area=frac,
                arm=r["arm"],policy=r["policy"],category=r["category"],replay=r["historical_match"],
                total_s=sum(t[k] for k in ("components_s","alignment_s","graph_s","fusion_s")),
                **r["metrics"]))
    df=pd.DataFrame(rows)
    df.to_csv(OUT/"per-image.csv",index=False)
    probe=df[(df.group=="probe") & df.area.notna()].copy()
    probes={"paired_jpeg":probe[~probe.cohort.isin(["CocoGlide"])],"cross_format":probe}
    results={}
    budgets=[]
    for cohort,data in probes.items():
        table=summary(data)
        n=data[data.label==1].key.nunique()
        m=data[data.label==0].key.nunique()
        table["full_coverage"]=(table.edits==n)&(table.controls==m)
        complete=table[table.full_coverage]
        def pareto(r):
            others=complete[(complete.iou>=r.iou)&(complete.recall>=r.recall)&
                 (complete.benign_area<=r.benign_area)&(complete.benign_regions<=r.benign_regions)]
            return not ((others.iou>r.iou)|(others.recall>r.recall)|(others.benign_area<r.benign_area)|
                        (others.benign_regions<r.benign_regions)).any()
        table["pareto"]=table.apply(lambda r: bool(r.full_coverage and pareto(r)),axis=1)
        table.to_csv(OUT/(cohort+"-summary.csv"),index=False)
        for ceiling in [.01,.02,.05]:
            eligible=complete[complete.benign_area<=ceiling].sort_values("iou",ascending=False)
            for category, pool in [("any",eligible),("standalone",eligible[eligible.policy.isin(MODELS)]),
                                   ("candidate",eligible[eligible.policy.str.startswith("cand_")])]:
                row=pool.iloc[0] if len(pool) else None
                budgets.append(dict(cohort=cohort,ceiling=ceiling,category=category,
                    best=row.policy if row is not None else None,arm=row.arm if row is not None else None,
                    iou=row.iou if row is not None else None,benign_area=row.benign_area if row is not None else None,
                    eligible=len(pool)))
        results[cohort]=table
    save(OUT/"budget-comparisons.json",budgets)
    strata=probe[(probe.label==1)&probe.area.gt(0)].copy()
    strata["stratum"]=pd.cut(strata.area,[0,.01,.05,.15,1.01],right=False,labels=["tiny","small","medium","large"])
    strata.groupby(["stratum","arm","policy"],observed=True).iou.agg(["count","mean","median"]).to_csv(OUT/"size-strata.csv")
    probe.groupby(["cohort","label","arm","policy"]).agg(images=("key","nunique"),iou=("iou","mean"),
        highlighted=("highlighted","mean"),recall=("recall","mean")).to_csv(OUT/"dataset-means.csv")
    compression=df[df.group=="compression"]
    compression.groupby(["condition","label","arm","policy"]).agg(images=("key","nunique"),iou=("iou","mean"),
        highlighted=("highlighted","mean"),recall=("recall","mean")).to_csv(OUT/"compression.csv")
    family=probe[(probe.arm=="all8")&(probe.label==1)&probe.family_known].pivot_table(index="family",columns="policy",values="iou")
    family.to_csv(OUT/"known-family-iou.csv")
    paired={}
    for candidate in family.columns[family.columns.str.startswith("cand_")]:
        for baseline in ["trufor","sota_top","fused_sofake","fused_opensdi","union","intersection","supported_components"]:
            pair=family[[candidate,baseline]].dropna()
            if len(pair)>1:
                paired[candidate+" vs "+baseline]=paired_family_bootstrap(pair[candidate],pair[baseline])
    matched=probe[(probe.label==1)&probe.family_known].pivot_table(index="family",columns=["arm","policy"],values="iou")
    for a in ["cand_c_high_only","cand_c_peak_compact"]:
        for b in ["trufor","fused_sofake"]:
            pair=matched[[("pair8",a),("all8",b)]].dropna()
            paired[f"pair8 {a} vs all8 {b}"]=paired_family_bootstrap(pair.iloc[:,0],pair.iloc[:,1])
    save(OUT/"known-family-differences.json",paired)
    table=results["paired_jpeg"]
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    group=table[(table.arm=="pair8")&table.full_coverage]
    for _,r in group.iterrows():
        axes[0].scatter(100*r.benign_area,r.iou,color="teal" if r.policy.startswith("cand_") else "#945728")
        if r.policy in ("intersection","union","trufor","catnet","cand_a_sym20"):
            axes[0].annotate(r.policy,(100*r.benign_area,r.iou),fontsize=8)
    axes[0].set(xlabel="Mean control area highlighted (%)",ylabel="Mean edit IoU",title="18 edited and 12 control JPEGs")
    sub=compression[(compression.arm=="pair8")&(compression.label==1)]
    for name in ["trufor","catnet","union","intersection","cand_a_sym20"]:
        means=sub[sub.policy==name].groupby("condition").iou.mean().reindex(["q50_sub2","q75_sub2","q85_sub2","q95_sub2"])
        axes[1].plot([50,75,85,95],means,marker="o",label=name)
    axes[1].set(xlabel="JPEG quality (4:2:0)",ylabel="Mean edit IoU",title="Two fixed edit parents")
    axes[1].legend(fontsize=8)
    fig.savefig(OUT/"development-tradeoffs.png",dpi=170)
    plt.close(fig)
    raw=df[(df.group=="probe")&df.replay.notna()]
    save(OUT/"replay.json",dict(compared=len(raw),matched=int(raw.replay.sum()),
                                mismatches=raw[raw.replay==False][["key","policy"]].to_dict("records")))
    known={c["family"] for c in cases if c.get("source_group") or c["group"]=="fixture"}
    save(OUT/"partition-audit.json",dict(cases=len(cases),unique_inputs=len({c["sha256"] for c in cases}),
        known_groups=sorted(known),development_only=True, calibration_families=0,validation_families=0,
        final_evaluation_families=0,unresolved_originals=sum(c["group"]=="probe" and not c.get("source_group") for c in cases),
        unmasked_edits_excluded=probe_missing(cases),compression_parents=sorted({c["parent"] for c in cases if c["group"]=="compression"}),
        reference_types=["publisher mask","labeled authentic control","constructed exact pixel difference","unavailable"],
        limitations="Unknown mirror family IDs; possible model training overlap; reused material; derivative families remain together."))
    resources={}
    for name in MODELS:
        logs=read(OUT/(name+"-maps.json"))
        timed=[v for v in logs.values() if "seconds" in v]
        resources[name]=dict(forwards=len(timed),median_s=float(np.median([v["seconds"] for v in timed])),
                             peak_gpu_gib=max(v["peak_gpu_bytes"] for v in timed)/2**30)
    payloads=[read(p) for p in (OUT/"per-input").glob("*.json")]
    save(OUT/"resources.json",dict(detectors=resources,
        cached_map_bytes=sum(p.stat().st_size for p in (CACHE/"maps").glob("*.npz")),
        peak_evaluator_process_gib=max(r["peak_rss_bytes"] for r in payloads)/2**30,
        median_all_arms_per_input_s=float(np.median([r["seconds"] for r in payloads])),
        pixels_range=[min(r["pixels"] for r in payloads),max(r["pixels"] for r in payloads)]))
    print(pd.DataFrame(budgets).to_string(index=False))


if __name__=="__main__":
    main()
