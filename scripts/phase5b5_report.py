"""Aggregate development forecasts, operating points, drift screens and uncertainty."""
import math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score,average_precision_score
from research.phase5b3.spatial_fusion import paired_family_bootstrap
from scripts.phase5b5_study import OUT,ROOT,read,save,sha,upper_bound,read5b1


def main():
    df=pd.DataFrame(read(OUT/"decisions.json"))
    metrics=pd.read_csv(OUT/"metrics.csv")
    data=df[(df.signal=="two_plus_jpeg")&(df.method=="identity")]
    alter=df[(df.signal=="two_plus_jpeg")&(df.method=="platt")]
    def errors(g):
        return g.assign(error=(g.forecast-g.y)**2).groupby("family").error.mean().sort_index()
    first,second=errors(data),errors(alter)
    assert first.index.equals(second.index)
    bootstrap=paired_family_bootstrap(second,first)
    shifts=[]
    for label,g in df[df.domain=="pooled"].groupby(["signal","method"]):
        a=g[g.format=="JPEG"];b=g[g.format=="PNG"]
        shifts.append(dict(signal=label[0],method=label[1],jpeg_mean=a.forecast.mean(),png_mean=b.forecast.mean(),
            ks_distance=ks_2samp(a.forecast,b.forecast).statistic,
            jpeg_error=((a.forecast-a.y)**2).mean(),png_error=((b.forecast-b.y)**2).mean(),
            disagreement_correct=g.disagreement[(g.forecast>.5)==g.y].mean(),disagreement_error=g.disagreement[(g.forecast>.5)!=g.y].mean()))
    pd.DataFrame(shifts).to_csv(OUT/"shift-and-disagreement.csv",index=False)
    decisions=[]
    for (signal,method,domain),g in df.groupby(["signal","method","domain"]):
        benign=g[g.y==0].groupby("family").decision.apply(lambda x:x.eq("positive").any())
        decisions.append(dict(signal=signal,method=method,domain=domain,benign_families=len(benign),
            families_flagged=int(benign.sum()),descriptive_upper95=upper_bound(int(benign.sum()),len(benign)),
            positive_decisions=int(g.decision.eq("positive").sum()),negative_decisions=int(g.decision.eq("negative").sum()),
            abstentions=int(g.decision.eq("abstain").sum()),full_conformal_sets=sum(len(s)==2 for s in g.conformal),
            conformal_contains_label=sum(y in s for y,s in zip(g.y,g.conformal))))
    save(OUT/"operating-points.json",decisions)
    old=pd.DataFrame(read5b1("factorial.json"))
    old["y"]=(old.role=="edit").astype(int)
    frozen=pd.DataFrame(read(ROOT/"research/phase5b2/v1/cv-predictions.json"))
    baselines=[]
    for signal,g in frozen.groupby("policy"):
        baselines.append(dict(signal=signal,n=len(g),auc=roc_auc_score(g.y,g.score),ap=average_precision_score(g.y,g.score),
            fpr=g.decision[g.y==0].mean(),sensitivity=g.decision[g.y==1].mean(),design="historical 5B.2 folds or fixed detector"))
    pd.DataFrame(baselines).to_csv(OUT/"historical-reference.csv",index=False)
    temp=pd.read_csv(OUT/"temperature-shift.csv")
    save(OUT/"comparisons.json",dict(delta_brier_platt_minus_identity=bootstrap,temperature_cases=len(temp),
        temperature_families=temp.family.nunique(),softmax_replay_max_error=float((temp.original-temp.raw_softmax).abs().max()),
        temperature_brier=float(((temp.forecast-temp.y)**2).mean()),unscaled_softmax_brier=float(((temp.raw_softmax-temp.y)**2).mean()),
        prior_prevalence=.5,deployment_prevalence=None))
    diagrams=pd.read_csv(OUT/"reliability.csv")
    fig,axes=plt.subplots(1,2,figsize=(10,4.5),layout="constrained")
    axes[0].plot([0,1],[0,1],"--",color=".55")
    for method,col in [("identity","#167078"),("platt","#ac522f")]:
        pts=diagrams[(diagrams.signal=="two_plus_jpeg")&(diagrams.condition=="all")&(diagrams.method==method)&(diagrams.binning=="bins")].dropna()
        axes[0].plot(pts.forecast,pts.observed,"o-",color=col,label=method)
        for r in pts.itertuples():
            axes[0].annotate(str(r.n),(r.forecast,r.observed),xytext=(3,4 if method=="platt" else -12),textcoords="offset points",fontsize=7)
        risk=pd.read_csv(OUT/"risk-coverage.csv")
        risk=risk[(risk.signal=="two_plus_jpeg")&(risk.method==method)&(risk.gate!="dual")]
        axes[1].plot(risk.coverage,risk.risk,"o-",color=col,label=method)
    axes[0].set(xlabel="Mean held-family forecast",ylabel="Observed edit fraction",title="Reliability (labels give image counts)",xlim=(-.04,1.04),ylim=(-.07,1.07))
    axes[1].set(xlabel="Fraction receiving a decision",ylabel="Error among accepted images",title="Selective risk on 17 source families")
    for ax in axes: ax.legend()
    fig.savefig(OUT/"development-calibration.png",dpi=170)
    plt.close(fig)
    tasks=dict(origin="whole-image synthetic vs camera, consumed synthetic_probe",image_integrity="local edit vs paired source",
               facial_integrity="face manipulation vs source, grouped by recorded ID",spatial="edit mask overlap and benign regions per image",
               provenance="credential verification evidence only; no probabilistic label")
    save(OUT/"task-registry.json",tasks)
    save(OUT/"precision-plan.json",dict(zero_fp_families={str(v):math.ceil(math.log(.05)/math.log(1-v)) for v in [.01,.02,.05]},
         sensitivity_wilson_worst_case_halfwidth_0_10=97,independent_fit=0,independent_threshold=0,
         independent_validation=0,final_provisioned=False,paired_iou="Requires independent pilot variance and target difference"))
    inventory=read(ROOT/"research/phase5b3/v1/detector-inventory.json")["detectors"]
    manifest=read(ROOT/"config/checkpoint_manifest.json")
    save(OUT/"detector-inventory.json",dict(spatial_and_edit=inventory,checkpoint_sources=manifest,
         production_face=read(ROOT/"config/ensemble.json"),production_combined=read(ROOT/"config/combined.json"),
         production_edit=read(ROOT/"config/advanced_edits.json"),tasks=tasks))
    save(OUT/"methods.json",dict(identity="forecast link only",platt="nonnegative slope, mean NLL + .005*slope squared",
         temperature="positive inverse T in [.01,100], true binary FP16 logit difference",beta="monotone nonnegative log terms, clip 1e-8, L2",
         isotonic="increasing interpolation; constant extrapolation; facial development only"))


if __name__=="__main__":
    main()

