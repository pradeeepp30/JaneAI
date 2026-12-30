"""Complement the image-integrity study with spatial, raw-logit and other task endpoints."""
import numpy as np
import pandas as pd
import cv2
from scipy.special import expit
from sklearn.metrics import roc_auc_score,average_precision_score
from scripts.phase5b5_study import OUT,ROOT,read,save,checked,metrics
from research.phase5b5.calibration import fit,predict,upper_bound
from research.phase5b3.spatial_fusion import compute_spatial_metrics
from PIL import Image


def spatial():
    stage3=ROOT/"research/phase5b3/v1"
    stage4=ROOT/"research/phase5b4/v1"
    jpeg=pd.read_csv(stage3/"per-image.csv")
    jpeg=jpeg[(jpeg.group=="probe")&(jpeg.arm=="pair8")&(~jpeg.cohort.isin(["CocoGlide","GPT-Image-1 edits"]))&
              jpeg.policy.isin(["trufor","catnet","union","supported_components","cand_c_high_only"])].copy()
    jpeg["format"]="JPEG"
    png=pd.read_csv(stage4/"per-image.csv")
    png=png[(png.cohort=="CocoGlide") & ((png.arm=="full") | ((png.arm=="tiles") & png.policy.isin(["scale_intersection","hann","scale_max"])))].copy()
    png["policy"]=png.model+"/"+png.policy
    rows=read(stage4/"cases.json")
    trial=[]
    for r in rows:
        if r["cohort"]!="CocoGlide":
            continue
        key=r["sha256"]
        path=ROOT/"results/phase5b4/display"/(key+".npz")
        checked(path,read(stage4/"geometry"/(key+".json"))["display_sha256"])
        with np.load(path,allow_pickle=False) as z:
            strength=np.minimum(z["fused_sofake_full"],z["fused_sofake_tiles"])
            truth=z["reference"].astype(bool)
        for t in [.4,.5,.6]:
            trial.append(dict(family=r["family"],key=key,label=int(r["label"]),threshold=t,
                              **compute_spatial_metrics(strength>=t,truth)))
    trial=pd.DataFrame(trial)
    trial.to_csv(OUT/"png-threshold-trials.csv",index=False)
    jpeg_trials=[]
    trufor=read(stage3/"trufor-maps.json")
    jpeg_keys=set(jpeg.key)
    for r in read(stage3/"cases.json"):
        key=r["sha256"]
        if r["group"]!="probe" or key not in jpeg_keys:
            continue
        record=trufor[key]
        checked(record["path"],record["sha256"])
        with np.load(record["path"],allow_pickle=False) as archive:
            strength=cv2.resize(archive["anomaly"],tuple(record["size"]))
        truth=np.zeros(strength.shape,bool)
        if r["mask"]:
            with Image.open(r["mask"]) as im:
                truth=np.asarray(im.convert("L"))>127
        for t in [.4,.5,.6]:
            mask=strength>=t
            _,_,stats,_=cv2.connectedComponentsWithStats(mask.astype("uint8"),connectivity=8)
            jpeg_trials.append(dict(key=key,label=int(r["label"]),threshold=t,
                region_pixels=stats[1:,-1].tolist(),**compute_spatial_metrics(mask,truth)))
    save(OUT/"jpeg-threshold-trials.json",jpeg_trials)
    choices=[]
    for family in sorted(trial.family.unique()):
        train=trial[trial.family!=family]
        eligible=train[train.label==0].groupby("threshold").highlighted.max()
        viable=eligible[eligible<=.05].index
        perf=train[(train.label==1)&train.threshold.isin(viable)].groupby("threshold").iou.mean()
        t=None if perf.empty else float(perf.idxmax())
        test=trial[(trial.family==family)&(trial.threshold==t)]
        choices.append(dict(family=family,threshold=t,iou=None if test.empty else float(test[test.label==1].iou.iloc[0]),
                            control_area=None if test.empty else float(test[test.label==0].highlighted.iloc[0])))
    save(OUT/"png-family-selection.json",choices)
    data=pd.concat([jpeg,png],ignore_index=True)
    data.to_csv(OUT/"spatial-images.csv",index=False)
    summary=[]
    for (fmt,policy),g in data.groupby(["format","policy"]):
        e=g[g.label==1];c=g[g.label==0]
        summary.append(dict(format=fmt,policy=policy,edits=len(e),controls=len(c),iou=e.iou.mean(),dice=e.dice.mean(),
            recall=e.recall.mean(),region_recall=e.region_recall.mean(),mean_area=c.highlighted.mean(),
            median_area=c.highlighted.median(),p90=c.highlighted.quantile(.9),max_area=c.highlighted.max(),
            false_regions=c.false_regions.mean(),above_1=(c.highlighted>.01).mean(),above_2=(c.highlighted>.02).mean(),above_5=(c.highlighted>.05).mean()))
    pd.DataFrame(summary).to_csv(OUT/"spatial-operating-points.csv",index=False)


def temperatures():
    prior=ROOT/"research/phase5b2/v1"
    log=read(prior/"fused_sofake.json")
    rows=[]
    for c in read(prior/"gpu-manifest.json")["cases"]:
        rec=log[c["sha256"]]
        if rec["status"]=="completed":
            z0,z1=rec["logits"]
            rows.append(dict(key=c["sha256"],family=c["family"],condition=c["condition"],y=int(c["role"]=="edit"),logit=z1-z0,original=rec["score"]))
    df=pd.DataFrame(rows)
    out=[]
    for family in df.family.unique():
        train=df[df.family!=family]
        spec=fit(train.logit,train.y,"temperature","logit")
        for _,r in df[df.family==family].iterrows():
            out.append(dict(**r.to_dict(),T=1/spec["w"][0],raw_softmax=expit(r.logit),forecast=predict(spec,[r.logit])[0]))
    pd.DataFrame(out).to_csv(OUT/"temperature-shift.csv",index=False)


def other_tasks():
    data=pd.read_csv(ROOT/"results/combined_evaluation/predictions.csv")
    rows=[]
    fitted=[]
    for domain,prefix,methods in [("face_manipulation","GenD",["platt","beta","isotonic"]),("synthetic_probe","DDA",["platt"])]:
        d=data[data.domain==domain].copy()
        signals=[s for s in d if s.startswith(prefix)][:1]
        if domain=="face_manipulation":
            signals.append("combined")
        groups=sorted(d.group.unique())
        for i in range(4):
            test=d.group.isin(groups[i::4])
            # The combined stack itself was previously fit on the archived calibration rows.
            for signal in signals:
                if signal=="combined":
                    sub=d[test & d.split.eq("test")]
                    for _,r in sub.iterrows():
                        rows.append(dict(task=domain,signal=signal,method="frozen stack reference",family=r.group,key=r.sha256,y=r.label,forecast=r[signal]))
                    continue
                for method in methods:
                    train=d[~test].dropna(subset=[signal])
                    s=fit(train[signal],train.label,method,"bounded_score")
                    fitted.append(dict(task=domain,signal=signal,method=method,fold=i,fit=s,
                        train_keys=sorted(train.sha256),evaluation_keys=sorted(d.loc[test,"sha256"]),
                        status="consumed development diagnostic"))
                    sub=d[test].dropna(subset=[signal])
                    for (_,r),p in zip(sub.iterrows(),predict(s,sub[signal])):
                        rows.append(dict(task=domain,signal=signal,method=method,family=r.group,key=r.sha256,y=r.label,forecast=p))
    out=pd.DataFrame(rows)
    save(OUT/"origin-face-fits.json",fitted)
    out.to_csv(OUT/"origin-face-images.csv",index=False)
    scores=[]
    for keys,sub in out.groupby(["task","signal","method"]):
        m=metrics(sub)
        m.pop("bins");m.pop("adaptive_bins")
        scores.append(dict(task=keys[0],signal=keys[1],method=keys[2],**m))
    pd.DataFrame(scores).to_csv(OUT/"origin-face-metrics.csv",index=False)


def main():
    spatial();temperatures();other_tasks()


if __name__=="__main__":
    main()

