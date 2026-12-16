"""Freeze research architecture and procedures separately from future numerical fits."""
import platform
from importlib.metadata import version
from .evidence import ROOT,OUT,LIMITS,read,save,sha,eligible,upstream
import pandas as pd

REV="37acc9f05b1678f7632791d42882571b5949f987"
IMAGE={
 "always_two":("reference","lowest issued risk among the matched low-FPR contenders"),
 "single_fused":("comparator","one specialist, same two false positives, higher selective risk"),
 "dual":("challenger","greater coverage, exceeds the 5% image FPR screen"),
 "production_local":("comparator","frozen local branch"),"worker_reference":("comparator","complete production worker on 68 matched inputs"),
 "stage2_two":("historical","separate LOFO feature ablation"),"stage2_two_plus_jpeg":("historical","separate LOFO fit, no common independent threshold"),
 "four":("reject","dominated on the Stage 6 matched objectives"),"single":("comparator","individual TruFor stream"),
 "budget":("reject","reproduces single-head decisions, cost prior overestimates measured warm pair cost"),
 "disagreement":("reject","10 false positives out of 68 controls"),"margin":("reject","six false positives exceed 5%"),
 "format":("reject","ten false positives exceed 5%")}
JPEG={"trufor":("reference","standalone comparator under 2% mean budget"),"catnet":("comparator","individual JPEG stream; 8.80% benign area"),
 "cand_c_high_only":("challenger","higher IoU under 5% mean ceiling; exceeds 2% and individual ceilings"),
 "intersection":("comparator","conservative 1% mean alternative; low edit recall"),
 "union":("reject","10.13% mean area"),"supported_components":("ablation","isolates component support; exceeds 2% mean ceiling"),
 "selective":("reject","lower IoU and higher benign area than fixed strict")}
PNG={"fused_full":("reference","ordinary FUSED comparator"),"fused_intersection":("challenger","replicate under mean 5%; per-image failures"),
 "trufor_hann":("comparator","conservative 1% mean alternative with weak IoU"),"trufor_full":("comparator","individual full-frame stream"),
 "trufor_max":("ablation","within 2% mean budget; weak IoU"),"focus":("reject","8.75% mean highlighted area"),
 "fused_support":("reject","higher observed IoU but 5.62% mean area exceeds 5%"),"selective":("reject","6.41% mean area exceeds 5%")}
UNC={"identity":("reference","simpler stack link"),"platt":("reject","higher matched Brier and log loss"),
 "temperature":("challenger","raw-logit signal on four compression families only"),"dual":("reference","retain uncertainty band"),
 "margin":("ablation","risk/coverage points on repeatedly used observations"),"disagreement":("reject","false-positive burden after extension")}


def guard(candidate,task,fmt,complete,valid_face=False,original_dct=False):
    if candidate["task"]!=task or fmt not in candidate["formats"]:
        return "unsupported"
    if task=="face" and not valid_face or "catnet" in candidate["models"] and not original_dct:
        return "unsupported"
    if not complete:
        return "inconclusive"
    return "eligible for research comparison"


def decisions():
    rows=read(OUT/"registry.json")
    by_track={"integrity":IMAGE,"jpeg":JPEG,"png":PNG,"uncertainty":UNC}
    result={}
    for r in rows:
        track,name=r["id"].split("/")
        if track in by_track:
            state,why=by_track[track][name]
        elif name=="frozen":
            state,why="reference","existing independent task policy; no matched replacement evidence"
        else:
            state,why="diagnostic","task-specific calibration only, independent replacement evidence absent"
        result[r["id"]]=dict(status=state,reason=why)
    return result


def screens():
    results=[]
    for task,file in [("integrity","integrity.csv"),("spatial","spatial.csv")]:
        data=pd.read_csv(OUT/file)
        parts=[("integrity",data[data.arm=="all"])] if task=="integrity" else data[data.dataset=="all"].groupby("format")
        for track,g in parts:
            metric="fpr" if task=="integrity" else "benign_mean"
            for limit in LIMITS:
                passing=[r.policy for r in g.itertuples() if eligible(getattr(r,metric),limit,True)]
                results.append(dict(track=track,ceiling=limit,criterion=metric,eligible=sorted(passing),
                                    per_image_eligible=None if task=="integrity" else sorted(g.loc[g.benign_max<=limit,"policy"])))
    return results


def freeze():
    config_files=sorted(p for p in (ROOT/"config").rglob("*") if p.is_file() and "archive" not in p.parts)
    sources=[ROOT/"scripts"/s for s in ("phase5b2_policies.py","phase5b3_evaluate.py","phase5b4_score.py","phase5b5_study.py")]
    sources.extend([ROOT/p for p in ("research/phase5b3/spatial_fusion.py","research/phase5b4/geometry.py",
                                     "research/phase5b5/calibration.py","research/phase5b6/routing.py","research/phase5b6/study.py","research/phase5b6/spatial.py")])
    refs=[upstream(stage,file) for stage,file in [(3,"candidate-registry.json"),(4,"registry.json"),(5,"profiles.json"),(6,"policies.json"),(6,"action-registry.json")]]
    docs=[OUT/p for p in ("SELECTION_PROTOCOL.md","registry.json","decisions.json","budget-screens.json","precision.json")]
    docs+=[ROOT/"PHASE_5C_EVALUATION_PROTOCOL.md"]
    return dict(schema=1,status="architecture and procedures frozen for independent evaluation",source_base_commit=REV,
                independent_fit=None,numerical_thresholds=None,final_access=False,
                development_coefficients="upstream profiles pinned solely for development replay",
                tracks={"origin":"origin/frozen","face":"face/frozen","provenance":"provenance/frozen",
                        "integrity":"integrity/always_two","uncertainty":"uncertainty/dual",
                        "jpeg":["jpeg/trufor","jpeg/cand_c_high_only","jpeg/intersection"],
                        "png":["png/fused_full","png/fused_intersection","png/trufor_hann"]},
                challengers=["integrity/single_fused","integrity/dual"],fusion_features=["trufor","fused_sofake","jpeg","jpeg*trufor","jpeg*fused_sofake"],
                eligibility="separate native task, format, geometry, model availability and provenance status; fail closed on missing evidence",
                fitting="see pinned Phase 5C protocol; new fit, threshold, validation and final roles",
                pins={p.relative_to(ROOT).as_posix():sha(p) for p in config_files+sources+refs+docs},
                software=dict(python=platform.python_version(),**{p:version(p) for p in ["torch","numpy","pandas","scikit-learn","scipy","pillow","transformers"]}))


def main():
    save("decisions.json",decisions())
    save("budget-screens.json",screens())
    save("architecture.json",freeze())


if __name__=="__main__":
    main()
