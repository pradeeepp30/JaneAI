"""Enumerate existing candidates with source-specific decision and evidence contracts."""
from .evidence import ROOT,read,upstream,save

JPEG=("trufor","catnet","union","intersection","supported_components","cand_c_high_only","selective")
PNG={"trufor_full":("trufor","full"),"trufor_hann":("trufor","hann"),"trufor_max":("trufor","scale_max"),
     "fused_full":("fused_sofake","full"),"fused_intersection":("fused_sofake","scale_intersection"),
     "fused_support":("fused_sofake","scale_support"),"selective":("fused_sofake","selective"),
     "focus":("fused_sofake","focus_one")}
PAIR=["trufor","fused_sofake"]
FOUR=PAIR+["fused_opensdi","sota_top"]


def registry():
    actions={r["id"]:r for r in read(upstream(3,"detector-inventory.json"))["detectors"]}
    source=read(ROOT/"config/checkpoint_manifest.json")
    heads=read(upstream(6,"policies.json"))["simulated_forward_costs"]
    rows=[]
    def add(track,name,phase,models,formats,rule,features,scope,threshold,coverage,cost,protocol):
        pins={}
        for model in models:
            if model in actions:
                d=actions[model]
                pins[model]=dict(revision=d["model_revision"],checkpoint=d["checkpoint_digest"],preprocessing=d["preprocessing"])
            else:
                pins[model]=source[model]
        rows.append(dict(id=f"{track}/{name}",task=track,phase=phase,models=models,pins=pins,formats=formats,
                         eligibility=scope,features=features,fusion=rule,operating_rule=threshold,coverage=coverage,
                         cost=cost,cohort=protocol,independent_validation=False,
                         calibration="development only; independent fit/operating point pending" if track in {"integrity","uncertainty"} else "frozen policy under evaluation",
                         limitation="consumed cohort; see track-specific constraints and decisions.json",
                         reproduce="python -m research.phase5b7.compare"))
    fmt=["JPEG","PNG"]
    cohort="MagicBrush 17 families, 136 balanced observations; Stage 5 four disjoint roles"
    for name in read(upstream(6,"policies.json"))["policies"]:
        models={"single":["trufor"],"single_fused":["fused_sofake"],"four":FOUR,"production_local":FOUR,
                "disagreement":FOUR}.get(name,PAIR)
        add("integrity",name,"5A" if name=="production_local" else "5B.5–6",models,fmt,
            f"phase5b6/routing.py::{name}",["native "+h for h in models]+(["JPEG indicator and two score interactions"] if models==PAIR or name=="disagreement" else []),
            "registered held-family representation, maximum side 500 or 1024; every requested head available",
            "frozen advanced_edits.json" if name=="production_local" else "pinned Stage 5 fold profile cutoffs and Stage 6 route",
            "whole image",dict(per_head_cost_prior={m:heads[m] for m in models},direct="5B.6 cost-comparison.csv" if name in {"single","always_two","dual"} else None),cohort)
    for name in ("two","two_plus_jpeg"):
        add("integrity","stage2_"+name,"5B.2",PAIR,fmt,"standardized logistic regression",PAIR+([] if name=="two" else ["JPEG","JPEG*TruFor","JPEG*FUSED"]),
            "Stage 2 LOFO; 16 fit families", "higher 95th percentile of fit-family control maxima","whole image",None,"Stage 2 LOFO only")
    add("integrity","worker_reference","5A",FOUR+["Junwei-Xi/Dual-Data-Alignment","checkpoints/bfree/BFREE_dino2reg4","yermandy/GenD_PE_L","yermandy/GenD_CLIP_L_14"],
        fmt,"complete frozen investigation, retain integrity finding",["separate local, origin, face, metadata and localization evidence"],
        "exact matching archived worker input","frozen v0.4.0 task decisions","record actual stream availability",
        "68 measured worker records in phase5b6/v1/production-assessments.json","68 matched 500 JPEG and 1024 PNG observations only")
    for name in JPEG:
        models=[name] if name in PAIR+["catnet"] else ["trufor","catnet"]
        add("jpeg",name,"5B.6" if name=="selective" else "5B.3",models,["JPEG"],
            name+"; Stage 3 pair8, Stage 6 area gate for selective",["restored native response from "+m for m in models],
            "paired probe; original JPEG DCT required for CAT-Net", "native response 0.5; pinned Stage 3 component rules",
            "whole oriented raster","Stage 3 resources.json; no matched end-to-end route timing","30 JPEGs; family metadata incomplete")
    for name,(model,policy) in PNG.items():
        add("png",name,"5B.6" if name=="selective" else "5B.4",[model],["PNG"],
            policy,["full response"]+([] if policy=="full" else ["same-model crop response and aligned coverage"]),
            "registered complete CocoGlide geometry","0.5; Stage 4 registry and Stage 6 area gate for selective",
            "full coarse raster; fine coverage measured separately","Stage 4 direct-timing.json on one pair; tile timings separate","six source/edit pairs")
    for name,models,rule in [("identity",PAIR,"identity after five-feature stack"),("platt",PAIR,"additional nonnegative-slope Platt"),
                            ("temperature",["fused_sofake"],"positive temperature on actual logits"),("dual",PAIR,"low/high decisions"),
                            ("margin",PAIR,"twice distance from 0.5"),("disagreement",FOUR,"Stage 6 sequential route")]:
        add("uncertainty",name,"5B.5–6",models,fmt,rule,["verified upstream logits" if name=="temperature" else "compatible profile output"],
            "pinned task, scope, format and checkpoint","Stage 5 fit and selection procedures","task-specific",None,
            "four compression families" if name=="temperature" else cohort)
    for track,models,scope in [("origin",["Junwei-Xi/Dual-Data-Alignment","checkpoints/bfree/BFREE_dino2reg4"],"whole-image origin"),
                               ("face",["yermandy/GenD_PE_L","yermandy/GenD_CLIP_L_14"],"eligible face crop"),
                               ("provenance",[],"native file and accessible signed assertion")]:
        add(track,"frozen","5A",models,fmt,"frozen production task assessment",["label-mapped detector evidence"] if models else ["credential verification status","metadata"],
            scope,"existing production config; provenance has no numeric threshold",scope,None,"historical worker, separate task end points")
    for method in ("platt","beta","isotonic"):
        add("face",method,"5B.5",["yermandy/GenD_PE_L"],fmt,method,["GenD native face score"],"archived eligible faces only",
            "calibration diagnostic, no new threshold","face crop",None,"226 observations, 113 recorded groups")
    add("origin","platt","5B.5",["Junwei-Xi/Dual-Data-Alignment"],fmt,"Platt",["native origin score"],
        "archived synthetic probe", "calibration diagnostic, no new threshold","whole image",None,"grouped origin diagnostic; camera family independence uncertain")
    return rows


if __name__=="__main__":
    save("registry.json",registry())
