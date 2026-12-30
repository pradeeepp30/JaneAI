"""Reconstruct held-family contexts and replay the preregistered policies."""
import hashlib
import json
from pathlib import Path
from functools import partial
import numpy as np
import pandas as pd
from scripts.phase5b2_policies import read5b1
from src.models.edit_ensemble import apply_edit_review, read_edit_ensemble
from research.phase5b5.calibration import digest, disjoint
from .routing import HEADS, POLICIES, Input, forecast, route

BASE = Path(__file__).resolve().parents[2]
OUT = Path(__file__).parent / "v1"


def read(path):
    return json.loads(path.read_bytes())


def save(name, value):
    path = OUT / name
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf8")
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pinned(stage, name):
    root = BASE / "research" / stage / "v1"
    manifest = read(root / "verification.json")
    expected = manifest.get("artifacts", manifest.get("files"))[name]
    path = root / name
    if sha(path) != expected:
        raise ValueError("corrupt upstream evidence: " + name)
    return path


class Study:
    def __init__(self):
        self.folds = read(pinned("phase5b5", "folds.json"))
        for f in self.folds:
            disjoint(f.values())
        self.profiles = {}
        for p in read(pinned("phase5b5","profiles.json")):
            if p["context"]["signal"]=="two_plus_jpeg" and p["method"]!="identity":
                continue
            self.profiles[p["fold"],p["context"]["signal"],p["context"]["domain"]] = p
        self.prod = read_edit_ensemble()
        self.engine = digest(self.prod)
        inventory = read(pinned("phase5b3","detector-inventory.json"))["detectors"]
        self.pins = {r["id"]:[r["model_revision"],r["checkpoint_digest"]] for r in inventory}
        controls = read5b1("controls.json")["rows"]
        self.controls = {(r["family"],r["arm"],r["role"]):r for r in controls}
        self.eligible_inputs = {(r["sha256"],r["arm"],tuple(r["size"]),r["format"],fold)
                                for fold,split in enumerate(self.folds) for r in controls
                                if r["family"] in split["evaluation"] and r["arm"]!="native"}
        self.records = read5b1("factorial.json")
        gm = read(pinned("phase5b2","gpu-manifest.json"))
        keys = [c["sha256"] for c in gm["cases"] if c["side"]==500]
        self.resources = {}
        for h in HEADS:
            records = read(pinned("phase5b2",h+".json"))
            data = [records[k] for k in keys if records[k]["status"]=="completed"]
            self.resources[h] = dict(median_s=float(np.median([r["seconds"] for r in data])),
                                     n=len(data),peak_allocated=max(r["peak_allocated"] for r in data),
                                     peak_reserved=max(r["peak_reserved"] for r in data))
        self.costs = {h:r["median_s"] for h,r in self.resources.items()}

    def case(self, row):
        family,arm,role = (row[k] for k in ("family","arm","role"))
        c = self.controls[family,arm,role]
        case = Input(c["sha256"],"image_integrity",c["format"],tuple(c["size"]),arm,frozenset(HEADS))
        fold, = [k for k,f in enumerate(self.folds) if family in f["evaluation"]]
        return case, fold, c

    def assess(self, case, fold, signal, domain, evidence):
        if (case.key,case.arm,case.size,case.fmt,fold) not in self.eligible_inputs:
            raise ValueError("input outside registered held-family profile domain")
        if signal in {"production","margin"}:
            score = apply_edit_review(evidence,self.prod)[0]
            if signal == "production":
                threshold = self.prod["review_threshold"]
                return dict(signal=signal,profile=self.prod["profile_id"],cutoffs=[threshold],
                            forecast=score,semantics="normalized review margin",status="exploratory",
                            decision="positive" if score>threshold else "negative")
            evidence = {"margin":score}
        p = self.profiles[fold,signal,domain]
        heads = HEADS if signal=="margin" else HEADS[:2] if signal=="two_plus_jpeg" else [signal]
        expected = dict(schema=1,task=case.task,signal=signal,domain=domain,
                        formats=["JPEG","PNG"] if domain=="pooled" else [domain],
                        scope="MagicBrush matched 500/1024 development arms",engine=self.engine,
                        checkpoints={h:self.pins[h] for h in heads},positive="local edit",
                        semantics="forecast" if signal=="two_plus_jpeg" else "bounded_score")
        return forecast(p,expected,case,evidence,p["id"])

    def replay(self,row,policy,reveal=None,available=None):
        from dataclasses import replace
        case,fold,_ = self.case(row)
        if available is not None:
            case = replace(case,available=frozenset(available))
        trace = route(case,policy,reveal or row["scores"].get,partial(self.assess,case,fold),self.costs)
        trace.update(fold=fold, mode="cached replay" if reveal is None else "genuine sequential",
                     evidence_archive="phase5b1/v1/factorial.json",profile_archive="phase5b5/v1/profiles.json")
        return trace


def main():
    study = Study()
    save("policies.json",dict(version=1,policies=POLICIES,protocol=sha(OUT/"PROTOCOL.md"),
                              simulated_forward_costs=study.resources))
    release=read(pinned("phase5b3","detector-inventory.json"))["detectors"]
    actions=[]
    for item in release:
        head=item["id"]
        if head not in (*HEADS,"catnet"):
            continue
        actions.append(dict(detector=head,geometry=item["native_input_geometry"],
                            release=item["model_revision"],checkpoint=item["checkpoint_digest"],
                            task=item["task"],native_score=item["image_score_semantics"],
                            prior=study.resources.get(head),requires_original_coefficients=head=="catnet",
                            load="first use of checkpoint in each policy pool"))
    save("action-registry.json",dict(detectors=actions,profile_archive_sha256=sha(pinned("phase5b5","profiles.json")),
                                    evidence_archive_sha256=sha(pinned("phase5b1","factorial.json")),
                                    spatial_cost_records="research/phase5b4/v1/scale-resources.csv",
                                    serialized_measurements="genuine.json"))
    save("partition-audit.json",dict(folds=study.folds,independent_families=0,final_access=False))
    traces, rows = [], []
    for r in study.records:
        for policy in POLICIES:
            t = study.replay(r,policy)
            traces.append(t)
            rows.append(dict(key=t["key"],family=r["family"],arm=r["arm"],y=int(r["role"]=="edit"),
                             policy=policy,decision=t["final"],score=t["score"],estimated_s=t["estimated_s"],
                             heads=len(t["actions"]),reason=t["reason"]))
    save("traces.json",traces)
    pd.DataFrame(rows).to_csv(OUT/"per-image.csv",index=False)
    print(len(rows),"replays",pd.DataFrame(rows).decision.value_counts().to_dict())


if __name__=="__main__":
    main()
