"""Run fixed spatial policies on the same source bytes and aligned reference per case."""
import json
import time
from pathlib import Path

import cv2
import numpy as np
import psutil
from PIL import Image

from scripts.phase5b3_maps import CACHE, MODELS, OUT, ROOT, checked, read, save, sha
from research.phase5b3.spatial_fusion import (SpatialEvidenceRecord, align_continuous_map,
    build_region_evidence_graph, compute_spatial_metrics, extract_region_components,
    run_spatial_policy, sha256_array)


def prepare(records, size, connectivity):
    t = time.perf_counter()
    maps, rel, masks, nodes, labels = {}, {}, {}, {}, {}
    for name, record in records.items():
        if record.status != "completed":
            continue
        maps[name] = align_continuous_map(record.raw_response, size)
        rel[name] = align_continuous_map(record.reliability, size) if record.reliability is not None else None
        masks[name] = maps[name] >= .5
    aligned = time.perf_counter()
    for name, field in maps.items():
        r = records[name]
        nodes[name], labels[name] = extract_region_components(masks[name], field, detector_id=name,
            source_digest=r.source_digest, native_output_size=r.native_output_size,
            reliability=rel[name], connectivity=connectivity)
    extracted = time.perf_counter()
    graph = build_region_evidence_graph(nodes, labels, size, reliability_by_detector=rel)
    return dict(aligned_maps=maps,aligned_rel=rel,masks=masks,comps_by_det=nodes,labels_by_det=labels,
                graph=graph), dict(alignment_s=aligned-t,components_s=extracted-aligned,
                graph_s=time.perf_counter()-extracted,component_count=sum(map(len,nodes.values())))


def main(recompute=False):
    cv2.setNumThreads(1)
    spec = read(OUT/"candidate-registry.json")
    names = spec["baselines"] + [c["id"] for c in spec["candidates"]]
    logs = {k:read(OUT/(k+"-maps.json")) for k in MODELS}
    inventory = {d["id"]:d for d in read(OUT/"detector-inventory.json")["detectors"]}
    old = {(r["sha256"],r["policy"]):r for r in read(ROOT/"research/phase5b2/v1/component-pixels.json")}
    rows = read(OUT/"cases.json")
    code_pin=sha(Path(__file__).read_bytes()+(ROOT/"research/phase5b3/spatial_fusion.py").read_bytes()
                 +(OUT/"candidate-registry.json").read_bytes()+(OUT/"EXPERIMENT_PROTOCOL.md").read_bytes())
    # The four compression originals reuse the same per-input records.
    for key, case in {r["sha256"]:r for r in rows}.items():
        start = time.perf_counter()
        target=OUT/"per-input"/(key+".json")
        ref_sha=sha(Path(case["mask"]).read_bytes()) if case["mask"] else None
        signature=sha(json.dumps([code_pin,ref_sha,case,[logs[m][key]["digest"] for m in MODELS]],sort_keys=True).encode())
        if target.exists():
            saved=read(target)
            digest=saved.pop("digest")
            if digest!=sha(json.dumps(saved,sort_keys=True).encode()):
                raise ValueError(f"Cached evaluation changed: {key}")
            if saved["spec"]==signature:
                continue
            if not recompute:
                raise ValueError("Evaluation settings changed. Use --recompute to regenerate derived metrics.")
        records = {}
        for name in MODELS:
            meta, det = logs[name][key], inventory[name]
            field = rel = None
            if meta["status"] == "completed":
                path = Path(meta["path"])
                checked(path,meta["sha256"])
                with np.load(path,allow_pickle=False) as z:
                    field = z["anomaly"]
                    rel = z.get("reliability")
            size = tuple(meta["size"])
            records[name] = SpatialEvidenceRecord(f"{name}:{key}",key,name,det["model_revision"],
                det["checkpoint_digest"],tuple(meta["encoded"]),size,meta.get("native_input_size"),
                field.shape[::-1] if field is not None else None,field,det["continuous_semantics"],
                reliability=rel,status=meta["status"],unsupported_reason=meta.get("reason"),artifact_digest=meta.get("sha256"))
        if case["mask"]:
            with Image.open(case["mask"]) as im:
                if im.size != size:
                    raise ValueError("Reference size mismatch")
                truth = np.asarray(im.convert("L"))>127
        elif int(case["label"]):
            truth = None
        else:
            truth = np.zeros(size[::-1],bool)
        base = ["trufor","catnet"]
        setups = [("pair8",base,8,names+["cand_a_proximity","cand_a_sym20_min16"]),("all8",MODELS,8,names),
                  ("pair4",base,4,["cand_a_sym20"]),
                  ("plus_sofake",base+["fused_sofake"],8,["cand_a_sym20"]),
                  ("plus_sam",base+["sota_top"],8,["cand_a_sym20"])]
        observations = []
        for arm, members, conn, policies in setups:
            subset={k:records[k] for k in members}
            pre, timing = prepare(subset,size,conn)
            if arm=="all8" and key==rows[0]["sha256"]:
                save(OUT/"example-graph.json",pre["graph"])
            for policy in policies:
                if policy in MODELS and policy not in members:
                    continue
                result=run_spatial_policy(policy,subset,size,source_digest=key,connectivity=conn,precomputed=pre)
                mask=result["mask"]
                metrics=compute_spatial_metrics(mask,truth,continuous_map=result["continuous"]) if mask is not None and truth is not None else {}
                previous=old.get((key,policy)) if arm=="pair8" else None
                replay=None
                if previous and metrics:
                    replay=all(metrics[k]==previous[k] for k in ["iou","dice","recall","highlighted","false_regions"])
                observations.append(dict(arm=arm,policy=policy,category=result["evidence_category"],
                    mask_sha256=sha256_array(mask) if mask is not None else None,metrics=metrics,
                    available=result["available_detectors"],historical_match=replay,
                    selected_multi=result.get("selected_multi"),selected_single=result.get("selected_single"),
                    timings={**timing,"fusion_s":result["timings"].get("fusion_s",0)},**result["graph_stats"]))
        payload=dict(spec=signature,reference_sha256=ref_sha,sha256=key,pixels=size[0]*size[1],
             truth_fraction=float(truth.mean()) if truth is not None else None, observations=observations,
             peak_rss_bytes=getattr(psutil.Process().memory_info(),"peak_wset",None),seconds=time.perf_counter()-start)
        payload["digest"]=sha(json.dumps(payload,sort_keys=True).encode())
        save(target,payload)
        print(key[:9],round(time.perf_counter()-start,2),flush=True)


if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--recompute",action="store_true")
    main(parser.parse_args().recompute)

