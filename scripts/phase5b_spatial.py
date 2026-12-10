"""Exploratory CPU policies on digest-verified, consumed spatial evidence."""
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from scipy.stats import rankdata
from scripts.phase5b_controls import OUT, save, sha


def score(mask, truth):
    tp = np.count_nonzero(mask & truth)
    fp = np.count_nonzero(mask & ~truth)
    fn = np.count_nonzero(~mask & truth)
    n, components = cv2.connectedComponents(mask.astype("uint8"), connectivity=8)
    overlapping = np.unique(components[truth & mask]).size
    return dict(iou=tp/(tp+fp+fn) if truth.any() else None,
                dice=2*tp/(2*tp+fp+fn) if truth.any() else None,
                recall=tp/(tp+fn) if truth.any() else None,
                highlighted=float(mask.mean()), false_regions=int(n-1-overlapping))


def rank_map(field):
    return ((rankdata(field, method="average").reshape(field.shape)-0.5)/field.size).astype("float32")


def supported_components(mask, support):
    _, labels = cv2.connectedComponents(mask.astype("uint8"), connectivity=8)
    ids = np.unique(labels[mask & support])
    return np.isin(labels,ids)


def policies(t, c, reliability):
    a, b = t >= .5, c >= .5
    yield "trufor", a
    yield "catnet", b
    yield "intersection", a & b
    yield "union", a | b
    rt, rc = rank_map(t), rank_map(c)
    yield "mean_rank", (rt+rc)/2 >= .95
    yield "max_rank", np.maximum(rt,rc) >= .95
    if reliability is not None:
        yield "reliability_rank", (reliability*rt+rc)/(1+reliability) >= .95
    yield "supported_components", supported_components(a,b) | supported_components(b,a)


def main(replay=True):
    if replay:
        import torch
        from src.models.localization import load_trufor
        torch.set_num_threads(2)
    cv2.setNumThreads(1)
    source = Path("results/phase3-probe")
    report = json.loads((source/"report.json").read_text())
    manifest = Path("data/hybrid_probe/manifest.csv")
    assert sha(manifest.read_bytes()) == report["manifest_sha256"]
    original = {(r["sha256"],r["model"]):r for r in report["rows"]}
    with Path("results/phase5a/spatial.csv").open(newline="") as stream:
        digests = {(r["sha256"],r["model"]):r["map_sha256"] for r in csv.DictReader(stream)}
    dest = OUT/("spatial.json" if replay else "spatial-archived.json")
    rows = []
    network = None
    for s in csv.DictReader(manifest.read_text().splitlines()):
        key = s["sha256"]
        path = Path(s["path"])
        assert sha(path.read_bytes()) == key
        with Image.open(path) as im:
            image = ImageOps.exif_transpose(im).convert("RGB")
        data = {}
        for model in ["trufor","catnet"]:
            if original[key,model]["status"]=="completed":
                p = source/(model+"-"+key+".npz")
                assert sha(p.read_bytes()) == digests[key,model]
                with np.load(p,allow_pickle=False) as z:
                    data[model] = z["anomaly"]
        info = dict(sha256=key, cohort=s["cohort"], edited=bool(int(s["label"])),
                    catnet_status=original[key,"catnet"]["status"], policies={})
        rows.append(info)
        if s["mask"]:
            p = Path(s["mask"])
            assert sha(p.read_bytes())==original[key,"trufor"]["mask_sha256"]
            with Image.open(p) as im:
                assert im.size == image.size
                truth = np.asarray(im.convert("L"))>127
        elif info["edited"]:
            info["reference"]="unavailable"
            continue
        else:
            truth = np.zeros(image.size[::-1],bool)
        trufor = cv2.resize(data["trufor"],image.size)
        if "catnet" not in data:
            info["policies"]["trufor"]=score(trufor>=.5,truth)
            continue
        # The original archive omitted confidence. Replay on CPU and compare anomaly
        # before associating the companion reliability field with the archived map.
        reliability = None
        if replay:
            if network is None:
                network = load_trufor("cpu")
            measured = network.predict(image)
            delta = float(np.abs(data["trufor"]-measured["anomaly"]).max())
            info["cpu_anomaly_max_delta"] = delta
            reliability = cv2.resize(measured["reliability"],image.size) if delta <= .001 else None
        catnet = cv2.resize(data["catnet"],image.size)
        info["disagreement_fraction"]=float(np.mean((trufor>=.5)!=(catnet>=.5)))
        for name, pred in policies(trufor,catnet,reliability):
            info["policies"][name]=score(pred,truth)
        save(dest,rows)
    save(dest,rows)


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive-only',action='store_true')
    main(not parser.parse_args().archive_only)
