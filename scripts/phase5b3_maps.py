"""Acquire genuine Phase 5B.3 maps serially, retaining verified archive maps where available."""
from pathlib import Path
import csv
import gc
import io
import json
import time

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch

from scripts.phase5b_controls import ROOT, save, sha
from scripts.phase5b_factorial import load, NAMES
from scripts.phase5_run import record_digest
from src.models.catnet import run_catnet

OUT = ROOT / "research/phase5b3/v1"
CACHE = ROOT / "results/phase5b3"
BASE = ROOT / "results/phase3-probe"
MODELS = [*NAMES, "catnet"]


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def checked(path, digest):
    data = Path(path).read_bytes()
    if sha(data) != digest:
        raise ValueError(f"Digest mismatch for {path}")
    return data


def cases():
    report = read(BASE / "report.json")
    manifest = ROOT / "data/hybrid_probe/manifest.csv"
    checked(manifest, report["manifest_sha256"])
    refs = {r["sha256"]: r for r in report["rows"] if r["model"] == "trufor"}
    entries = list(csv.DictReader(manifest.read_text().splitlines()))
    originals = []
    for row in entries:
        key = row["sha256"]
        checked(row["path"], key)
        if row["mask"]:
            checked(row["mask"], refs[key]["mask_sha256"])
        originals.append(dict(row, family=row["source_group"] or key, condition="original",
                              group="probe", parent=key))
    rows = originals.copy()
    assets = read(ROOT / "research/phase5b2/v1/acquisition.json")["assets"]
    for name in ["coffee", "chelsea", "splice24", "splice96"]:
        a = assets[name]
        checked(a["path"], a["sha256"])
        mask = assets.get(name.replace("splice", "change")) if name.startswith("splice") else None
        if mask:
            checked(mask["path"], mask["sha256"])
        rows.append(dict(path=a["path"], sha256=a["sha256"], mask=mask["path"] if mask else "",
                         label=int(bool(mask)), family=a["family"], condition="original", group="fixture",
                         cohort=name, parent=a["parent"]))
    for cohort, label in [("AutoSplice", "1"), ("CASIA v2", "1"), ("CASIA v2", "0"), ("Benign JPEG + resize", "0")]:
        src = next(r for r in originals if r["cohort"] == cohort and r["label"] == label)
        rows.append(dict(src, group="compression"))
        for quality, sub in [(95,2),(85,0),(85,2),(75,2),(50,2)]:
            with Image.open(src["path"]) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
            rgb.info.clear()
            buf = io.BytesIO()
            rgb.save(buf, "JPEG", quality=quality, subsampling=sub)
            raw = buf.getvalue()
            key = sha(raw)
            path = CACHE / "inputs" / (key + ".jpg")
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                path.write_bytes(raw)
            checked(path, key)
            rows.append(dict(src, group="compression", condition=f"q{quality}_sub{sub}",
                             path=path.relative_to(ROOT).as_posix(), sha256=key))
    return rows


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    rows = cases()
    save(OUT/"cases.json", rows)
    unique = {r["sha256"]:r for r in rows}
    pins = {(r["sha256"],r["model"]):r["map_sha256"] for r in csv.DictReader(
        (ROOT/"results/phase5a/spatial.csv").read_text().splitlines()) if r["map_sha256"]}
    signature = sha(Path(__file__).read_bytes() + (OUT/"cases.json").read_bytes() + (OUT/"detector-inventory.json").read_bytes())
    for model in MODELS:
        net = None
        dest = OUT / (model + "-maps.json")
        logs = read(dest) if dest.exists() else {}
        for key, r in unique.items():
            if key in logs:
                old = logs[key]
                if old["spec"] != signature or old["digest"] != record_digest({k:v for k,v in old.items() if k!="digest"}):
                    raise ValueError("Unverified cached record")
                if old.get("path"):
                    checked(old["path"],old["sha256"])
                if old["status"] != "failed":
                    continue
            raw = checked(r["path"], key)
            with Image.open(io.BytesIO(raw)) as im:
                fmt, encoded = im.format, im.size
                orientation = im.getexif().get(274,1)
                rgb = ImageOps.exif_transpose(im).convert("RGB")
            rec = dict(input=key, spec=signature, encoded=encoded, size=rgb.size, orientation=orientation, format=fmt)
            try:
                archive = BASE / f"{model}-{key}.npz"
                if model == "catnet" and fmt != "JPEG":
                    rec.update(status="unsupported_format",reason="Native JPEG coefficients required")
                elif model == "catnet" and (key,model) in pins:
                    checked(archive,pins[key,model])
                    rec.update(status="completed",path=archive.relative_to(ROOT).as_posix(),sha256=pins[key,model],origin="archive")
                else:
                    if model != "catnet" and net is None:
                        net = load(model)
                    torch.cuda.reset_peak_memory_stats()
                    start = time.perf_counter()
                    result = run_catnet(raw,"cuda",lambda:None)[0] if model=="catnet" else net.predict(rgb)
                    torch.cuda.synchronize()
                    fields = {k:result[k] for k in ["anomaly","reliability"] if k in result}
                    rec.update(seconds=time.perf_counter()-start,peak_gpu_bytes=torch.cuda.max_memory_allocated(),
                               native_input_size=result.get("analyzed_size"),origin="forward")
                    if model=="trufor" and (key,model) in pins:
                        checked(archive,pins[key,model])
                        with np.load(archive,allow_pickle=False) as z:
                            delta=float(np.abs(z["anomaly"]-fields["anomaly"]).max())
                            rec["replay_max_delta"]=delta
                            if delta<=0.001:
                                fields["anomaly"]=z["anomaly"]
                                rec["origin"]="archive_with_verified_replay_reliability"
                    path=CACHE / "maps" / f"{model}-{key}.npz"
                    path.parent.mkdir(parents=True,exist_ok=True)
                    temp=path.with_suffix(".tmp")
                    with temp.open("wb") as f:
                        np.savez_compressed(f,**fields)
                    temp.replace(path)
                    rec.update(status="completed",path=path.relative_to(ROOT).as_posix(),sha256=sha(path.read_bytes()))
            except (OSError, RuntimeError, ValueError) as exc:
                rec.update(status="failed",reason=str(exc))
            rec["digest"]=record_digest(rec)
            logs[key]=rec
            save(dest,logs)
        if net is not None:
            net.offload()
        del net
        gc.collect()
        torch.cuda.empty_cache()
        print(model,len(logs),flush=True)


if __name__=="__main__":
    main()
