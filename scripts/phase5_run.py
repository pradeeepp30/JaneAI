"""Offline resumable development benchmark. Run as python -m scripts.phase5_run."""
import argparse
import hashlib
import io
import json
import os
import platform
import subprocess
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import torch
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from scripts.phase5_manifest import ROOT, asset, build, digest, validate
from src.api.server import Options, run_analysis
from src.models.registry import load_app_config

OUT = ROOT / "results/phase5a"
VARIANTS = ("original", "jpeg50", "half", "center80", "blur1", "brightness110", "contrast90", "color90", "rgb_png")


def transformed(content, variant, fmt):
    if variant == "original":
        return content, "." + fmt.lower().replace("jpeg","jpg")
    with Image.open(io.BytesIO(content)) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    w, h = image.size
    if variant == "half":
        image = image.resize((max(1,w//2), max(1,h//2)), Image.Resampling.LANCZOS)
    elif variant == "center80":
        image = image.crop((w//10,h//10,w-w//10,h-h//10))
    elif variant == "blur1":
        image = image.filter(ImageFilter.GaussianBlur(1))
    elif variant in ("brightness110","contrast90","color90"):
        enhancer, value = {"brightness110":(ImageEnhance.Brightness,1.1),"contrast90":(ImageEnhance.Contrast,.9),
                           "color90":(ImageEnhance.Color,.9)}[variant]
        image = enhancer(image).enhance(value)
    elif variant not in ("jpeg50","rgb_png"):
        raise ValueError("Unknown transform")
    image.info.clear()
    buf = io.BytesIO()
    if variant == "jpeg50":
        image.save(buf, format="JPEG", quality=50, subsampling=2)
        return buf.getvalue(), ".jpg"
    image.save(buf,format="PNG")
    return buf.getvalue(), ".png"


def save(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False),encoding="utf8")
    temp.replace(path)


def record_digest(record):
    """Detect accidental changes to a saved research result between executions."""
    payload={k:v for k,v in record.items() if k!="record_sha256"}
    return hashlib.sha256(json.dumps(payload,sort_keys=True,allow_nan=False).encode()).hexdigest()


def verify_resume(saved, row, variant, key):
    expected={"experiment":key,"sample":row["id"],"variant":variant,"task":row["task"],
              "cohort":row["cohort"],"label":row["label"],"family":row["family"]}
    if (any(saved.get(k)!=v for k,v in expected.items()) or saved.get("record_sha256")!=record_digest(saved)
            or saved.get("status") not in {"completed","failed","cancelled"}
            or not isinstance(saved.get("detectors"),list)
            or (variant=="original" and saved.get("transformed_sha256")!=row["sha256"])):
        raise ValueError("Invalid cached result; preserve this experiment for review")


def options(task):
    models = load_app_config().models
    if task == "C":
        return Options(models=[m.name for m in models if not m.auto_enable_if_exists and m.architecture not in ("bfree","dda")],
                       fusion="soft_vote", full_image=False, localizers=[])
    arches = {"bfree","dda"} if task == "A" else {"bfree","dda","gend_pe","gend_clip"}
    return Options(models=[m.name for m in models if m.architecture in arches], fusion="combined_vote",
                   scan_mode="quick" if task == "A" else "deep")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-stratum",type=int,default=2)
    parser.add_argument("--tasks",choices=list("ABC"),nargs="+",default=list("ABC"))
    parser.add_argument("--models",nargs="+",help="Exact registry names for a single selected task. Default uses the protocol profile.")
    parser.add_argument("--variants",choices=VARIANTS,nargs="+",default=list(VARIANTS))
    parser.add_argument("--storage-mib",type=int,default=512,help="Maximum retained bytes for this experiment in MiB")
    args = parser.parse_args()
    plans={t:options(t) for t in args.tasks}
    if args.models:
        if len(plans)!=1:
            parser.error("--models requires a single task")
        plan=next(iter(plans.values()))
        if set(args.models)-set(plan.models) or len(set(args.models))!=len(args.models):
            parser.error("Choose distinct classifier names from the task profile")
        plan.models=args.models
    subprocess.run(["git","diff","--quiet","v0.4.0","--","config","src/models"],check=True)
    rows = [r for r in build(args.per_stratum) if r["task"] in args.tasks]
    audit = validate(rows)
    cfg = {p.relative_to(ROOT).as_posix():digest(p) for p in sorted((ROOT/"config").rglob("*")) if p.is_file()}
    tracked = [*sorted((ROOT/"src").rglob("*.py")), *sorted((ROOT/"scripts").glob("phase5*.py")), ROOT/"research/EXPERIMENT_PROTOCOL.md"]
    spec = dict(schema=2, config=cfg, manifest=rows, variants=args.variants,
                protocol_files={p.relative_to(ROOT).as_posix():digest(p) for p in tracked},
                options={t:p.model_dump() for t,p in plans.items()},
                revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                python=platform.python_version(), torch=torch.__version__, device=torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
                packages={name:version(name) for name in ("torchvision","transformers","timm","Pillow","numpy","scikit-learn","scipy")},
                requested_device=os.environ.get("JANE_DEVICE","auto"),cuda_runtime=torch.version.cuda,
                threads=4, seed=2028)
    key = hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
    folder = OUT / key
    folder.mkdir(parents=True,exist_ok=True)
    save(folder/"experiment.json",spec)
    save(folder/"leakage.json",audit)
    torch.set_num_threads(4)
    torch.manual_seed(2028)
    for row in rows:
        # Geometry transforms are restricted to origin evaluation. No derived masks are inferred.
        variants = args.variants if row["task"]=="A" else ["original"]
        for variant in variants:
            dest = folder / (row["id"]+"-"+variant+".json")
            if dest.exists():
                saved = json.loads(dest.read_text())
                verify_resume(saved,row,variant,key)
                continue
            if sum(p.stat().st_size for p in folder.iterdir() if p.is_file())+2*1024**2 > args.storage_mib*1024**2:
                raise RuntimeError("Experiment output budget reached. Completed records are resumable.")
            original=asset(row["path"]).read_bytes()
            if hashlib.sha256(original).hexdigest()!=row["sha256"]:
                raise ValueError("Input changed after manifest validation")
            content, suffix = transformed(original,variant,row["format"])
            del original
            job = dict(filename=row["id"]+suffix,progress=0,events=[],cancelled=False,status="queued")
            start = time.perf_counter()
            stamp = datetime.now(timezone.utc).isoformat()
            run_analysis(job,content,suffix,plans[row["task"]])
            r = job.get("result") or {}
            local = r.get("local_edits") or {}
            record=dict(experiment=key,sample=row["id"],variant=variant,transformed_sha256=hashlib.sha256(content).hexdigest(),
                timestamp=stamp,seconds=time.perf_counter()-start,status=job["status"],error=job.get("error"),
                assessment=r.get("assessment"),detectors=r.get("detector_results",list(job["detector_runs"].values())),
                performance=r.get("performance"),verdict=r.get("verdict"),score=r.get("p_fake"),
                local={k:local.get(k) for k in ("score","status","profile_id","review_threshold","review_required")},
                cohort=row["cohort"],task=row["task"],label=row["label"],family=row["family"])
            record["record_sha256"]=record_digest(record)
            save(dest,record)
            print(row["cohort"],variant,job["status"],flush=True)
    print(folder)


if __name__ == "__main__":
    main()
