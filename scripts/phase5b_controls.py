"""Reproducible paired controls and frozen sequential worker benchmark."""
import hashlib
import io
import json
import time
import subprocess
from pathlib import Path

from PIL import Image, JpegImagePlugin, features
import PIL
from scripts.phase5_data_intake import DEST, ROOT

OUT = ROOT / "research/phase5b1/v1"
MEDIA = ROOT / "data/phase5b-controls/v1"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8")
    temp.replace(path)


def encode(image, size, fmt):
    rgb = image.convert("RGB")
    rgb.info.clear()
    if rgb.size != (size, size):
        rgb = rgb.resize((size, size), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    params = {"quality":85,"subsampling":2,"optimize":False,"progressive":False} if fmt == "JPEG" else {"compress_level":6}
    rgb.save(buffer, fmt, **params)
    return buffer.getvalue()


def validate_partitions(rows):
    groups = {}
    for row in rows:
        for key in (row["family"], row["sha256"], row["parent"]):
            if groups.setdefault(key, row["split"]) != row["split"]:
                raise ValueError("Cross-partition family or digest")


def controls():
    intake = json.loads((DEST/"manifest.json").read_text())
    rows = []
    for family in intake["families"]:
        for role, item in family["assets"].items():
            original = (ROOT/item["path"]).read_bytes()
            if sha(original) != item["sha256"]:
                raise ValueError("Intake digest mismatch")
            if role not in ("source","edit"):
                continue
            with Image.open(io.BytesIO(original)) as im:
                for arm in ("native","500_png","1024_png","500_jpeg","1024_jpeg"):
                    path = ROOT/item["path"]
                    data = original
                    if arm != "native":
                        size, fmt = arm.split("_")
                        data = encode(im,int(size),fmt.upper())
                        path = MEDIA / (sha(data) + "." + fmt)
                        path.parent.mkdir(parents=True,exist_ok=True)
                        if not path.exists():
                            tmp = path.with_suffix(".tmp")
                            tmp.write_bytes(data)
                            tmp.replace(path)
                        if sha(path.read_bytes()) != sha(data):
                            raise ValueError("Damaged derived control")
                    with Image.open(io.BytesIO(data)) as view:
                        row = dict(family=family["family"],split="development",role=role,arm=arm,
                                   parent=item["sha256"],sha256=sha(data),path=path.relative_to(ROOT).as_posix(),
                                   instruction=family["instruction"],size=view.size,format=view.format,
                                   bytes=len(data),mode=view.mode,metadata_keys=sorted(view.info),
                                   subsampling=JpegImagePlugin.get_sampling(view) if view.format=="JPEG" else None,
                                   quantization=getattr(view,"quantization",None))
                    rows.append(row)
    validate_partitions(rows)
    if sum(p.stat().st_size for p in MEDIA.iterdir()) > 512*1024**2:
        raise ValueError("Control budget exceeded")
    save(OUT/"controls.json",dict(pillow=PIL.__version__,jpeg=features.version("jpg"),rows=rows))
    return rows


def benchmark(rows):
    from scripts.phase5_run import options, run_analysis, record_digest
    import torch
    subprocess.run(["git","diff","--quiet","v0.4.0","--","config","src/models"],check=True)
    torch.set_num_threads(4)
    torch.manual_seed(2028)
    plan = options("B")
    spec = dict(options=plan.model_dump(), torch=torch.__version__, seed=2028,
                controls=sha((OUT/"controls.json").read_bytes()), files={
                    p.relative_to(ROOT).as_posix():sha(p.read_bytes()) for p in
                    [*sorted((ROOT/"src").rglob("*.py")), *sorted(p for p in (ROOT/"config").rglob("*") if p.is_file()),Path(__file__).resolve()]})
    experiment = sha(json.dumps(spec,sort_keys=True).encode())
    save(OUT/"worker-spec.json",spec)
    for row in rows:
        if row["arm"] not in ("native","500_jpeg","1024_png"):
            continue
        path = ROOT/row["path"]
        dest = OUT/"worker"/(row["family"].replace(":","-")+"-"+row["role"]+"-"+row["arm"]+".json")
        if dest.exists():
            old = json.loads(dest.read_text())
            if (old["experiment"] != experiment or old["sha256"] != row["sha256"]
                    or old["record_sha256"] != record_digest(old)):
                raise ValueError("Incompatible cache")
            continue
        data = path.read_bytes()
        if sha(data) != row["sha256"]:
            raise ValueError("Input changed")
        suffix = ".jpg" if row["format"]=="JPEG" else ".png"
        job = dict(filename="input"+suffix,progress=0,events=[],cancelled=False,status="queued")
        start = time.perf_counter()
        run_analysis(job,data,suffix,plan)
        result = job.get("result") or {}
        local = result.get("local_edits") or {}
        rec = dict(experiment=experiment,sha256=row["sha256"],family=row["family"],role=row["role"],
                   arm=row["arm"],status=job["status"],error=job.get("error"),seconds=time.perf_counter()-start,
                   assessment=result.get("assessment"),performance=result.get("performance"),
                   detectors=result.get("detector_results",list(job["detector_runs"].values())),
                   local={k:local.get(k) for k in ("status","score","review_required","review_threshold","profile_id")})
        rec["record_sha256"]=record_digest(rec)
        save(dest,rec)
        print(dest.name,rec["status"],flush=True)


if __name__ == "__main__":
    benchmark(controls())
