"""Reproduce one user-authorized development portrait, through the local UI proxy."""
import argparse
import hashlib
import io
import json
import time
from pathlib import Path

import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "research/phase5d1/v1"
EXPECTED = 'b089f56460edf6d3e3a14f0717c104c350ad4561962143b00539186b01d71f64'
API = "http://127.0.0.1:3000/api"


def main(path, custom=False):
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != EXPECTED:
        raise ValueError("This case runner is limited to the authorized portrait")
    cache = ROOT / "results/phase5d1" / digest
    cache.mkdir(parents=True, exist_ok=True)
    jobfile = cache / ("job.json" if custom else "default-job.json")
    if jobfile.exists():
        job = json.loads(jobfile.read_text())
    else:
        models = requests.get(API + "/models", timeout=30).json()["models"]
        options = dict(models=[m["name"] for m in models if m["enabled"] and m["available"]],
                       fusion="combined_vote", scan_mode="deep", localizers=["trufor","catnet"] if custom else None)
        start = time.monotonic()
        response = requests.post(API + "/jobs", files={"file":("development.jpg",data,"image/jpeg")},
                                 data={"options":json.dumps(options)}, timeout=60)
        response.raise_for_status()
        job = response.json()
        while job["status"] not in ("completed","failed","cancelled","error"):
            if time.monotonic()-start > 600:
                raise TimeoutError(job["id"])
            time.sleep(1)
            response = requests.get(API + "/jobs/" + job["id"], timeout=30)
            response.raise_for_status()
            job = response.json()
        if not job.get("result"):
            raise RuntimeError((job["status"],job.get("error")))
        jobfile.write_text(json.dumps(job))
    result = job["result"]
    local = result["local_edits"]
    with Image.open(io.BytesIO(data)) as im:
        entry = dict(sha256=digest, format=im.format, size=im.size, orientation=im.getexif().get(274),
                     jpeg_quantization=bool(getattr(im,"quantization",None)))
    maps = result["multistream_assessment"]["localizations"]
    entry.update(performance=result.get("performance"),job=job["id"], options=job["options"], assessment=result["assessment"],
                 raw_maps={k:dict(present=bool(v.get("raw_map")),regions=len(v.get("raw_regions") or []),scale=v.get("scale"),image_score=v.get("image_score"),jpeg_coefficients=v.get("jpeg_coefficients")) for k,v in maps.items()},
                 local={k:local.get(k) for k in ("message","model","status","score","review_threshold","review_required","errors")},
                 detectors=[{k:d.get(k) for k in ("name","status","error","raw_score","inference_seconds","analyzed_size")} for d in result["detector_results"]],
                 local_inputs=[{k:d.get(k) for k in ("name","score","analyzed_size","coefficient")} for d in local.get("detectors",[])])
    (OUT/("portrait-custom.json" if custom else "portrait.json")).write_text(json.dumps(entry,indent=2))
    print(job["id"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("edited",type=Path)
    parser.add_argument("--custom",action="store_true")
    args=parser.parse_args()
    main(args.edited,args.custom)

