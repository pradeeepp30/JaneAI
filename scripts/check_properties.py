"""Verify real GPU predictions survive filename/metadata changes that preserve decoded pixels."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import time
from pathlib import Path

import requests
from PIL import Image, PngImagePlugin


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    args = parser.parse_args()
    with Image.open(args.image) as image:
        pixels = image.convert("RGB")
    plain = io.BytesIO()
    pixels.save(plain, format="PNG")
    info = PngImagePlugin.PngInfo()
    info.add_text("Software", "ComfyUI")
    info.add_text("parameters", "Stable Diffusion metadata used to test spoof resistance; pixels unchanged")
    info.add_text("XML:com.adobe.xmp", '<rdf digitalSourceType="trainedAlgorithmicMedia" c2pa="unverified"/>')
    altered = io.BytesIO()
    pixels.save(altered, format="PNG", pnginfo=info)
    fixtures = [("portrait.png", plain.getvalue()), ("ChatGPT_Image_renamed.png", plain.getvalue()),
        ("portrait.png", altered.getvalue())]
    base = "http://127.0.0.1:3000/api"
    registry = requests.get(base+"/models", timeout=30).json()
    options = {**registry["defaults"], "models": [m["name"] for m in registry["models"] if m["enabled"] and m["available"]]}
    results, ids = [], []
    try:
        for filename, content in fixtures:
            response = requests.post(base+"/jobs", files={"file": (filename,content)}, data={"options": json.dumps(options)}, timeout=30)
            response.raise_for_status()
            job_id = response.json()["id"]
            ids.append(job_id)
            deadline = time.monotonic()+180
            while time.monotonic()<deadline:
                job = requests.get(base+"/jobs/"+job_id,timeout=30).json()
                if job["status"] in {"completed","failed"}:break
                time.sleep(.5)
            assert job["status"] == "completed", job.get("error")
            result = job["result"]
            properties = result["file_properties"]
            assert properties["sha256"] == hashlib.sha256(content).hexdigest()
            assert (properties["width"],properties["height"]) == pixels.size
            assert properties["size_bytes"] == len(content)
            assert properties["used_in_model_score"] is False
            results.append(result)
        assert results[0]["file_properties"]["findings"] == []
        assert any(f["value"]=="ChatGPT" for f in results[1]["file_properties"]["findings"])
        assert any(f["value"]=="ComfyUI" for f in results[2]["file_properties"]["findings"])
        for result in results[1:]:
            assert abs(result["p_fake"]-results[0]["p_fake"]) < 1e-7
            assert result["verdict"] == results[0]["verdict"]
            assert result["models"] == results[0]["models"]
        print(json.dumps({"score":results[0]["p_fake"],"fixtures":len(fixtures),"unchanged_prediction":True,
            "renamed_file_clues":results[1]["file_properties"]["findings"],"metadata_clues":results[2]["file_properties"]["findings"]},indent=2),flush=True)
        print("PASS: original properties exposed; renaming and spoofed declarations cannot inflate GPU scores")
    finally:
        for job_id in ids:requests.delete(base+"/jobs/"+job_id,timeout=30).raise_for_status()


if __name__ == "__main__":main()
