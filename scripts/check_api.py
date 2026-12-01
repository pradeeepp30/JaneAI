"""Exercise the live HTTP API with real models and a caller-provided face image.

Usage: python scripts/check_api.py --image path/to/portrait.jpg
The video fixture repeats that image; this checks plumbing, not detector accuracy.
"""
from __future__ import annotations

import argparse
import importlib.util
import io
import json
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import requests
from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    endpoint = args.url.rstrip("/")
    response = requests.get(endpoint + "/models", timeout=30)
    response.raise_for_status()
    registry = response.json()
    settings = {**registry.get("defaults", {}), "models": [m["name"] for m in registry["models"] if m["enabled"] and m["available"]],
                "full_image": True, "frames": 4}
    assert settings["models"], "No default model available"
    with Image.open(args.image) as source:
        image = source.convert("RGB")
        image.thumbnail((512, 512))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG")
    job_ids = []

    def run(name: str, content: bytes) -> dict:
        response = requests.post(endpoint + "/jobs", files={"file": (name, content)},
                                 data={"options": json.dumps(settings)}, timeout=30)
        response.raise_for_status()
        job_id = response.json()["id"]
        job_ids.append(job_id)
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline:
            response = requests.get(endpoint + f"/jobs/{job_id}", timeout=30)
            response.raise_for_status()
            job = response.json()
            if job["status"] == "completed":
                result = job["result"]
                assert result["models"] and 0 <= result["p_fake"] <= 1
                assert len(result["labels"]) == len(result["models"])
                assert any(": analyzed " in event["message"] for event in job["events"]), "Live inference must report completed batches"
                if settings.get("fusion") == "calibrated_vote":
                    details = result["calibration"]
                    reconstructed = sum(details["weights"][name] * score for name, score in details["calibrated_probabilities"].items())
                    assert abs(reconstructed - result["p_fake"]) < 1e-7
                if settings.get("fusion") == "combined_vote":
                    from scipy.special import expit
                    details = result["calibration"]
                    frame_scores = [float(expit(frame["intercept"]+frame["has_face_contribution"]+sum(frame["logit_contributions"].values()))) for frame in details["frame_details"]]
                    if name.endswith('.mp4') and settings.get('aggregation') == 'topk_mean':
                        import math
                        frame_scores = sorted(frame_scores,reverse=True)[:max(1,math.ceil(len(frame_scores)*.25))]
                    assert abs(float(np.mean(frame_scores))-result["p_fake"]) < 1e-7
                print(json.dumps({"fixture": name, "status": job["status"], "regions": len(result["faces"]),
                    "models": result["models"], "p_fake": result["p_fake"], "events": len(job["events"])}), flush=True)
                return job
            if job["status"] == "failed":
                raise AssertionError(job["error"])
            time.sleep(1)
        raise TimeoutError("Analysis exceeded ten minutes")

    try:
        job = run("portrait.jpg", buffer.getvalue())
        assessment = job["result"]["multistream_assessment"]
        assert assessment["streams"]["trufor"]["status"] == "available"
        if (Path("checkpoints/catnet/model.safetensors").is_file()
                and importlib.util.find_spec("jpeglib") is not None):
            assert assessment["streams"]["catnet"]["status"] == "available", assessment["streams"]["catnet"]
            assert assessment["streams"]["agreement"]["status"] == "available"
            assert assessment["localizations"]["catnet"]["overlay"].startswith("data:image/png;base64,")
            print("Native JPEG CAT-Net and spatial agreement response OK", flush=True)
        response = requests.post(endpoint + f"/jobs/{job['id']}/explain", json={
            "model": next(name for name in job["result"]["faces"][0]["models"] if job["result"]["model_metadata"][name]["architecture"] != "bfree"), "face": 0, "method": "gradcam"}, timeout=600)
        response.raise_for_status()
        assert response.json()["overlay"].startswith("data:image/jpeg;base64,")
        print("Real model Grad-CAM response OK", flush=True)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "portrait.mp4"
            image = image.resize((256, 256))
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 6, (256, 256))
            assert writer.isOpened()
            try:
                for _ in range(12):
                    writer.write(cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR))
            finally:
                writer.release()
            settings["aggregation"] = "topk_mean"
            video = run("portrait.mp4", path.read_bytes())
            assert len(video["result"]["timeline"]) == 4
            assert "multistream_assessment" not in video["result"]
            assert video["result"]["duration"] > 0
            if settings.get("fusion") == "calibrated_vote":
                assert video["result"]["verdict"] == "Uncertain"
                assert any("labeled videos" in reason for reason in video["result"]["review_reasons"])
            if settings.get("fusion") == "combined_vote":
                assert video["result"]["verdict"] == "Uncertain"
                assert any("video-level validation" in reason for reason in video["result"]["review_reasons"])
        invalid = requests.post(endpoint + "/jobs", files={"file": ("test.exe", b"x")},
                                data={"options": json.dumps(settings)}, timeout=30)
        assert invalid.status_code == 415
        print("Video timeline and upload validation OK", flush=True)
    finally:
        for job_id in job_ids:
            requests.delete(endpoint + f"/jobs/{job_id}", timeout=30).raise_for_status()
        print("Verification jobs cleared", flush=True)


if __name__ == "__main__":
    main()
