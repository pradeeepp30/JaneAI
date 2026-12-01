"""Check live mixed-task uploads against recorded CUDA predictions, including real/fake labels."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.special import expit


def main() -> None:
    base = "http://127.0.0.1:3000/api"
    registry = requests.get(base+"/models", timeout=30).json()
    assert registry["defaults"]["fusion"] == "combined_vote"
    settings = {**registry["defaults"], "models": [m["name"] for m in registry["models"] if m["enabled"] and m["available"]]}
    data = pd.read_csv("results/combined_evaluation/predictions.csv")
    samples = data[(data.domain == "viral_images") & (data.split == "test")].groupby("label", sort=True).head(1)
    outcomes = []
    for _, row in samples.iterrows():
        response = requests.post(base+"/jobs", files={"file": ("verified-public-image.jpg", Path(row.path).read_bytes())},
            data={"options": json.dumps(settings)}, timeout=30)
        response.raise_for_status()
        job_id = response.json()["id"]
        try:
            deadline = time.monotonic()+300
            while time.monotonic() < deadline:
                job = requests.get(base+"/jobs/"+job_id, timeout=30).json()
                if job["status"] in {"completed", "failed"}:break
                time.sleep(.5)
            assert job["status"] == "completed", job.get("error")
            result = job["result"]
            assert result["fusion_used"] == "combined_vote"
            assert abs(result["p_fake"]-row.combined) < 1e-4, (result["p_fake"],row.combined)
            calibration = result["calibration"]
            rebuilt = expit(calibration["intercept"]+calibration["has_face_contribution"]+sum(calibration["logit_contributions"].values()))
            assert abs(rebuilt-result["p_fake"]) < 1e-8
            assert any(": analyzed " in event["message"] for event in job["events"])
            assert any(info["scope"] == "image" for info in result["model_metadata"].values())
            checks = result["multistream_assessment"]
            whole = checks["streams"]["global"]
            assert whole["status"] == "available"
            for name, value in result["models"].items():
                assert np.isfinite(value) and 0 <= value <= 1
                architecture = result["model_metadata"][name]["architecture"]
                if architecture in {"bfree", "dda"}:
                    assert abs(value-float(row[name])) < 1e-4
                    assert whole["features"][architecture] == value
            outcomes.append({"label": int(row.label), "score": result["p_fake"], "verdict": result["verdict"],
                "regions": len(result["faces"]), "matches_recorded_cuda_prediction": True})
            print(json.dumps(outcomes[-1]), flush=True)
        finally:requests.delete(base+"/jobs/"+job_id, timeout=30).raise_for_status()
    Path("results/combined_evaluation/multistream_live_checks.json").write_text(json.dumps(outcomes, indent=2))
    print("PASS: real/fake live uploads match recorded GPU results and reconstruct the fitted stack; jobs cleared")


if __name__ == "__main__":main()
