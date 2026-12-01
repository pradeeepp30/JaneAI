
"""Exercise a running local JANE AI installation with real evidence."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import requests


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--base", default="http://127.0.0.1:3000/api")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    base = args.base.rstrip("/")
    data = args.image.read_bytes()
    upload = (args.image.name, data)
    client = requests.Session()

    def read(response):
        response.raise_for_status()
        return response.json()

    health = read(client.get(base+"/health", timeout=20))
    assert health["processing"] == "local"
    comparison = read(client.post(base+"/forensics/compare", files={"reference": upload, "candidate": upload}, timeout=30))
    assert comparison["ssim"] == 1 and comparison["exact_duplicate"] and comparison["phash_distance"] == 0
    lens = read(client.post(base+"/forensics/lens", files={"file": upload}, data={"x": 32, "y": 32}, timeout=30))
    assert len(lens["pixel"]) == 3 and "High-pass residual" in lens["maps"]
    benchmarks = read(client.get(base+"/benchmarks", timeout=20))
    assert isinstance(benchmarks["reports"], dict)
    registry = read(client.get(base+"/models", timeout=60))
    options = {**registry["defaults"], "models": [m["name"] for m in registry["models"] if m["enabled"] and m["available"]]}
    malformed = client.post(base+"/jobs", files={"file": ("invalid.jpg", b"not an image")},
                            data={"options": json.dumps(options)}, timeout=30)
    assert malformed.status_code == 422 and "Invalid image" in malformed.text
    job_ids = []

    def analyze(settings):
        job = read(client.post(base+"/jobs", files={"file": upload}, data={"options": json.dumps(settings)}, timeout=30))
        job_ids.append(job["id"])
        deadline = time.monotonic()+600
        while job["status"] in {"queued", "running"} and time.monotonic() < deadline:
            time.sleep(1)
            job = read(client.get(base+"/jobs/"+job["id"], timeout=60))
        assert job["status"] == "completed", job.get("error")
        return job

    try:
        job = analyze(options)
        result = job["result"]
        assert result["file_properties"]["phash"] == lens["fingerprints"]["phash"]
        assert result["models"] and result["detector_telemetry"]
        if args.baseline:
            baseline = json.loads(args.baseline.read_text(encoding="utf-8-sig"))["result"]
            assert baseline["file_properties"]["sha256"] == result["file_properties"]["sha256"]
            for field in ["p_fake", "models", "verdict", "disagreement", "calibration"]:
                assert baseline[field] == result[field], field
            print("Existing Deep Scan scores matched the recorded result.", flush=True)
        pdf = client.get(base+"/jobs/"+job["id"]+"/pdf", timeout=30)
        pdf.raise_for_status()
        assert pdf.content.startswith(b"%PDF-")
        (args.output/"JANE-AI-sample-report.pdf").write_bytes(pdf.content)
        quick_names = [m["name"] for m in registry["models"] if m["architecture"] == "bfree" and m["available"]]
        if registry.get("combined") and quick_names:
            quick = analyze({**options, "fusion": "combined_vote", "scan_mode": "quick", "models": quick_names})
            assert quick["result"]["local_edits"]["status"] == "not_run"
            assert list(quick["result"]["models"]) == quick_names
            stress = read(client.post(base+"/forensics/stress", files={"file": upload},
                          data={"model": quick_names[0]}, timeout=180))
            assert len(stress["rows"]) == 10 and stress["rows"][0]["delta"] == 0
            (args.output/"robustness-smoke.json").write_text(json.dumps(stress, indent=2), encoding="utf-8")
        print("Local comparison, pixel lens, benchmark access, scan presets, robustness and PDF verified.", flush=True)
    finally:
        for job_id in job_ids:
            client.delete(base+"/jobs/"+job_id, timeout=30)


if __name__ == "__main__":
    main()

