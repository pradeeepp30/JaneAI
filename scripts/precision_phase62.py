"""Isolated numerical probes, no changes to API inference precision."""
import hashlib
import io
import json
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

from src.api.runtime import WorkerClassifier
from src.models.execution import execute
from src.models.registry import load_app_config


def main():
    folder = Path("performance/phase62")
    baseline = json.loads((folder/"before.json").read_text())
    rows = json.loads(Path("research/phase5b1/v1/controls.json").read_text())["rows"]
    raw = Path(next(r["path"] for r in rows if r["split"]=="development"
                    and r["sha256"] == baseline["input"])).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == baseline["input"]
    image = Image.open(io.BytesIO(raw)).convert("RGB")
    records = {}
    for spec in load_app_config().models:
        if spec.architecture not in {"bfree", "dda"}:
            continue
        wrapper = WorkerClassifier(spec)
        wrapper.cancel_check = lambda: None
        wrapper.fallback_cache = {spec.name: wrapper}
        args = (None, lambda job: None)
        scores = {}
        scores["baseline"] = baseline["records"][0]["runs"][0]["outputs"]["models"][spec.name]
        scores["fp32"] = execute(wrapper,[image],{},*args)[0]
        with torch.autocast("cuda", dtype=torch.float16):
            scores["amp"] = execute(wrapper,[image],{},*args)[0]
        # Controlled failure at first CUDA forward. The retry uses the real model.
        predict = wrapper.predict_proba

        def fail_cuda(*a, **kw):
            if wrapper.device.type == "cuda":
                raise torch.cuda.OutOfMemoryError("Injected for recovery check")
            return predict(*a, **kw)

        job = {}
        with patch.object(wrapper, "predict_proba", fail_cuda):
            scores["cpu_retry"] = execute(wrapper,[image],job,*args)[0]
        assert job["detector_runs"][spec.name]["fallback"] and wrapper.device.type=="cuda"
        scores["recovered"] = execute(wrapper,[image],{},*args)[0]
        records[spec.architecture] = scores
        print(spec.architecture, scores, flush=True)
        (folder/"precision.json").write_text(json.dumps(records, indent=2, allow_nan=False))
        assert scores["baseline"] == scores["fp32"] == scores["recovered"]
        wrapper.fallback_cache = None
        wrapper.evict()


if __name__ == "__main__":
    main()
