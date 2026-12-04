"""Repeat the same local Quick Scan for score parity and scoped cold/warm timing."""
from __future__ import annotations

import argparse
import platform
from importlib.metadata import version
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.api.server import Options, run_analysis
from src.models.registry import load_app_config


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("image", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--runs", type=int, default=21)
    args = cli.parse_args()
    content = args.image.read_bytes()
    opts = Options(models=[s.name for s in load_app_config().models if s.architecture in {"dda","bfree"}],
                   fusion="combined_vote", scan_mode="quick")
    rows = []
    for _ in range(args.runs):
        job = dict(filename=args.image.name, progress=0, events=[], cancelled=False)
        start = time.perf_counter()
        run_analysis(job, content, args.image.suffix.lower(), opts)
        if job["status"] != "completed":
            raise RuntimeError(job["error"])
        result = job["result"]
        rows.append(dict(seconds=time.perf_counter()-start, models=result["models"], score=result["p_fake"],
                         verdict=result["verdict"], telemetry=result["detector_telemetry"],
                         detectors=result["detector_results"], performance=result["performance"]))
    args.output.write_text(json.dumps(dict(sha256=hashlib.sha256(content).hexdigest(), options=opts.model_dump(),
        environment={'python':platform.python_version(), 'pillow':version('Pillow'), 'c2pa':version('c2pa-python'),
                     'torch':version('torch')}, rows=rows),indent=2))


if __name__ == "__main__":
    main()
