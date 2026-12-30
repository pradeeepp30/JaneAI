"""Run each adapter once on an archived development JPEG, then check cache parity."""
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

from research.phase5d5 import detectors as d


def main():
    rows = json.loads(Path("research/phase5b1/v1/controls.json").read_text())["rows"]
    row = next(r for r in rows if r["split"] == "development" and r["arm"] == "500_jpeg")
    raw = Path(row["path"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != row["sha256"]:
        raise ValueError("Development fixture mismatch")
    results = {"sha256": row["sha256"], "runs": {}}
    out = Path("results/phase61")
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        d.CACHE = Path(tmp)
        for name in [*d.NAMES, "catnet"]:
            try:
                result = d.detect(name, raw)
                cached = d.detect(name, raw)
                mask = result.pop("mask")
                if (not np.array_equal(mask, cached.pop("mask")) or result != cached
                        or result["status"] != "completed" or not mask.size
                        or not np.isfinite(mask).all() or result["runtime"] <= 0
                        or (name != "catnet" and not np.isfinite(result["score"]))):
                    raise ValueError("Invalid result or replay")
                results["runs"][name] = dict(result, shape=list(mask.shape), parity=True)
            except Exception as exc:
                results["runs"][name] = {"error": type(exc).__name__}
                import traceback
                traceback.print_exc()
            (out / "adapters.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    if any("error" in r for r in results["runs"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
