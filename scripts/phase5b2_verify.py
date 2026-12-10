"""Final integrity and provenance verification for Phase 5B.2 artifacts."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from scripts.phase5_run import record_digest
from scripts.phase5b2_policies import OUT, ROOT, save, sha

REQUIRED_ARTIFACTS = (
    "EXPERIMENT_PROTOCOL.md",
    "cv-predictions.json",
    "cv-metrics.json",
    "gpu-manifest.json",
    "trufor.json",
    "sota_top.json",
    "fused_opensdi.json",
    "fused_sofake.json",
    "catnet.json",
    "component-pixels.json",
    "acquisition.json",
    "gpu-summary.json",
    "routing-simulation.json",
    "stage2-results.png",
)


def verify_stage2() -> dict[str, Any]:
    for fname in REQUIRED_ARTIFACTS:
        if not (OUT / fname).is_file():
            raise FileNotFoundError(f"Missing Phase 5B.2 artifact: {OUT / fname}")

    gm = json.loads((OUT / "gpu-manifest.json").read_text(encoding="utf-8"))
    assert len(gm["cases"]) == 64, f"Expected 64 GPU cases, got {len(gm['cases'])}"

    # Verify protocol & stage1 verification digests recorded inside gpu-manifest
    assert gm["protocol"] == sha((OUT / "EXPERIMENT_PROTOCOL.md").read_bytes())
    assert gm["stage1"] == sha((ROOT / "research/phase5b1/v1/verification.json").read_bytes())

    exp_sig = record_digest(gm)
    gpu_counts: dict[str, int] = {}
    for m in ("trufor", "sota_top", "fused_opensdi", "fused_sofake", "catnet"):
        recs = json.loads((OUT / f"{m}.json").read_text(encoding="utf-8"))
        assert len(recs) == 64, f"Expected 64 records for {m}, got {len(recs)}"
        for key, rec in recs.items():
            assert rec["experiment"] == exp_sig, f"Experiment signature mismatch in {m}:{key}"
            body = {k: v for k, v in rec.items() if k != "digest"}
            assert rec["digest"] == record_digest(body), f"Record digest mismatch in {m}:{key}"
        gpu_counts[m] = len(recs)

    # Verify frozen production config and model code vs v0.4.0
    subprocess.run(
        ["git", "diff", "--quiet", "v0.4.0", "--", "config", "src/models"],
        cwd=str(ROOT),
        check=True,
    )

    # Record SHA-256 of all Stage 2 artifacts
    digests: dict[str, str] = {}
    for p in sorted(OUT.rglob("*")):
        if p.is_file() and p.name != "verification.json":
            digests[p.relative_to(OUT).as_posix()] = sha(p.read_bytes())

    summary = {
        "stage": "phase5b2",
        "gpu_cases": len(gm["cases"]),
        "gpu_experiment_signature": exp_sig,
        "gpu_records": gpu_counts,
        "frozen_git_comparison": "clean",
        "artifacts": digests,
    }
    save(OUT / "verification.json", summary)
    print(f"Verified Phase 5B.2: {len(digests)} artifacts, {len(gm['cases'])} GPU cases, frozen git clean.")
    return summary


if __name__ == "__main__":
    verify_stage2()
