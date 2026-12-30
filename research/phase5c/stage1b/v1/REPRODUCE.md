# Public replay and prospective collection

From the repository root in PowerShell, use the existing environment with Pillow, NumPy and PyArrow. Stage 1 media and its five cached COCO training-metadata prefixes are prerequisites. The public package contains metadata and SHA-256 values. Local media live under the ignored data directory.

```powershell
.venv/Scripts/python -m research.phase5c.stage1.verify
.venv/Scripts/python -m research.phase5c.stage1b.verify --restore
.venv/Scripts/python -m research.phase5c.stage1b.acquire
.venv/Scripts/python -m research.phase5c.stage1b.study
.venv/Scripts/python -m research.phase5c.stage1b.verify
.venv/Scripts/python -m pytest -q
.venv/Scripts/python -m pip check
git diff --exit-code v0.4.0 -- config src/models
git diff --check
```

Restore checks the archived transfer manifest before fetching pinned bytes. Acquisition selects four distinct CC BY originals from the first 8 MiB of the corrected CMFD BY training tar and up to three turn-one MagicBrush sources with COCO BY or BY-SA rights from training shard zero, row group zero. The archive and training rows preserve their publisher-native encoding. An earlier bounded probe of MagicBrush's last row group yielded no eligible turn-one photos under this filter. Its cached ranges are included in the transfer log. Byte-range caching resumes at the individual range. HTTP validators are archived with the original observations. A changed upstream response can require a separately documented audit.

Stage 1B verification recomputes the governance outputs and native pair audits. Run credit.py as a module only to revisit live publisher credits, preserving the old snapshot before doing so. Source URLs and frozen license evidence are in terms.json and the two acquisition manifests. The package seal is local and unsigned.

## Nonfinal intake

```powershell
.venv/Scripts/python -m research.phase5c.stage1b.collect capture-form.json
.venv/Scripts/python -m research.phase5c.stage1b.prospective
```

The collector expects the completed form and evidence in the private nonfinal inbox described in HANDOFF.md. The screen writes prospective-review.json beside that inbox. This mutable private queue is separate from the frozen public dashboard. Independently signed admissions and custodial enrollment remain external to the research workstation.
