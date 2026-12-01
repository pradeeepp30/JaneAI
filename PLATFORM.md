# JANE AI platform architecture

Next.js owns the local workspace and the same-origin API proxy. FastAPI owns
upload validation, bounded analysis jobs, the serialized inference worker,
and evidence generation. The detector registry, checkpoint adapters, fitting
artifacts, and evaluation scripts remain independent of the interface.
Streamlit remains a secondary entry point.

The checked machine has an RTX 3050 Laptop GPU with 4 GiB VRAM and 16 GB RAM.
Keep the existing fitted precision and execution order. CUDA compatibility
depends on the installed PyTorch build. Retain runtime device detection and
run heavyweight research models sequentially. Keep SRM disabled until there
is a validated model and checkpoint.

## Delivery and verification

1. Introduce the Obsidian Teal design tokens and navigation. Check the build.
2. Improve the existing specimen and assessment views without changing the
   default detector scores. Check a recorded real and synthetic upload.
3. Add local image validation, metadata, fingerprints, comparison and lens
   endpoints. Test known image transformations and malformed uploads.
4. Save deliberately attached case evidence in a local database with a
   verifiable event sequence. Test persistence and import/export.
5. Connect model availability, scan modes, saved benchmark measurements and
   optional detector stress runs. Check that missing evidence is explicit.
6. Export evidence reports and run the API and UI regression suites.

## Running the local workstation

Install the Python API requirements and build the Next.js frontend as documented
in the README. On Windows, use the existing CUDA wheel set for the RTX 3050.

- Set `JANE_DEVICE=cpu` before starting the API to use CPU execution. Combined
  mode retries CUDA out-of-memory errors on CPU and marks the result for review.
  The default calibrated CUDA precision and detector order are unchanged.
- Set `HF_HUB_OFFLINE=1` before startup to prevent Hub access. Download known
  checkpoints and their dependencies in advance. The Model Manager caches only
  revision-pinned registry entries and accepts server-side Hub credentials.
- Set `JANE_RETENTION_SECONDS` to configure session expiration (60–86,400).
  Uploaded working files are temporary. Saved case reports and evidence previews
  persist in `data/jane-cases.sqlite3` unless `JANE_CASE_DB` points elsewhere.
  Case archives store the analysis snapshots and previews, so retain original
  files separately when their bytes are required.
- The runtime binds to loopback. A shared deployment needs authentication,
  authorization, tenant-isolated storage, and independently validated policies.

## Interpretation

Scan modes configure workload. Quick Scan is preliminary, Deep Scan runs the
existing detector set, and Forensic Investigation enables native TruFor tiles.
CAT-Net uses original native JPEG coefficients. Ground-truth segmentation is
not available from Grad-CAM. Comparison measurements apply only to supported
overlap, and changes in appearance do not establish the cause of an edit.
Unverified metadata remains separate from offline Content Credentials. There
is no validated standalone SRM model installed. The saved research benchmarks
and multi-stream development fits have limited class and domain coverage.
