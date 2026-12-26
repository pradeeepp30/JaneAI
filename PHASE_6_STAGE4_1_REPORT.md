# Phase 6.4.1 — Container parity, offline readiness and performance

## Decision

Model provisioning repaired. Numerical release gate still **FAILED**. Retain native Windows as the reference. No detector, profile, precision, tolerance, authentication or UI change. No public deployment. Only the established Phase 5B development JPEG was used for comparisons. No private jobs, account files or blind collections were inspected.

## Availability

The existing port 3000 backend mounted eight empty directories from .jane-local/hub. The actual UID 10001 inventory returned B-Free available and DDA, GenD PE and GenD CLIP unavailable. The default bind directory existed but lacked the pinned snapshots. DDA is required for the whole-image stack. The GenD detectors are required for eligible faces and GenD CLIP also needs OpenAI CLIP processor/config files. Missing required scores trigger review in src/api/unified.py. This reproduces an availability defect consistent with the reported Inconclusive result. The particular private job and its face eligibility were not inspected. OpenFake runs after the primary assessment, so its observed missing-cache warning did not itself cause the verdict.

The original mounts omitted both OpenFake repositories. The offline importer now reads only allowlisted local folders, checks pinned byte lengths and SHA-256 or Git blob digests, resolves repository-local symlinks and materializes ordinary files into two Docker-managed volumes. Both are external to the Compose project and mounted read-only. There are 37 files totaling 11,544,381,526 bytes. No network download. The importer requires one extra on-disk model copy shared across profiles. Keep both volumes private. See [file and revision lock](deploy/models.lock.json) and [offline loader audit](performance/phase641/models.json). Hub revision IDs are in each snapshot path. The OpenFake pins are derived from this workstation's existing pinned snapshot links, not a new upstream attestation. Local releases are identified by digest and existing loader metadata.

Required checks cover B-Free, DDA, both GenD streams, CLIP dependencies, TruFor, both FUSED task checkpoints and shared ConvNeXt, DetectiveSAM and SAM2, and the CAT-Net JPEG specialist. Optional entries include disabled hub classifiers, MVSS-Net and OpenFake. Startup reports missing/invalid optional entries separately and refuses missing required pins even when the mount is nonempty. No optional assessment is substituted for a required one. The independent offline loader probe loaded both GenD networks and OpenFake base, processor and head on CPU. GenD was not applicable on the no-face control. No claim of face classification or generator attribution quality. MVSS-Net and disabled classifiers were file-checked only.

## Matched GPU results

See [default telemetry](performance/phase641/cuda.json), [prior run](performance/phase64/cuda-linux-default.json) and [native reference](performance/phase64/native-cuda.json). All used torch 2.2.2+cu121 and SHA-256 0242fc03863a2f21ff7d156ef1757951f71c03f94edb5aa043f92ff8281567b5. Same ordered Quick, Quick, two-item batch, Deep, Deep sequence. The batch repeats the image. Times include proxy and polling but exclude map retrieval. Each cell is one observation.

|Run, seconds|6.4 bind mounts|6.4.1 model volumes|Disable cuBLASLt|Also disable Flash SDP|
|---|---:|---:|---:|---:|
|Healthy|29.078|50.344|61.797|61.453|
|Quick first / repeat|92.218 / 2.047|11.297 / 6.093|17.781 / 8.969|17.328 / 8.765|
|Batch|3.313|19.297|16.109|18.547|
|Deep first / repeat|314.109 / 276.563|183.078 / 75.266|138.281 / 208.94|109.000 / 113.61|

The Linux volume removes repeated Windows bind traversal and preserves offline behavior. It trades cold checksum time and disk space for local reads. These are unmatched system-load conditions. Warm Quick and batch regressed. Do not extrapolate a speedup or P95. The original 276.563 s record lacks per-stage timings, so the storage contribution cannot be quantified independently.

Repeat Deep reported 23.10 s OpenSDID load and 17.75 s So-Fake load versus 2.50 and 1.75 s inference. Both reconstruct and verify the same frozen backbone. The existing memory policy drops large specialists and evicts Quick weights before local inspection. The first Deep had two classifier hits, repeat had zero. Retaining all models previously killed the worker. Kept bounded eviction. First Deep TruFor inference took 81.85 s versus 4.87 s repeat. In the isolated OpenSDID probe, Linux model transfer took 1.20 s versus 33.12 s construction and verification. Transfer timing is wall time through CUDA synchronization. The default run peaked at 2,048,836,096 allocated GPU bytes and 6,979,325,952 cgroup bytes including cache. 53,233 memory-limit events, zero recorded OOM kills. No reported CPU fallback. Running a second stack alongside the original exhausted most WSL swap and coincided with Docker HTTP 500. The [interrupted run](performance/phase641/interrupted.json) is excluded. One [alternative run](performance/phase641/no-lt/cuda.json) lost a poll to 503. The smoke test retries only bounded GET polls, never resubmits an analysis. Two retries in [LT disabled](performance/phase641/retry/cuda.json), one in [combined](performance/phase641/both/cuda.json). Avoid concurrent workers. Host pressure remains a limitation.

## Numerical investigation

Quick verdict Uncertain, Deep Likely Real, local review false, identical to native on the control. All applicable detectors completed. Default Quick maximum absolute drift 4.35e-8. Default Deep 0.000171390 exceeds 0.0001. The three retained TruFor/CAT-Net arrays were not collectively byte-identical under default dispatch. This does not measure localization quality.

[Native trace](performance/phase641/native-full.json) and [Linux trace](performance/phase641/linux-full.json) reproduce the actual OpenSDID scores. Decoded pixels, normalized input and first 368 captured tensor records match. Record 368 (zero-based) is the first observed difference at encoder.blocks3.0.mlp.fc1, a linear projection. Identical float32 input [1,1024,320], different float16 output [1,1024,1280]. This identifies a boundary, not a proven library defect or a claim about every kernel in the ensemble. Native cuDNN 8801, Linux 8902.

[One-stream replay](performance/phase641/drift.json) holds all other inputs fixed. OpenSDID changed from 0.9998490810 to 0.9998520613. Logit fusion near saturation amplifies that to +0.000289044. DetectiveSAM alone shifts -0.000150564, So-Fake +0.000032961, TruFor 0. Effects need not add exactly. Final 0.3500928794 native vs 0.3502642693 Linux.

[Disabling cuBLASLt](performance/phase641/linux-no-lt.json) recovered OpenSDID's final score but did not eliminate the first tensor difference. It matched the three retained map hashes and Quick scores. Deep fused score passed at 0.3501264250, yet So-Fake drifted 0.000153728. Also disabling Flash SDP produced 0.3501094844 with the same failing raw delta. Rejected both as defaults. Do not select different kernel policies per detector on one image. Next isolate the projection with matched PyTorch BLAS builds, compare activation error magnitudes and repeat across independent authorized development controls before considering promotion.

## Reproduction and verification

Use the existing venv, offline cached files and local engine. See [guide](deploy/README.md). Stop all competing workers. Keep real state out of the smoke runs. Use separate result directories. No regeneration of the archived references required.

- PASSED — python -m deploy.provision with both model origins already present. Run only with model volumes idle. Normal startup uses docker compose -f compose.yaml -f compose.gpu.yaml up -d --wait --no-build --pull never. API images received an offline COPY layer over the existing dependencies. Fresh base rebuild NOT RUN.
- PASSED — docker run --rm --network none --read-only --tmpfs /tmp --memory 4g -e OMP_NUM_THREADS=4 -v jane641_hub:/models/hub:ro -v jane641_checkpoints:/app/checkpoints:ro -v /absolute/checkout/scripts/check641.py:/app/check641.py:ro jane-api:cpu-local python check641.py
- PASSED — OMP_NUM_THREADS=4 python -m scripts.trace641, then python -m scripts.trace641 --no-lt and python -m scripts.drift641. Existing traces are reused. Shell assignments shown in Linux notation. On PowerShell use $env:NAME='value'.
- FAILED score gate, PASSED workflow checks — JANE_SMOKE_RESULTS=performance/phase641 python -m scripts.smoke_phase64 cuda. Includes authentication, other-tenant denial, persistence after restart, export verification, two completed batch items and all four scans. Repeat with JANE_DISABLE_LT=1 and optionally JANE_DISABLE_FLASH=1 using different output directories.
- PASSED — python -m pytest -q tests/test_phase641.py (3), python -m pip check, docker compose -f compose.yaml -f compose.gpu.yaml config -q, git diff --check and git diff --quiet v0.4.0 -- config src/models. No frontend changes in this pass. New browser tests NOT RUN.
- PASSED — python -m pytest -q with temporary JANE_CASE_DB and JANE_VAULT_DIR. 279 passed, 122 warnings in 156.54 seconds.
- PASSED — approved restart using the startup command above. docker inspect jane-backend-1 confirmed original jane_state attached and both model volumes read-only. docker exec jane-backend-1 python inventory via src.models.checkpoints.inventory returned available for B-Free, DDA and both GenD models. curl checks on 127.0.0.1:3000 returned HTTP 200 for /, ok for /api/health and HTTP 401 for unauthenticated /api/cases. All three services healthy.
