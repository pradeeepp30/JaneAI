# Phase 6.4 — Local container portability

## Scope and release decision

**Release blocked by GPU Deep Scan parity.** CPU Quick and Deep and CUDA Quick passed the requested score and verdict gate on one development JPEG. Both GPU Deep repeats matched verdicts but exceeded 0.0001 on the fused local score. No public or cloud deployment. Keep the native runtime as the reference until complete same-device runs pass. See [operating instructions](deploy/README.md) for build, offline mounts, operator provisioning, backup, migration and rollback. No credentials, production state, weights or research datasets enter the image build context. All verification uses disposable projects and the existing authorized development control, never a Phase 5C collection.

FastAPI and Next share the internal network namespace. The API retains its peer/Host validation, with proxy headers disabled and one serialized worker. Docker Engine 28.5.2 returned an empty published-port list when the only network was internal. The separate fixed-destination TCP relay reuses the frontend image and publishes only 127.0.0.1. It has no model or state mount. The frontend and API have no default route. No app ingress, permissions, thresholds or precision policies changed. Model bind mounts are read-only, Hub access offline and the state volume is project-scoped. Only the API has state access. Runtime containers have read-only roots, dropped capabilities, no new privileges and explicit limits. The shared namespace and local host administrator remain trusted.

## Verification record

Run from the repo root with the existing Python 3.12 venv active. For host tests set JANE_CASE_DB and JANE_VAULT_DIR to new disposable temporary paths. For smoke set JANE_HUB to the prefilled Hub parent, JANE_CHECKPOINTS to the approved model tree and leave local port 3164 free. Use only a local engine. The smoke runner creates its own random project and removes only that project and its disposable state. The Windows reference uses OMP_NUM_THREADS=4, MKL_NUM_THREADS=4 and JANE_MODEL_CACHE_MIB=1536.

|Check|Command|Result|
|---|---|---|
|Engine and passthrough|docker info and docker run --rm --network none --gpus 1 ubuntu:latest nvidia-smi|PASSED — Docker 28.5.2, RTX 3050 Laptop, 4 GiB. Device visibility alone does not verify inference.|
|CPU configuration|docker compose --env-file .env.example config -q|PASSED|
|CUDA configuration|docker compose --env-file .env.example -f compose.yaml -f compose.gpu.yaml config -q|PASSED|
|Container frontend|docker compose build frontend backend (frontend target), docker tag jane-frontend:latest jane-web:local, docker image inspect jane-web:local|PASSED — standalone image, .Size 103747306 bytes on this engine.|
|Loopback frontend only|JANE_PORT=3164 docker compose -p TEMP_PROJECT up -d --no-build --pull never --no-deps frontend loopback, curl -f http://127.0.0.1:3164/, docker compose -p TEMP_PROJECT exec -T frontend cat /proc/net/route|PASSED — HTTP 200, no default route. Disposable frontend removed.|
|Python suite including synthetic recovery and Compose policy|python -m pytest -q|PASSED — 276 tests, 122 warnings, 193.75 s.|
|Host build and types|npm --prefix frontend run build and npm --prefix frontend run typecheck|PASSED|
|Dependency consistency|python -m pip check and npm --prefix frontend audit|PASSED — no broken requirements and zero npm audit findings.|
|UI integration invocation|npm --prefix frontend run test:upload|FAILED — requires a fixture argument and authenticated service. See the authenticated rerun below.|
|Source invariance|git diff --quiet v0.4.0 -- config src/models and git diff --check|PASSED|
|Native reference|python -m scripts.smoke_phase64 native|PASSED — see [native results](performance/phase64/native.json).|

## Interpretation

The Phase 6.2 development JPEG has SHA-256 0242fc03863a2f21ff7d156ef1757951f71c03f94edb5aa043f92ff8281567b5. CPU native PyTorch 2.2.2+cu121 with CUDA hidden took 12.765 s Quick and 131.609 s Deep in the worker. Peak process working set across both was 8383074304 bytes. GenD streams were not applicable. The Deep run retained three map digests. These are individual observations, not throughput or tail estimates.

Cross-device comparison to [Phase 6.2 CUDA](performance/phase62/before.json) shows maximum absolute numeric drift of 5.23e-8 Quick and 0.0165603 Deep. Quick verdict was Uncertain on both. Deep was Uncertain on CPU versus Likely Real on CUDA. CPU explicitly adds an out-of-protocol review reason. Deep map digests differed. These observations do not establish same-device container parity. No thresholds were adjusted.

## Handoff

The VM reported 7779 MiB RAM and 2048 MiB swap. Host working set does not predict Linux cgroup memory. The API cap is 6656 MiB and reusable weight cache 1536 MiB, both adjustable. Review OOM state and individual detector outcomes before accepting a run. Keep the pinned PyTorch, torchvision and Pillow combination until the Phase 6.1 compatibility migrations have independent loader and output checks. No clean vulnerability or internet deployment claim follows from pip check. Before Phase 6.5, require signed image provenance, full transitive locks, container vulnerability review, validated recovery drills, transport security and independent authorization review. Local Linux hardware and cloud portability remain unqualified.

## Actual container measurements

Docker Desktop Linux engine on Windows 11 / WSL2. PyTorch 2.2.2 CPU and 2.2.2+cu121 GPU. One development JPEG, two sequential Quick requests, two copies of that input in one batch, then two Deep requests. Timings include proxy upload and polling through completion but exclude later map downloads. The first Deep run reused the two classifiers. Repeat Deep reloads the specialists to stay within memory limits. No median, P95, accuracy or general speedup claim is justified.

|Measure|CPU|CUDA|
|---|---:|---:|
|Compose start to healthy, seconds|34.438|29.078|
|API image bytes, Docker inspect .Size at measurement|620155062|3098609962|
|Quick first / repeat, seconds|34.343 / 4.094|92.218 / 2.047|
|Batch of two, seconds|7.578|3.313|
|Deep first / repeat, seconds|215.562 / 238.000|314.109 / 276.563|
|API cgroup peak bytes, including file cache|6566342656|6979321856|
|Peak allocated / reserved GPU bytes|N/A|2048836096 / 2294284288|
|Maximum Quick delta|3.50e-8|4.35e-8|
|Maximum Deep delta|0.000028968|0.000171390|

Size is engine-reported image size, not extracted disk consumption. Ready times include health-check intervals. The 4 GiB GPU did not prevent host RAM pressure. Docker Desktop bind mounts, repeated model verification/loading, swap and different libraries are confounders. Treat Deep latency as a release concern. Native CUDA took 6.500 and 66.390 worker seconds respectively, not directly comparable to API wall time. Both CPU Deep runs returned Uncertain, both CUDA Deep runs Likely Real. The verdict concerns origin. Local review remained false. Deep raw map hashes differed between host and container on both devices. No per-pixel equivalence has been established. GenD was not applicable, so this is not a facial-detector qualification.

|Check|Command|Result|
|---|---|---|
|API images|docker compose build frontend backend and docker compose -f compose.yaml -f compose.gpu.yaml build backend|PASSED — real Linux builds, with subsequent source-only layers applied offline to reuse installed dependencies.|
|Runtime dependencies|docker run --rm --network none IMAGE python -m pip check for both API tags|PASSED|
|Volume recovery|python -m scripts.recovery_phase64|PASSED — two files copied and restored on disposable volumes, case reopened. Host regression separately verified vault bytes, permissions, revocation and audit head.|
|Native GPU reference|python -m scripts.smoke_phase64 native-cuda|PASSED — [fresh CUDA outputs](performance/phase64/native-cuda.json) confirmed the archived score discrepancy.|
|CPU workflows|python -m scripts.smoke_phase64 cpu|PASSED — [measurements](performance/phase64/cpu.json).|
|GPU workflows|python -m scripts.smoke_phase64 cuda --ui|PASSED for startup, authentication, tenant denial, restart, export verification, batch 2/2, Quick and Deep execution. FAILED overall score gate. See [default CUDA run](performance/phase64/cuda-linux-default.json).|
|Matched score gate|python -m scripts.compare_phase64|FAILED — [per-detector comparison](performance/phase64/parity-linux-default.json). Both GPU Deep repeats exceeded tolerance.|
|Independent Linux host, cloud, full migration of live stores|NOT RUN|No external deployment or real data migration authorized.|

## Defects and controls

- FAILED initial internal-only port publication. PASSED after adding the fixed relay, tested through the actual Next proxy. Host port 3164 in tests, default 3000. No backend port.
- FAILED initial Deep scan. Linux path ordering produced a different source fingerprint and an unimported error sanitizer hid the cause. Sorting the same 46 source files in original Windows path order restored the exact profile digest without refitting. An initial host implementation failed three sealed regressions. The checkout was restored and compatibility changes isolated to the image. The build checks the normalized before/after source hashes and calls read_edit_ensemble. No archived signature or baseline was rewritten.
- FAILED initial CPU Deep memory check. Docker reported an OOM kill. PASSED after bounding model retention and allocator arenas. The high-water mark remains close to the limit. No precision reduction. The new behavior applies only in containers with JANE_LOW_MEMORY=1.
- GPU Deep fused local score 0.3502642693 versus native 0.3500928794. All reported raw detector scores individually met tolerance, with maximum difference 0.00007034 on DetectiveSAM. The fused score still fails. Native cuDNN 8801 versus container 8902. These versions do not prove causality. Disabling Flash SDP to match the Windows kernel availability produced a larger absolute fused gap of 0.000208493. Rejected and removed. No threshold or output rounding changes.
- The build commands ran before the final source adjustments. The runtime COPY and validation steps were reapplied with docker build --network none using the existing images as bases. The CPU smoke image contained the same normalized three source digests as the final build transformation. A separate redundant CPU rebuild was stopped when it attempted to re-download PyTorch. NOT RUN — clean rebuild from empty cache after final adjustments.
- Phase 6.5 should first compare decoded input tensors and intermediate FUSED and DetectiveSAM activations on the two systems, then verify a supported matched library stack without relaxing the gate. Repeat on more authorized development families and measure Linux-native storage separately. Preserve Phase 5C isolation.

## Final authenticated UI rerun

**PASSED** — python -m scripts.smoke_phase64 cuda --ui-only after restoring default Linux attention dispatch. [UI record](performance/phase64/cuda-ui.json). The earlier authenticated test failed because it required a manual-review warning for every fixture. The test now checks the actual review reasons and full-image region flags and allows more time for authenticated scans. The existing JSDOM integration test submitted one development PNG to the genuine service, checked evidence and maps, settings, keyboard dismissal and history, and rendered real Grad-CAM. The production UI was unchanged. The earlier interrupted run recorded no scan and was excluded. The [rejected kernel experiment](performance/phase64/cuda-no-flash.json) and [fresh same-device comparison](performance/phase64/parity.json) are retained. The UI pass does not clear the numerical blocker.

The checkout retains the original native code, including its missing safe_error import on the local editing failure path. Its container-only correction must be reconciled with sealed worker versioning before any native change. Docker stacks and temporary volumes from the tests were removed. No normal account or case migration was performed.
