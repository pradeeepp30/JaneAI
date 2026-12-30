# JANE AI Phase 6.2 | Inference performance and resource optimization

**Decision. Keep the bounded worker changes for local use. Retain existing precision and serial execution.** Warm medians were lower on this fixture. Both first scans took longer. Peak CUDA allocations were unchanged. The evidence is insufficient for a general speed claim or a deployment decision.

## Timings

The Phase 6.1 working tree, including uncommitted security changes, was measured first. The second run used the same 500 x 500 consumed development JPEG, options, CUDA device, thread count and service instrumentation in a fresh interpreter. The input SHA-256 was 0242fc03863a2f21ff7d156ef1757951f71c03f94edb5aa043f92ff8281567b5. No private case data or Phase 5C assets were required.

Each cell shows baseline / optimized. Seconds include loopback HTTP submission, processing and polling at 100 ms until result receipt. The server and client shared a process. Service startup and the browser proxy are outside the interval. Two-item Quick batches used distinct vault records containing identical bytes. Timing includes run persistence and excludes initial case ingestion. No results were reused.

| Operation | First call s | Warm median s | Warm P95 s | Warm peak GPU allocated MiB | Warm peak GPU reserved MiB | Warm peak RSS MiB |
|---|---:|---:|---:|---:|---:|---:|
| Quick | 6.388 / 8.329 | 1.400 / 1.288 | 1.429 / 1.303 | 1197.8 / 1197.8 | 1206 / 1206 | 3897 / 2366 |
| Two-item batch | 2.598 / 2.536 | 2.546 / 2.408 | 2.604 / 2.568 | 1197.8 / 1197.8 | 1206 / 1206 | 2583 / 2367 |
| Deep | 62.067 / 68.194 | 17.422 / 10.821 | 18.006 / 13.489 | 1953.9 / 1953.9 | 2188 / 2188 | 6787 / 6835 |

Quick was process-cold after application startup. Batch inherited the Quick classifiers. Deep started with those classifiers warm and its localization stack cold. The first Deep run peaked at 8126 / 7162 MiB RSS. RSS was sampled every 25 ms and includes the client. CUDA values are PyTorch allocation counters, excluding non-PyTorch use. The hardware was the RTX 3050 Laptop GPU with torch 2.2.2+cu121 and 8 Torch CPU threads.

Only three warm repetitions per mode went into each interpolated P95. They describe observed variation on one image. They cannot estimate sustained tail latency, accuracy or performance on a diverse workload. Runs were sequential, baseline first. OS cache state, background activity, thermal state and paging were uncontrolled. In particular, Deep detector inference time changed substantially even though the expensive specialist kernels were unchanged. Do not attribute the whole difference to weight reuse.

## Stage measurements

Warm per-image medians in milliseconds, baseline / optimized. Detector totals sum recorded timings within the same actual job. The per-batch worker sample includes six images. The stages overlap and omit work such as queueing, some decoding, map rendering, persistence and network serialization.

| Mode | Input inspection | Detector load | Detector inference | Module.to | Final evidence assembly | Worker total |
|---|---:|---:|---:|---:|---:|---:|
| Quick | 10.12 / 11.06 | 453 / 570 | 312 / 497 | 848 / 570 | 0.11 / 0.16 | 1250 / 1219 |
| Batch item | 10.38 / 11.11 | 454 / 514 | 339 / 497 | 778 / 516 | 0.13 / 0.16 | 1211 / 1125 |
| Deep | 8.96 / 10.84 | 726 / 707 | 12728 / 5973 | 4090 / 4146 | 0.15 / 0.20 | 17297 / 10657 |

Input inspection includes orientation, metadata and credentials. Transform and input tensor transfer costs remain inside inference. Module.to records wall time in module placement calls, including same-device traversals and some offloads. It is a transfer proxy and does not isolate hardware copy time. The base offload timer excludes the new state reassignment. Cold detector load rose from 4.536 to 5.719 seconds for Quick and from 48.170 to 51.098 seconds for Deep. No speculative preload was introduced.

## Changes

- src/api/runtime.py and unified.py keep detached references to already cached CPU state for warm B-Free and DDA inference when available host memory exceeds the model size plus 2 GiB. Strict reassignment restores those tensors without a second full GPU-to-host weight copy. Normal offload still handles transient buffers and cold loads. The optimization is scoped to combined inference. Classifiers constructed by other paths can still use normal offload. No GPU model pool, cross-job image cache or parallel detector execution was added.
- Low-memory CPU retry can evict idle classifier weights while retaining the active model. This last CPU-only guard was added after the timing process started. It was covered by a pressure test and the separate retry probe. No fallback occurred during timed runs.
- unified.py defers face calibration until face scores exist and preserves the native raster for localization when the classifier thumbnail is reduced. server.py, advanced_edits.py and image_evidence.py avoid redundant preview copies. Original JPEG bytes still reach CAT-Net. case_batches.py releases the previous item before reading the next.
- Cancellation is checked around weight loading, local prediction, aggregation and optional diagnostics. Interrupted and failed jobs release unused CUDA allocator blocks. Cancellation remains cooperative and cannot interrupt an executing kernel. Existing byte and pixel limits, review behavior and evidence retention remain in force.

## Parity and precision

The paired comparison passed on 16 image executions in each variant across 12 requests. It checked exact classifier and local scores, combined score, verdict, review reasons, local review state, detector status and device, plus byte hashes for the retained TruFor anomaly and reliability maps and CAT-Net anomaly map. The five local detectors completed in each Deep run. Both GenD face detectors were inapplicable on this fixture. The check excludes variable timing, event IDs, full UI rendering and unretained spatial arrays. It does not establish facial, video or all-input equivalence.

The independent precision probe used the same JPEG and real B-Free and DDA models. Autocast FP16 shifted scores by approximately -0.00000567 and +0.00000502 respectively. Reject enabling it without threshold-near and broader validation. ONNX export was deferred because the exporter package was absent and installed ONNX Runtime offered only Azure and CPU providers. No CUDA ONNX equivalence or timing is claimed.

A controlled injected CUDA OOM at the prediction boundary triggered real CPU inference for both classifiers. CPU scores differed from CUDA by less than 0.00000006. The next GPU pass exactly recovered the baseline values. This tests recovery logic without exhausting workstation VRAM. It does not demonstrate survival of an actual process-wide memory shortage.

## Checks and release limits

Final regression run passed 263 tests in 104.13 s with 122 warnings. The first run passed 260 and exposed a missing revision attribute in three new test fixtures. Correcting the fixtures gave seven passing targeted tests, then the full green run. Tests cover cancellation, CPU storage restoration, pressure eviction, preview geometry and changed-output rejection. pip check, git diff --check, baseline patch applicability and git comparison of config and src/models against v0.4.0 passed.

The Warm Industrial frontend and research tree were untouched. Phase 6.1 controls remain active. Pillow 10.2.0 and Torch 2.2.2 remain constrained by facenet-pytorch 2.6.0. Transformers 4.51.3 and Accelerate 1.6.0 also remain migration blockers from the previous audit. pip check measures dependency consistency only. Keep trusted loopback use and the Phase 5C hold. No public deployment.

## Reproduction

Use the existing CUDA environment, local model cache, development controls and repository root. The benchmark refuses to overwrite existing timing captures. The included restore-baseline.patch contains only the inverse Phase 6.2 API changes. Apply it only in a disposable copy of this exact working tree, including Phase 6.1 changes, with access to the same development paths. Never run the patch on the live workspace. Run one job at a time.

~~~powershell
.venv/Scripts/python -m scripts.compare_phase62
.venv/Scripts/python -m scripts.precision_phase62
.venv/Scripts/python -m pytest -q
.venv/Scripts/python -m pip check
git diff --exit-code v0.4.0 -- config src/models
git diff --check
~~~

For fresh timings in the disposable copy, use the following commands. The comparison script reads before.json and after.json by default. For new names pass the two parsed documents to compare as shown.

~~~powershell
git apply --check performance/phase62/restore-baseline.patch
git apply performance/phase62/restore-baseline.patch
.venv/Scripts/python -m scripts.benchmark_phase62 rerun_base
git apply -R performance/phase62/restore-baseline.patch
.venv/Scripts/python -m scripts.benchmark_phase62 rerun_new
.venv/Scripts/python -c "from scripts.compare_phase62 import compare,root,json; print(compare(*(json.loads((root/f'rerun_{i}.json').read_text()) for i in ('base','new'))))"
~~~

Raw results and summaries are in performance/phase62. The most useful next experiment is an interleaved, multi-session benchmark with different image sizes and face eligibility, recording host pressure and separate device-copy events before making any throughput commitment.
