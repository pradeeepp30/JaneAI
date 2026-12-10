# JANE AI core infrastructure report

## Executive summary

Stages 1A through 1D extend the existing local FastAPI worker, detector wrappers and Next.js case file. The eight installed classification checkpoints produced genuine offline predictions. Three personal checkpoint slots are empty. This work measures execution and score consistency. It does not establish improved recall for partial edits.

## Architecture and stage results

| Stage | Implementation and files | Verification |
|---|---|---|
| 1A | src/data/ingestion.py owns signature, MIME, suffix, byte and decoded-size checks, full first-frame decoding, sanitized names, unique evidence IDs and SHA-256. src/api/ingress.py bounds active multipart parsing and streamed request size. server.py retains original immutable bytes privately until cleanup. investigation.py, investigations.py and app.py reuse validation. | Eight ingestion and investigation tests passed. Real HTTP integration also checked duplicate identification, separate IDs, deletion and private original bytes. |
| 1B | src/models/execution.py wraps the released processors and models. server.py and unified.py call it for the manual and combined pipelines. assessment.py evaluates independent origin, facial integrity, local integrity and provenance findings. advanced_edits.py and multistream.py expose existing localization evidence. | Genuine offline inference, disagreement, abstention, partial failure and XAI regression coverage. |
| 1C | config/models.yaml and checkpoint_manifest.json record the seven Hub detector pins, secondary CLIP config and local B-Free release. checkpoints.py verifies Git blob IDs or LFS SHA-256 digests before loading. registry.py checks local tensor files and shard indexes. wrapper.py, dda.py and gend.py use reviewed architectures. | Eight installed classifiers ran offline. Downloaded a real 193-byte GenD config into an empty cache, verified its digest and reopened it offline. Did not redownload all installed weights. |
| 1D | src/api/runtime.py bounds the single worker and classifier host cache. server.py handles cooperative cancellation, completion-relative retention, timings and structured failures. The Next proxy restricts upstream processing to loopback. The frontend uses existing polling and displays independent assessments. | Real allocator-limited GPU fallback and recovery, queue saturation, cancellation and a repeated GPU timing probe. |

Additional changes include streamed hashing in combined.py, error redaction in src/utils/privacy.py, Streamlit score labels in src/ui/components.py, the psutil API dependency, scripts/measure_core.py and the four test modules test_ingestion.py, test_checkpoint_manifest.py, test_phase1_assessment.py and test_core_runtime.py. Frontend changes are confined to the existing proxy, page, API types, case summary and results panel.

## Detector availability

| Detector | Observed state |
|---|---|
| B-Free DINOv2-B/14 | Installed local converted release, genuine GPU inference. Official informational/nonprofit restrictions apply. |
| DDA DINOv2-L/14 | Pinned DDA_ckpt.pth verified and executed. Hub card declares Apache-2.0. |
| GenD PE-L/14 and CLIP-L/14 | Both verified and executed. Hub cards declare MIT. CLIP also needs two pinned backbone configuration files. |
| Community Forensics ViT-S/16 | Verified and executed, opt-in. Hub card declares MIT. |
| Deep-Fake-Detector-v1 SigLIP, v2 ViT, ashish-001 ViT | All verified and executed, opt-in. Hub cards declare Apache-2.0. |
| Personal ViT, Swin, DeiT | Trained checkpoints absent on this workstation. |

Revision-specific sources and digests are in config/checkpoint_manifest.json. Card licenses describe the named releases. Backbone, dataset and commercial distribution restrictions need separate review. See MODEL_REGISTRY.md and THIRD_PARTY_NOTICES.md.

## API and privacy

POST /jobs retains its multipart contract. Job responses add evidence metadata, detector_runs, phase, failure and performance where applicable. Result objects add detector_results and assessment. Missing calibration, timings and maps are nullable. The legacy status remains completed for usable partial results. Inspect phase for partially_completed. POST /jobs/{id}/cancel requests cooperative cancellation and preserves completed records. DELETE retains its clear-and-release semantics. GET /models distinguishes cache presence from loaded parameters. GET /health includes rolling worker-duration percentiles once enough completed jobs exist.

Original bytes are held in process memory and excluded from JSON. Derived images and crops have separate storage. Duplicate detection covers retained local jobs. Explicitly saved investigations still follow the existing SQLite retention behavior. Hub requests fetch checkpoint files only. The local launcher and proxy are intended for one trusted workstation user. This is not a multi-user evidence vault. Trusted local accounts, filesystem permissions and the older PyTorch runtime remain part of the security boundary.

## Hardware and measured performance

Windows 11, Intel Core i5-12450H, 16,831,897,600 bytes system RAM, RTX 3050 Laptop GPU with 4096 MiB VRAM, NVIDIA driver 610.91. Python 3.12.1 and PyTorch 2.2.2+cu121. Existing float32 classifier precision retained. No quantization or new mixed-precision path.

Immediate pre-change and Phase 1 worker measurements used the same local PNG, offline B-Free plus DDA Quick Scan, same options, fresh process then repeated calls. Network upload and browser time are excluded. Phase 0 had no comparable repeated-job p95.

| Measurement | Pre-change | Phase 1 probe |
|---|---:|---:|
| First run | 7.248 s | 6.724 s |
| Warm p50 | 1.030 s (5 runs) | 1.204 s (20 runs) |
| Warm p95 | Insufficient samples | 1.354 s |

All measured runs matched exactly on both detector scores, fused score (0.4659593545392655) and legacy verdict (Uncertain). Warm median was higher in this probe. No general speedup or population-level parity claim follows from one input. Cold B-Free peak allocated/reserved was 391/448 MiB and DDA was 1198/1206 MiB. Process RSS rose from 535 to 3881 MiB on the first run. RSS readings are endpoint samples. Under a 1.2% process CUDA allocator cap B-Free retried on CPU, scoring 0.48244552. With the cap restored the next run used CUDA and scored 0.48244464.

Raw local artifacts are results/core-phase1-before.json, core-phase1-after.json, core-phase1-inventory.json and core-phase1-oom.json. Reproduce with python scripts/measure_core.py IMAGE OUTPUT --runs 21. These measurements were collected during implementation. Later instrumentation and final-tree performance are not independently benchmarked.

## Tests and release boundaries

The staged checks included real local HTTP submission, duplicate detection, cancellation, an intentionally incompatible model selection with surviving genuine inference, missing files, changed file digests and real classifier outputs. The Python suite recorded 104 passing tests during implementation. The production frontend compiled and TypeScript passed. pip check found no broken requirements on the installed environment.

The current evidence does not establish a fresh install on Python 3.10/3.11, signed-credential trust coverage or population-level edited-photo accuracy. In-flight native forwards finish before cancellation. The host weight budget covers the classification cache, not all Python objects, OS file cache or existing research localizers. A CUDA budget controls PyTorch allocated resources and does not reserve physical GPU capacity. Deep Scan and video tail latency need separate workloads. Phase 2 can consume the new schema and retained original bytes. Separate validation data and reviewed localizer licensing remain prerequisites for stronger editing-method claims.

## Final-tree verification

The final offline Python suite passed all 104 tests with 121 upstream warnings in 154.29 seconds. The Next.js production build and its TypeScript check passed. The production upload harness submitted one job and passed automatic upload, fitted results, review reasons, settings, keyboard dismissal, session history and real Grad-CAM rendering. Its first attempt timed out during FUSED while the full Python suite was using the same machine. The isolated rerun passed. Run hardware integration workloads sequentially on this laptop.

## Post-implementation audit — 4 December 2026

Scope: the working tree on phase-1-core-infrastructure, based on commit 1f8149a with local Phase 1 changes. Primary runtime: Next.js plus FastAPI on the single-user Windows workstation. Inspection included the alternate Streamlit entry point, wrapper and adapter lifecycle, pinned artifacts, existing benchmark scripts and the serving/retention boundary.

| Feature | Audit status | Evidence and boundary |
|---|---|---|
| Secure image ingestion and validation | Implemented and tested | Content-derived format, declared MIME and extension agreement, byte and raster limits, image verification and full first-frame decode. Tests cover four formats, corruption, oversized inputs and HTTP rejection. Animated input validation is scoped to the analyzed first frame. |
| SHA-256 and original preservation | Implemented and tested | Digests computed over incoming bytes; immutable original kept separately from resized crops. HTTP test checks duplicate uploads receive distinct IDs, original bytes compare equal, private storage stays outside the response and deletion removes retained jobs. Process memory is the retention boundary. |
| Unified detector adapter | Partially implemented | The eleven registered classifier definitions share execution and result normalization. Eight installed models exercised this path. Existing localization, auxiliary analysis, CLI and Streamlit paths still have specialized lifecycle code. |
| Existing classification detectors | Implemented and tested | Genuine CUDA forwards for B-Free, DDA, both GenD variants, Community Forensics, SigLIP and both pretrained ViTs. Local custom ViT/Swin/DeiT execution with user-trained weights is implemented but untested here because the weights are absent. |
| Multi-dimensional assessment | Implemented and tested | Origin, facial integrity, localized integrity and provenance are distinct fields. Unit tests check disagreement, abstention, localized evidence and skipped face checks. No new signed-credential interoperability or editing-method validation. |
| Disagreement and uncertainty | Implemented and tested | Checks compare scores within the same target and task. Fixed a missing-model case where dropping a required fitted classifier before execution could leave a unanimous surviving detector and a definite dimension. Missing required evidence now causes abstention on its own task. |
| Hugging Face registry | Implemented and tested | Reviewed file manifests, full revision pins, DDA-specific weight name, secondary CLIP files and selected model downloads. Cache listings inspect presence/size; loading verifies content and label compatibility. Commercial rights remain model-specific. |
| Cache and offline inference | Implemented and tested | Eight classifier runs used installed weights with HF_HUB_OFFLINE=1 and Python socket connection calls blocked. A cache miss and digest mismatch are covered separately. First-time acquisition still requires a provisioned cache or checkpoint download. |
| Lazy loading and sequential GPU execution | Implemented and tested | API analysis, stress and XAI share one bounded worker. Repeated Quick Scans report misses on the first job and hits on subsequent jobs. Streamlit is a separate process and does not participate in the API scheduling guarantee. |
| Memory management and CPU fallback | Partially implemented | A real CUDA allocator cap forced B-Free to CPU, then the next run used CUDA. Classifier weight eviction is budgeted. Optional localizers, image buffers and concurrent application processes fall outside that host cache limit. Universal localizer OOM recovery is unverified. |
| Async queue, progress and cancellation | Implemented and tested | HTTP integration checked submission, polling, partial completion, queued cancellation and clearing. Saturation and timeout-boundary tests exist. Fixed worker shutdown/restart and partial status when a detector row fails outside the top-level error list. Active forwards cancel at a subsequent boundary. |
| Performance monitoring | Implemented and tested | Recorded per-classifier load/inference time, CUDA peaks, endpoint RSS, elapsed job time and cache counters. RSS is sampled; continuous CPU peak and production Deep Scan p95 remain unavailable. |
| Security and privacy controls | Partially implemented | Loopback binding, host/origin checks, proxy allowlist, private originals, credential redaction and upload bounds support a trusted local deployment. Saved case databases and checkpoints rely on OS access controls. Multi-user authorization, secure erasure and independent security certification are absent. |
| Cloud-independent execution | Implemented and tested | Installed detectors performed real local inference without Hub connectivity. The shipped primary launcher uses loopback services. Disconnected first-time installation of an empty workstation was outside the test. |
| Research reproducibility | Partially implemented | Model pins, file digests, label mappings, grouped benchmark preparation, saved profiles, a timing script and regression fixtures exist. Measurements refer to this installed environment. No fresh cross-platform rebuild, dataset redistribution or independent reproduction of edited-photo accuracy was performed. |

**Fresh timing probe.** On the 4 GiB RTX 3050, offline B-Free plus DDA Quick Scan took 5.829 s for its first run. Across 20 warm runs, median was 0.998 s and p95 was 1.147 s. The first run recorded 1,256,014,336 bytes peak allocated and 1,264,582,656 bytes peak reserved CUDA memory. All 21 runs matched the recorded pre-change scores and verdict exactly on the same input. These are worker times for one PNG; UI upload and rendering are excluded. This probe preceded the audit status-handling fixes. See results/post-audit-timing.json and results/post-audit-detectors.json.

**Final verification.** The complete offline Python suite passed 107 tests in 90.73 seconds with 121 warnings. New regression cases cover a missing required task member, a failed localization row and two consecutive application lifespans. The production frontend build, TypeScript check and dependency consistency check passed. A separate isolated production upload smoke test completed a real job through Grad-CAM, settings and session history. Every one of the eight offline CUDA classifier outputs matched its recorded Phase 1 fixture score exactly. The induced OOM probe returned 0.48244552 on CPU and the next job returned 0.48244464 on CUDA. The three personal checkpoints remain unavailable. See results/post-audit-tests.txt for the final test summary.

**Phase 2 readiness verdict: ready for incremental development on the existing single-user workstation.** The ingestion contract, independent assessment fields, serialized worker and offline classifier path have reproducible local checks. Keep these as regression gates. Shared or public deployment, general partial-edit accuracy, whole-process RAM guarantees and a clean-machine rebuild still need separate validation. The audited working tree contains uncommitted Phase 1 files; reproducing from the current base commit alone will omit them. This audit introduced no Phase 2 features.
