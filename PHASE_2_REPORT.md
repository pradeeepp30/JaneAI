# JANE AI Phase 2 report

## Executive summary

Phase 2 adds original-byte metadata, image fingerprints and embedded Content Credentials to still-image jobs, including Quick Scan. JANE AI displays these as separate evidence alongside its existing learned assessments. Metadata indicators carry no model weight. The frontend uses the existing case file, viewer and theme. Retained jobs expose a versioned evidence record through the existing local proxy.

## Stage status and files

| Stage | Status | Implementation and verification |
|---|---|---|
| 2A Metadata and fingerprints | Implemented and tested, with format limits | src/data/properties.py reads EXIF and JPEG IPTC fields, standard embedded XMP declarations and supported history records. src/data/metadata_evidence.py parses dates and reports metadata consistency. src/data/fingerprints.py centralizes SHA-256, pHash and dHash. src/data/investigation.py adds threshold-based fingerprint comparison. Six focused tests cover these paths and signed credentials. |
| 2B C2PA and provenance | Implemented and tested for offline embedded JPEG verification | src/data/credentials.py obtains active-manifest checks from the official SDK. src/api/provenance.py models verification and local processing events. The pinned upstream signed JPEGs exercise different failure modes. Trusted-chain deployment validation and signed PNG/WebP interoperability remain open. |
| 2C Pipeline and API | Implemented and tested | src/api/server.py and unified.py share the original-image path. src/models/execution.py records classifier completion timestamps. src/models/assessment.py exposes inconclusive credential results. Both image analysis paths retain their original detector configuration and score semantics. The genuine Quick Scan HTTP test checks the evidence endpoint, original bytes, independent dimensions and partial execution. |
| 2D Workspace | Implemented with production integration coverage | File properties show filterable fields, copyable hashes and indicators. Content Credentials displays independent status fields and source relationships. A separate timeline shows events with source and verification labels. Model Scores groups detector records by task. The viewer adds pointer and keyboard panning while retaining zoom, fullscreen, coordinate inspection, overlays and Grad-CAM. |
| 2E Tests and reproducibility | Implemented | tests/test_phase2_evidence.py covers metadata, fingerprints and C2PA. tests/test_core_runtime.py extends genuine upload coverage. frontend/scripts/check-upload.tsx covers evidence rendering, the proxy, zoom and keyboard panning. scripts/fetch_provenance_fixtures.py pins fixtures. scripts/measure_core.py saves options, versions and per-run measurements. README.md, ARCHITECTURE.md and FORENSICS_RESEARCH.md document operation and methodology. |

## Architecture and API

The secure upload path retains immutable original bytes and assigns the original evidence ID. Image jobs open that raster for properties, orientation and visual hashes. The analysis worker reuses the ingestion digest, while the C2PA SDK validates the asset against the same original bytes. The independent global image and facial pipelines use their existing model registry, calibrated profiles and GPU scheduling. The verifier requires no learned model.

The existing job response gains `result.forensic_evidence` and `result.assessment.metadata`. The read-only `GET /jobs/{id}/evidence` endpoint returns the same structured record for retained completed still-image jobs, including usable partial results. Video and expired or cleared jobs have no such record. The endpoint accepts an optional local `include_gps=true` query. GPS coordinates are read directly from the immutable original only for that request. This query does not add coordinates to the stored result or ordinary exports. The existing comparison endpoint accepts an optional validated threshold between 0 and 64 Hamming bits.

The timeline preserves recorded timestamps and their sources, including declarations without offsets and events without times. It displays declarations and local processing history with explicit verification labels. It is a job record with the existing retention lifetime. No legal chain-of-custody certification has been performed.

## Verification and scope

The selected approach uses the existing Pillow 10.2.0 and c2pa-python 0.39.0 dependencies. The SDK is Apache-2.0/MIT licensed and uses its native c2pa-rs reader. ExifTool would expand coverage of maker notes and exotic formats. The current Pillow approach avoids an additional executable. No model downloads, model changes or additional runtime dependencies were required. [Official SDK and licensing](https://github.com/contentauth/c2pa-python)

The credential result distinguishes manifest discovery, asset binding, signature validity and signer trust. Signed fixtures include a valid signature from an untrusted signer, an altered asset with a valid signature, a broken signature with valid binding, and an external-only reference. The SDK does not fetch remote manifests or OCSP. Verification has a 32 MiB default asset limit. Native verification runs on the serialized worker. Suite verification for a signer that chains to a production trust root remains outstanding.

Metadata extracts commonly supported exposure, lens, camera, software, date and orientation fields. It reports selected IPTC creator, credit, source, copyright and caption, XMP identifiers and available action history, and EXIF thumbnail presence when readable. Maker-note-specific interpretation, extended XMP segments and thumbnail-content analysis remain unsupported. The API exposes selected declarations and normalized values. It keeps full source blocks in the immutable original only. Edited-file and format indicators are heuristic and preserve uncertainty about edit history.

Fingerprint comparison distinguishes byte identity, visual similarity and low hash similarity. Resizing and recompression are supported as similarity test cases. Common source and specific transformations cannot be established from the hashes. Detection rates on natural, edited and benignly processed populations remain unmeasured in this phase.

## Phase 1 debt and Phase 3 readiness

The existing single-user deployment boundary still applies. Optional localizers continue to use specialized adapters. The classifier cache does not bound whole-process memory. Personal ViT, Swin and DeiT checkpoint slots remain unprovisioned. Population-level classification and partial-edit detection accuracy, a clean-machine rebuild, and broader C2PA interoperability remain open. The evidence contracts are ready for incremental Phase 3 work on the local workstation after the verification gates below. Academic claims about detector accuracy and public deployment require separate validation.

## Measured Quick Scan performance

Windows 11, Intel Core i5-12450H, 16,831,897,600 bytes of RAM and RTX 3050 Laptop GPU with 4 GiB VRAM, NVIDIA driver 610.91. Both probes used the pinned B-Free and DDA models with CUDA, offline Hub access and the same 21-run PNG fixture protocol. Fixture SHA-256 79a8c7190d6ecdedeb11ef42add22344dff7749eaa96bdb9667b429e7657e9e5.

| Measurement | Phase 1 audit | Phase 2 |
|---|---:|---:|
| First full worker run | 5.829 s | 6.366 s |
| Warm full worker median | 0.998 s | 1.125 s |
| Warm full worker p95 | 1.147 s | 1.243 s |
| Warm classifier inference median, summed across B-Free and DDA per job | 0.271 s | 0.278 s |
| Warm forensic inspection median | Unavailable | 2.11 ms |
| Cold peak allocated/reserved CUDA bytes | 1,256,014,336 / 1,264,582,656 | 1,256,014,336 / 1,264,582,656 |
| Process RSS at start/end of first job | 576,208,896 / 4,095,287,296 bytes | 575,631,360 / 4,071,178,240 bytes |

Each warm percentile uses 20 runs. Total worker wall time covers decode, processing, inference and finalization. The timing script calls the same worker directly and excludes browser rendering, HTTP upload and queue wait. The PNG has no embedded signed credential. This probe measures neither maximum signed-asset verification cost nor corpus-level latency. Between-process and OS variation can affect the estimates. Classifier scores, combined score and verdict matched the baseline exactly on every run. Raw results are in results/post-audit-timing.json and results/phase2-timing.json.

## Test record

113 Python tests passed in 97.10 seconds with 121 warnings, including the existing 107 Phase 1 tests and six Phase 2 tests. All pinned fixture tests ran locally. The Next.js production build and independent TypeScript check passed. The Python summary is in results/phase2-tests.txt.

The isolated production upload smoke test passed against a fresh loopback frontend and API using genuine detector output. It checked one upload, the evidence projection, metadata filter and copy controls rendering, timeline and credential fields, zoom, keyboard pan dispatch, case reopening and real Grad-CAM rendering. System clipboard access, native fullscreen and physical pointer behavior were outside this DOM-based harness. The installed Python dependency check also passed.
