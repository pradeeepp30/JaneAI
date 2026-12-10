# JANE AI architecture

## Runtime boundaries

```mermaid
flowchart LR
    Browser["Next.js case file and investigation views"] --> Proxy["Same-origin /api proxy"]
    Proxy --> API["FastAPI on loopback"]
    API --> Jobs["Process-local jobs and one inference worker"]
    API --> Cases["SQLite case event store"]
    API --> Tools["Compare, lens, reports, benchmark reader"]
    API --> Catalog["Checkpoint download worker / Hub cache"]
    Jobs --> Models["Scope-specific adapters and local checkpoints"]
    Jobs --> Evidence["Provenance, forensic maps, review and fusion"]
    Streamlit["Streamlit secondary app"] --> Models
    Scripts["Offline training, fitting and evaluation"] --> Profiles["Versioned JSON profiles and measured reports"]
    Profiles --> Jobs
```

| Boundary | Entry points and responsibilities |
|---|---|
| Launch | `scripts/dev.mjs` starts Uvicorn at 127.0.0.1:8000, waits for health, then starts Next.js at 127.0.0.1:3000. `scripts/start.mjs` uses an existing production build. `app.py` is the Streamlit entry point and uses shared low-level code directly. |
| Browser | `frontend/src/app/page.tsx` owns navigation, upload queue, run settings, job polling, selected evidence and browser session history. `layout.tsx`, `theme.css` and `globals.css` provide the current case-file identity. `frontend/src/lib/api.ts` contains response types, fetch helpers and CSV export. |
| Proxy | `frontend/src/app/api/[...path]/route.ts` streams allowlisted endpoints to `DETECTOR_API_URL` (loopback by default), with no-cache responses and a 10-minute forwarding timeout. |
| API job contract | `src/api/server.py` provides `GET /health`, `GET /models`, multipart `POST /jobs`, `GET/DELETE /jobs/{id}`, and `POST /jobs/{id}/explain`. Job objects expose progress, events, status, options and result. Crop objects and cancellation state stay in Python. |
| Other API routes | `src/api/investigations.py` has `/forensics/compare`, `/forensics/lens`, `/forensics/stress`, `/cases` and import/event/PDF routes, `/jobs/{id}/pdf`, `/model-downloads` and `/benchmarks`. Comparison and lens run on threads separately from the inference queue. Stress and explanations share the detector worker. Downloads have a separate worker. |
| State | Queued bytes and job results live in Python process memory. Cap is eight retained jobs. Default TTL is 1,800 s, checked every 30 s or on direct lookups. Cancellation releases queued upload bytes and is cooperative during work. The browser can hold source files and previews during its session. Video and CAT-Net use temporary files. Cases persist snapshots and previews under `JANE_CASE_DB` (default `data/jane-cases.sqlite3`). The service is single-worker by design. |

## Preprocessing and inference

1. **Admission.** `server.py:create_job` validates selected model names and requested fusion, supported suffixes, size (100 MiB by default), image content and decoded pixels (25 million), or basic video container signatures. It sanitizes the basename and enqueues once admitted. `src/data/video.py` checks duration (60 s default), samples uniform frame indices, returns times and decoded RGB frames, and removes its temporary file. Default frame count is 16, supported API range is 4–48.
2. **Still image branches.** `src/data/properties.py:inspect_image` extracts original byte SHA-256, JPEG quality proxy, file properties and selected tags. `credentials.py:verify_credentials` verifies embedded credentials from original bytes with network manifest and OCSP fetches disabled. Pillow EXIF-transposes and converts to RGB. The combined path retains an oriented local copy before bounding frames to 1,600 px longest side. CAT-Net also receives original JPEG bytes.
3. **Faces and global.** `src/data/faces.py:FaceDetector` wraps MTCNN. YAML uses minimum confidence 0.85, margin ratio 0.25 and minimum face size 20. `src/api/unified.py:run_combined_analysis` evaluates B-Free and DDA on frames and GenD PE/CLIP on face crops, treating absent faces separately. `ModelWrapper` lazily loads reviewed architecture code and checkpoint processor, resolves the fake class from checkpoint label configuration, batches and applies softmax. B-Free has native multiple views, DDA a center 336 px crop, and GenD uses release-specific transforms. `server.py:run_analysis` retains face-first manual and face-calibrated modes with an optional full-image fallback.
4. **Localization and heuristics.** `src/api/local_edits.py:check_local_edits` uses the installed advanced profile or standalone TruFor; `advanced_edits.py:run_advanced_check` collects the available checkpoints' maps and scores. `image_evidence.py:attach_image_evidence` adds ELA, noise, frequency, SIFT copy-move, optional MVSS-Net and overlapping TruFor tiles. `src/api/multistream.py:collect_assessment` adds TruFor, CAT-Net, spatial agreement, provenance and independently scoped global scores. CAT-Net analyzes RGB with native JPEG coefficients and restores orientation after tiling. Quick Scan skips localizers and general forensic evidence; local checks are still-image only.
5. **Rendering and coordinates.** Result previews commonly cap at 640 px. Some analyzer maps undergo resampling and projection. Region boxes use oriented original coordinates within their stream; the frontend scales them to the active displayed raster. The browser retains an original object URL for current uploads; reopened or detached history may have previews only. Verify oriented original and map alignment before changing layout or transforms.

## Decision contracts

| Path | Runtime rule |
|---|---|
| Default discovery | `GET /models` advertises `combined_vote` if its checked profile is available, otherwise calibrated face voting, otherwise YAML manual default. The direct API `Options` default is weighted voting. |
| Combined score | `src/models/combined.py:apply_combined` applies sigmoid to the fitted intercept plus face-presence term plus nonnegative coefficients on clipped per-detector logits. Face features use the maximum per model across faces in each frame. Missing expected features are neutralized and reported. Frame aggregation is mean or mean of the highest 25% (rounded up). Review on absent required evidence or errors, input outside observed resolution/compression/detail scope, Quick Scan, unexpected CPU protocol, videos, or a near-boundary score. |
| Manual / face calibrated | `src/models/fusion.py:fuse_predictions` supports mean, normalized configured weighted voting, optional ordered pickle stacking, and `calibration.py` fitted per-detector transforms with learned weights. A degraded fitted face run requires review. `review.py` adds missing models, no-face fallback, video, scope and disagreement checks for the fitted face policy. Standard default threshold is 0.50 with inclusive 0.40–0.60 uncertainty band taking precedence. |
| Local review | Standalone TruFor uses a strict profile cutoff around 0.8235. Active advanced profile `51298b2258ec8ac6` uses a learned nonnegative logit stack cutoff 0.7917664 and FUSED So-Fake specialist cutoff 0.99998295. Either can request review. Displayed review strength is the sigmoid of the largest branch logit margin relative to its cutoff; its boundary is 0.5. `attach_local_evidence` can add a review reason / change the verdict to Uncertain while preserving numerical global `p_fake`. |
| Spatial features | `manipulation_regions.py:summarize` multiplies TruFor anomaly and reliability pointwise, applies area-resampled up-to-8×8 patch pooling (top four mean), uses 8-connected components at absolute map level 0.5, and retains max response, active area, largest component and concentration across components. The map level is descriptive. Agreement is continuous intersection-over-union after aligning maps. TruFor display tiles are an independent inspection output. |
| Multi-stream and hybrid | `multistream.py:assess` matches version, checksum, feature and detector/device signature. A fitted logistic profile with temperature and an acceptance cutoff can emit one of four classes; a separate validated method profile may identify editing method. Provenance can appear as context, with only trusted signed claims considered as signed features. Missing profiles/required streams abstain. The older five-class `hybrid.py:assess_hybrid` also requires its own matching artifact. Neither artifact was installed. |

## Explanations

- `src/xai/gradcam.py` targets architecture-specific layers, handles DeiT prefixes and supported Swin tensor layouts, and projects DDA's center-crop response back to that crop. B-Free's multi-view Grad-CAM is explicitly unsupported.
- `src/xai/rollout.py` combines eager attention through supported global-attention transformers (ViT, DeiT, GenD variants, Community Forensics and DDA). It requires emitted attention tensors and a supported patch grid. SHAP in `shap_explainer.py` uses partition masking at 224 px with 64 default evaluations and is computed on demand. Its resize and masker constitute a different input space from native-view classification.
- Explain requests validate finished job, selected region and model compatibility. The serialized executor preserves Grad-CAM hook safety. Attribution maps explain model sensitivity. Localization mask values, TruFor reliability, and heuristic visualizations should each have their own legends and disclosure.

## Reuse and redesign boundaries

| Preserve and reuse | Targeted future refinement |
|---|---|
| `specimen-stage.tsx` and its filmstrip, split slider, overlays, zoom, coordinate and fullscreen controls | Retain specimen-first layout; add explicit layer source/coordinate semantics, improve side-by-side evidence navigation and test keyboard panning. |
| `results-panel.tsx`, `case-summary.tsx`, `local-edit-evidence.tsx`, `forensic-evidence.tsx`, `file-properties.tsx`, `content-credentials.tsx` | Make origin, local integrity, face integrity and provenance independently readable. Group detectors by scope. Clearly label each raw score, review strength and calibrated probability. |
| `investigation-tools.tsx`, `detector-scorecard.tsx`, existing theme, Settings and command palette | Split by route/domain as needed. Preserve the paper case-file style restored after user feedback. Validate dialogs, report keyboard paths and mobile reachability. Consider optional theme experiments separately. |
| Existing API types and report builders | Add fields compatibly and version report schema. Share the same metrics and evidence meaning across UI, API and exports. Keep Streamlit compatibility explicit. |

Implementation details and source status are indexed in [Model registry](MODEL_REGISTRY.md). The [audit](PROJECT_AUDIT.md) records functional and release limits.

## Phase 2 evidence path

Both still-image workers inspect the validated original through src/api/provenance.py. Pillow supplies metadata from the source image and an EXIF-oriented raster shared by fingerprints and inference. The native C2PA SDK receives the same original bytes. At finalization the API assembles typed timeline events and attaches them to both the job result and its evidence projection. The legacy verdict and the independent assessment and detector fields remain available. Video keeps the existing frame-analysis path. The Next.js proxy uses its existing local-only checks for the new evidence route.

## Spatial evidence and artifact API

The serialized worker routes both learned localizers through the existing Deep Scan evidence collector. The worker reuses TruFor output already produced by the fitted stack. An explicit localizer list bypasses that fitted stack and leaves its integrity assessment inconclusive. Quick Scan bypasses this branch. Continuous response arrays belong to the retained job. Completion publishes map links. Deletion and expiry remove access. Cancellation discards incomplete raster downloads.

POST /jobs accepts optional image settings localizers (null preserves the fitted stack, an empty list skips both independent localizers), localization_threshold (strictly between 0 and 1), tile_side (64 through 512) and tile_overlap (nonnegative and smaller than tile_side). The tile controls apply to experimental TruFor native tiles. GET /models exposes localization_registry. Completed results contain multistream_assessment.localizations and, when both maps cover the same oriented image, spatial_agreement. The PNG rasters use constant scales. GET /jobs/{id}/maps/{detector}/{kind} returns a NumPy file with pickle disabled. Allowed detectors are trufor and catnet. Kinds are anomaly, reliability and tiled_anomaly, subject to actual model output. Missing arrays return 404. The Next.js proxy allows these enumerated segments only.

POST /forensics/lens accepts optional radius, quality and residual_filter. POST /forensics/compare returns oriented source sizes, analysis sizes, a comparison-to-reference preview matrix and valid overlap on success. A failed alignment has no numeric SSIM or difference map.

## Persistent investigation boundary

src/api/cases.py continues to own case event serialization and verifies the local chain. case_schema.py migrates the SQLite event inventory in place. evidence_vault.py stores specifically retained original and derived bytes as SHA-256-addressed files with SQLite references. case_batches.py owns persisted queue state and dispatches into the same single analysis worker. The investigations API remains loopback-only and the Next.js proxy forwards fixed case route patterns and allowlisted query fields.

Case endpoints cover metadata PATCH, confirmed deletion, evidence upload and retrieval, storage verification, scoped similarity and comparison, annotations, run history, artifact downloads, batch submit/cancel/retry, and portable export/import/verification. The standard job endpoints and evidence retention continue to serve temporary runs. PHASE_4_REPORT.md describes the data model and security boundary.

## Scientific development experiments

The offline research CLI in scripts/phase5_run.py calls the existing worker serially. It indexes public research inputs by digest, records one atomic JSON result per sample and transformation, and separates origin, edit and face policies. The benchmark reader exposes completed aggregate summaries at GET /benchmarks under the optional Scientific development experiments key. Existing investigation storage is outside the research data path. Archive replay, leakage review and spatial evaluation are offline analysis steps. See research/BASELINE_EVALUATION.md for commands and artifact names.
