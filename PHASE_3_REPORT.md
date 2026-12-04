# JANE AI Phase 3 verification report

## Executive summary

Deep Scan can now run two spatial detectors independently of global classification, retain their continuous outputs, and show where their responses agree or diverge. TruFor and CAT-Net v2 executed from local checkpoints on CPU and on the RTX 3050. Quick Scan reproduced its previous detector outputs on the regression fixture. Phase 3 establishes a local research instrument. Accuracy for an arbitrary submitted image or editor remains unknown.

## Scope and engineering decisions

The initial audit found both model architectures, converted weights, a fitted local editing stack, a bounded job worker, original-byte ingestion, CAT-Net coefficient extraction, region pooling, an existing inspector and image comparison. The changes extend those implementations. The default deep policy still uses its original fitted stack. Explicit selection runs the requested localizers independently. Its uncalibrated region threshold affects the display and experimental overlap only. The original classifier calibration and fitted feature extraction remain intact.

| Stage | Implementation and verification |
|---|---|
| 3A Spatial contract and scheduling | Shared inventory, execution dispatch, digest checks, oriented coordinates, separate raw and reliability maps, bounded retained artifacts and status recording. The existing worker serializes GPU use. Additional legacy specialists still have dedicated preprocessing adapters. |
| 3B TruFor | Existing official architecture and verified tensor checkpoint. Checked the release forward formulas, raw map, image score and reliability on real weights. Model inputs use float32 RGB divided by 256. The full-frame path caps the long side at 1024 and reports its actual input size. |
| 3C CAT-Net v2 | Existing digest-verified network, configuration and tensor file. Uses original JPEG quantized luminance DCT blocks, their quantization table and aligned RGB. Records each window and native logit shape. Exposes source block count and nonzero quantized AC fraction. Unsupported non-JPEG correctly has no map. |
| 3D Regions and Deep Scan | Native-response 8-connected components, display-space half-open boxes, map-pixel counts, area fractions, mean response and TruFor mean reliability. Preserves legacy reliability-weighted summaries. Independent binary agreement reports intersection, exclusive areas, threshold, map and IoU. Empty joint support has undefined union IoU when both masks are empty. Results remain independent of origin and provenance. |
| 3E Signals | Existing JPEG ELA, SIFT matching, block residuals and frequency energy remain available. ROI inspection adds median/Gaussian residual selection, YCbCr, local contrast, quantization tables, configurable ELA quality and local statistics. Original bytes remain immutable. Reference processing is documented below. |
| 3F Comparison and workspace | Reuses the existing theme, stage and controls. Added model/threshold selection, raw/reliability/agreement layers, region selection, native NumPy downloads, a selected-raster magnifier and geometry details. The comparison tool adds a guarded perspective model alongside the existing ORB similarity alignment. Tests cover resize, crop, rotation, JPEG, inserted patch, moderate perspective and unrelated images. |
| 3G Verification | Full Python suite, production build, independent TypeScript, genuine production-proxy upload test, offline worker benchmarks, CPU/GPU localization probes and fixture-based reference comparisons. No model fitting was performed. |

## Spatial and signal methodology

Coordinates are width × height with x increasing rightward and y downward. Encoded dimensions and EXIF orientation describe the original file. Display coordinates refer to the oriented raster. TruFor runs on the oriented full frame or on requested oriented crops. CAT-Net pads the encoded raster on the right and bottom to JPEG-block multiples with a 64-pixel minimum, processes aligned DCT/RGB windows, removes padding and applies the recorded EXIF transpose. Its preserved response is a restored display-space map. Native logits can have a coarser grid. The manifest records each actual input and logit resolution. A larger display raster adds no spatial resolving power.

The display uses fixed-scale 16-bit grayscale PNGs for raw responses and reliability. Original float arrays can be downloaded for retained jobs. A region threshold of 0.5 is provisional. Region summaries show the largest eight components. The experimental agreement compares matched oriented extents using nearest-neighbor resampling of threshold membership. A high overlap only means both models highlighted the same pixels at that setting. The existing calibrated branch uses its own versioned inputs. Partial local evidence cannot establish an editing technique.

TruFor tiles use tapered overlap accumulation, sequential windows, a cancellation boundary between windows, and a maximum of 36 windows. Requested tile size and overlap are configurable. At low measured free VRAM the worker can reduce the tile side to 256. Larger images can exceed the resulting window budget and receive an unavailable tile result. Failed or cancelled tile mosaics are withheld. CAT-Net slices aligned native RGB and coefficient grids at the same offsets. The default uses 512-pixel windows with a 384-pixel stride. The research-only full-frame function permits up to one megapixel. No crop is recompressed for CAT-Net. The standard worker can retry independent CUDA localizers on CPU after allocator OOM. The test injected an OOM at that boundary and executed the successful fallback with genuine CPU weights. Legacy fitted localizer paths retain their original execution policy.

The regional high-pass display scales absolute 3×3 median or Gaussian residuals by four. Local contrast is the 3×3 grayscale range. The FFT view subtracts mean luma, centers the 2D spectrum, takes log(1 + magnitude) and scales within the region for display. Its coordinates are frequency bins. JPEG ELA compares original decoded pixels to a controlled full-file recompression before taking the inspected crop. Boundaries, texture, noise reduction, normal edits and transcoding can all produce strong diagnostic responses. Grad-CAM remains explanatory saliency.

Comparison caps previews at 1200 pixels per side. Matrices map comparison-preview pixels into reference-preview pixels. Ratio-tested ORB matches feed RANSAC. A perspective candidate needs stronger support, a convex projected boundary and acceptable area. The selected transform then needs distributed inliers and sufficient overlap. SSIM uses grayscale Gaussian 11×11 neighborhoods inside valid overlap. The difference view thresholds mean absolute RGB difference at 20 levels and displays up to 30 components with at least 16 pixels. Illumination changes and compression can trigger those regions.

## Numerical checks and hardware

Windows 11, i5-12450H, 16,831,897,600 bytes RAM, RTX 3050 Laptop GPU 4096 MiB. Python 3.12.1, torch 2.2.2+cu121, original float32 protocols, existing optional jpeglib 1.0.2. The localizer runs use batch size one. Model sources, architecture revisions, SHA-256 and usage limits are in MODEL_REGISTRY.md and THIRD_PARTY_NOTICES.md. No additional runtime dependency was installed.

The reference check uses the reviewed release network and output formulas on the same pixels, without executing freshly downloaded code. On the 256×384 CASIA fixture the maximum absolute differences for TruFor anomaly, reliability and detection were all zero. CAT-Net returned 64×96 native logits. JANE AI restored logits before softmax. Maximum difference from an independent calculation in that order was 5.96e-8. Restoring the release probability raster after softmax differed by up to 0.03656. These tests exercise the local adaptations. Separate installation and execution of both complete upstream command-line environments remains unverified.

| Worker measurement | Phase 2 | Phase 3 |
|---|---:|---:|
| Cold Quick Scan | 6.366 s | 4.988 s |
| Warm Quick Scan median, 20 runs | 1.125 s | 0.907 s |
| Warm Quick Scan p95, 20 runs | 1.243 s | 1.019 s |
| Cold CUDA peak allocated | 1,256,014,336 B | 1,256,014,336 B |
| Cold CUDA peak reserved | 1,264,582,656 B | 1,264,582,656 B |

The same offline PNG and B-Free/DDA options were used. All 21 per-model scores, combined scores and verdicts matched exactly. The cold worker ended at 4,154,310,656 bytes RSS. These timings exclude queue, network and browser rendering. Differences between runs can reflect machine state. A general speed improvement has not been established.

On the 375×500 edited CASIA fixture the custom combined Deep Scan worker took 9.047 s. B-Free, DDA, TruFor and CAT-Net completed sequentially. Localizer collection took 2.038 s and 1.663 s respectively, including cold setup where applicable. Map postprocessing took 0.128 s and 0.090 s. Peak worker CUDA allocated/reserved was 1,257,369,088 / 1,285,554,176 bytes. End RSS was 4,396,363,776 bytes. A cold CAT-Net call includes the verified network load. Isolated CAT-Net load-only time was not measured.

| Standalone edited-fixture measurement | TruFor | CAT-Net |
|---|---:|---:|
| CUDA call | 0.333 s | 0.674 s |
| CPU call, four Torch threads | 1.666 s | 0.910 s |
| CUDA peak allocated | 637,456,384 B | 609,874,432 B |
| CUDA peak reserved | 677,380,096 B | 675,282,944 B |

On this fixture six experimental 256-pixel TruFor crops with 64-pixel overlap took 0.431 s on CUDA. The mean absolute difference from full-frame response was 0.0941. On a 672×1024 IMD mirror fixture, six CAT-Net windows took 1.202 s and peaked at 662,882,816 allocated bytes. The full-frame call took 0.736 s and peaked at 978,422,272 bytes. Mean absolute map difference was 0.0321 and maximum difference was 0.5789. Tiling can substantially change an individual pixel response. These single-image timings do not establish an optimal configuration.

## Reproduction and evidence

Run from the repository root in the existing venv with HF_HUB_OFFLINE=1. Run GPU workloads sequentially.

- scripts/measure_core.py results/ui-smoke.png results/phase3-quick.json reproduces the 21-run Quick Scan probe.
- scripts/measure_localization.py writes results/phase3-localization.json with fixture hashes, mask digests, resource readings and per-image pixel metrics.
- scripts/compare_localization_reference.py writes results/phase3-reference.json. It compares release formulas and original-coefficient full-frame/tiled CAT-Net.
- scripts/evaluate_localization_probe.py uses data/hybrid_probe/manifest.csv and saves individual raw predictions plus results/phase3-probe/report.json. This is a convenience development cohort.
- scripts/evaluate_localization.py measures aligned, versioned .npy predictions against an explicitly labeled manifest. It rejects missing family IDs, cross-split families/digests and incompatible annotation values or geometry. See FORENSICS_RESEARCH.md for threshold and ignore-mask policy.
- results/phase3-deep.json records the custom worker options, fixture name, resource readings, streams and detector executions. It was collected directly on the worker before the addition of the continuous raster download. The final download path was exercised by the production smoke test.

## Changes and verification boundaries

Backend changes span src/models/localization.py, catnet.py, manipulation_regions.py, tiled_edits.py and assessment.py, src/api/multistream.py, image_evidence.py, local_edits.py, investigations.py, server.py and unified.py, and src/data/investigation.py. The frontend changes cover page.tsx, the local proxy route, api.ts, specimen-stage.tsx, raster-lens.tsx, forensic-evidence.tsx, investigation-tools.tsx and scripts/check-upload.tsx. Research scripts are listed above. tests/test_phase3_localization.py covers release-forward checks, geometry, configurable diagnostics, artifact lifetime and fallback. README.md, ARCHITECTURE.md, MODEL_REGISTRY.md, THIRD_PARTY_NOTICES.md and FORENSICS_RESEARCH.md contain the operating and research documentation.

127 Python tests passed in 79.05 s with 122 warnings. The 113 existing tests ran with the new tests. The production build, independent TypeScript check, pip check and loopback production upload smoke test passed. The smoke test exercised job submission, restored model evidence, a NumPy response through the proxy, settings, history, keyboard pan and a real Grad-CAM explanation. Canvas rendering on physical displays, every interactive lens gesture, memory-pressure eviction under an actual exhausted host and public multi-user isolation were outside this verification.

TruFor is limited to informational and nonprofit use. CAT-Net loads the pinned official architecture and a strictly compatible tensor conversion from a pinned checkpoint mirror. Direct byte equality with the authors' hosted archive remains open. The authors list Apache 2.0 for the CAT-Net code and CC BY 4.0 for its weights, with third-party obligations. No public or commercial release approval follows from these local checks.

The host reserve setting JANE_HOST_RESERVE_MIB can evict idle CPU-side spatial model caches at an image job boundary. Queue limits, job retention and local-only processing remain in force. Inference buffers, evidence arrays, previews, other processes and global caches prevent a hard whole-process memory guarantee. Clean-machine reproduction, trusted production C2PA chains, personal classifier checkpoints, population accuracy and public deployment boundaries remain open. Source-family completeness and training-set overlap require independent verification before a publishable benchmark.

## Development cohort and Phase 4 readiness

TruFor completed 48 of 48 files. CAT-Net completed all 30 original JPEGs and reported the remaining 18 files as unsupported. Both ran offline on CUDA. No model failed on an eligible file. The development manifest includes 30 edited examples and 18 controls, with related derivatives in some cohorts. These rows do not constitute 48 independent source families.

| Edited cohort | Images | TruFor image-level reviews | TruFor mean mask IoU | CAT-Net mean mask IoU |
|---|---:|---:|---:|---:|
| CASIA v2 | 6 | 2 | 0.345 | 0.174 |
| IMD2020 mirror | 6 | 0 | 0.025 | 0.007 |
| AutoSplice | 6 | 2 | 0.206 | 0.448 |
| CocoGlide | 6 | 1 | 0.128 | Unsupported format |
| GPT-Image-1 edits | 6 | 0 | No reference masks | Unsupported format |

At its previously fitted image-level review cutoff of 0.82347548, TruFor flagged 5 of 30 edited images and 0 of 18 controls. Those are counts for the standalone TruFor rule. CAT-Net has no native image-level verdict in this experiment. An authentic control can still contain highlighted pixels at the provisional mask cutoff. For example, 2.69% of the first CASIA control was highlighted by TruFor and 0.061% by CAT-Net. On the first edited CASIA fixture their masks had zero intersecting pixels, while their respective IoUs with the reference annotation were 0.914 and 0.000. Requiring agreement on every edit would have discarded useful evidence on this case.

The infrastructure is ready for local Phase 4 development. A reliable operating point for subtle or modern generative edits remains an open research gate. The six GPT-Image-1 results specifically argue against treating a low TruFor image-level response as a clean result. External family-disjoint validation, independent upstream-environment reproduction and task-specific calibration are necessary before an accuracy or generalization claim.
