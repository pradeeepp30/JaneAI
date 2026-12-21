# JANE AI forensic evidence research methodology

## Inputs and metadata

The still-image pipeline accepts JPEG, PNG, WebP and BMP. Pillow 10.2.0 was used for this run under the historical PIL license. The metadata reader uses Pillow EXIF and JPEG IPTC/IIM support and bounded XML parsing for relevant XMP attributes and elements. JPEG APP1 and recognized image-info fields supply standard XMP. The service retains exact original bytes and returns selected source declarations separately from parsed dates and indicators. Raw binary blocks, free-form prompts and precise GPS are omitted from routine responses. ExifTool would expand maker-note and container coverage, with additional installation and process isolation costs. This phase uses the existing parser.

Dates retain explicit offsets and leave unknown offsets unknown. Unparseable declarations remain visible as source values and get an indicator. The rules compare comparable date ordering, decoded versus declared raster dimensions, orientation and cross-format creation dates. The one-day creation-date tolerance is a review heuristic. Editor names and AI-source terms remain declarations. Benign conversion, camera clock errors, screenshots, messaging and metadata stripping can all affect these fields.

## Fingerprints

SHA-256 identifies exact byte sequences. pHash uses the signs relative to the median of the 63 AC coefficients in the top-left 8-by-8 band of a 32-by-32 grayscale DCT. dHash compares adjacent pixels across a 9-by-8 grayscale reduction. Inputs are EXIF-oriented. The comparator reports Hamming distances for both hashes and considers both against the selected threshold. Re-encoding and resizing can preserve hash proximity. Flat scenes, logos, similar compositions and cropping can cause collisions or misses. Hash proximity provides no source attribution. PNG IHDR and the JPEG decoder provide stored depth where available.

## C2PA

The application uses c2pa-python 0.39.0, the official binding to c2pa-rs with Apache-2.0 and MIT license options. The local frontend and ingress expose JPEG, PNG and WebP verification. The service projects the active manifest, selected certificate fields, claim tools, actions, ingredient relationships and validation codes. Asset binding and signature outcomes come from the SDK active-manifest validation codes. Trust comes from the SDK certificate evaluation. Unknown checks remain explicit. The SDK receives original bytes under a size cap with remote-manifest and OCSP fetching disabled. Timeline actions retain their source and claim status. A signed claim records what a signer declared. Local timestamps record system events. See the [official SDK](https://github.com/contentauth/c2pa-python).

Use python scripts/fetch_provenance_fixtures.py to provision pinned upstream fixtures with verified SHA-256 digests. Run python -m pytest -q tests/test_phase2_evidence.py. The test suite covers valid signatures from an untrusted signer, bad signatures, an asset-binding failure with an unchanged signature, absent manifests, unsupported BMP, corrupted content, an external reference, and ingredient parsing. Store fixtures in ignored results/phase2-c2pa. Track the scenario, fixture revision and trust configuration in future benchmark manifests.

## Evaluation design

Use source-group splits that keep crops, transcoded derivatives and edits of the same source together across validation and test. Keep capture, generation, generative editing, traditional editing, benign processing, recompression, metadata stripping and credential-bearing cases as distinct cohorts. Keep provenance and heuristic errors separate from classifier metrics. Record transform recipes, source licenses, detector pins, hardware, SDK versions and the actual placement of trust roots. Current tests establish software behavior on fixtures. They cannot estimate population-level accuracy or support edit attribution.

Run scripts/measure_core.py with the identical fixture and settings used in the Phase 1 report to compare worker totals and classifier-only inference. Save raw runs and report the first run separately from warm percentiles.

## Phase 3 evaluation protocol

Use scripts/measure_localization.py for the fixed two-image development probe and scripts/compare_localization_reference.py for forward-formula and tiling checks. Both use existing pinned local inputs. The first CASIA JPEG in each label stratum is deterministic. It was reused for integration verification. Keep these samples out of future independent test sets. The revision-pinned CASIA v2, IMD2020 mirror and AutoSplice preparation scripts retain file digests. Family names are unavailable on some mirror exports. Those rows are ineligible for cross-split calibration until original, donor and derived image relationships are resolved. A mirror date or hash alone cannot establish identity-independent splits or grant redistribution rights.

For a labeled cohort, run scripts/evaluate_localization.py MANIFEST OUTPUT --threshold T --split test. The CSV schema is in the script docstring. Record the detector, revision, inference protocol and source dataset alongside each versioned manifest. Use a separate calibration partition to choose T. The evaluator checks family/digest partition consistency, file and mask digests, expected shape and finite responses. Masks must already match the oriented response grid. Values 0 and 255 mean background and foreground. Use --ignore for a distinct excluded value. Region masks with different donor/destination meanings need explicit conversion before use. Per-image IoU, Dice (pixel F1), precision, recall and ranking metrics are computed on included pixels. Empty denominators are null. Authentic-image false-positive area receives its own field. Optional paired image-level scores and labels yield threshold metrics and ranking metrics when defined. Images have equal standing as separate rows. Pooling pixels across images can hide failures on small edits.

For future evaluation, stratify authentic, synthetic, localized generative and traditional edits, and benign crops, rotations and recompression. Preserve source family and dataset partitions. Report intervals by resampling families when enough independent families exist. Verify annotation alignment, releases, storage requirements and reuse permissions before acquisition. COVERAGE pairs can stress false alarms on naturally similar objects and distinguish source and destination masks. NIST access depends on the current program and data agreements. Neither was acquired. [COVERAGE](https://github.com/wenbihan/coverage) and [NIST OpenMFC](https://mfc.nist.gov/).

Candidate research questions include whether spatial disagreement predicts unreliable localization on unseen editors, and whether memory-aware tile selection can preserve small-edit sensitivity on consumer GPUs. The current development checks cannot resolve either question.

## Frozen development evaluation

See research/EXPERIMENT_PROTOCOL.md for the protocol, research/DATASET_REGISTRY.md for provenance and research/BASELINE_EVALUATION.md for measured results. The baseline keeps signed credential fixture checks separate from binary classification, evaluates uncertainty through decision coverage, and measures spatial overlap only on aligned masks or explicitly labeled controls. Six shared digests appeared across historical partition labels. The leakage report retains the associations for exclusion during future cohort selection.

## Phase 5B.3 development comparison

See [the matched region-fusion study](PHASE_5B_STAGE3_REPORT.md) for the measured trade-off between localization and benign highlighted area, including the single-stream PNG failure and family uncertainty. The optional research viewer reads archived maps outside the production worker.

## Phase 5B.4 multi-scale localization

On six paired PNG families, intersecting FUSED So-Fake responses across scales lowered mean control area from 7.70% to 4.28%. Three controls still exceeded 5%. The study includes coordinate checks, native JPEG comparisons and direct timings. [Stage 4 report](PHASE_5B_STAGE4_REPORT.md)

## Phase 5B.5 calibration study

The additional Platt layer increased held-family Brier score on the balanced local-edit cohort. A mean spatial false-alarm ceiling also concealed individual control failures. [Calibration and operating-point report](PHASE_5B_STAGE5_REPORT.md)

## Phase 5B.6 adaptive routing

The dual exit saved detector executions but increased false positives against the fixed pair. All twelve registered GPU paths matched offline replay. [Routing report](PHASE_5B_STAGE6_REPORT.md)

## Phase 5B.7 pre-validation freeze

The fixed TruFor/FUSED pair is the development integrity reference. Spatial choices depend on format and whether the false-alarm ceiling applies to the mean or each image. Independent calibration and final-test enrollment remain open. [Phase 5B final report](PHASE_5B_FINAL_REPORT.md) · [Stage 7 selection](PHASE_5B_STAGE7_REPORT.md)

## Phase 5C.1 public intake

The intake ledger contains 47 quarantined assets in 25 provisional groups. Independent enrollment remains zero. The acquisition report identifies native mask geometry failures, TGIF attribution gaps, remaining role deficits and the custodial release procedure. [Stage 1 report](PHASE_5C_STAGE1_REPORT.md)

## Phase 5C.1B admission readiness

Four native copy-move pairs are ready for independent mask review. The expanded review queue covers 32 provisional connected groups. No independent cohort has met its enrollment floor. [Expansion report](PHASE_5C_STAGE1B_REPORT.md) · [Reviewer handoff](research/phase5c/stage1b/v1/HANDOFF.md)
