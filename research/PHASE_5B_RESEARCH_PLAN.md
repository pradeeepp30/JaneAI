# Phase 5B candidate experiments

Start by obtaining source-family and usage clearance for new paired photos, controlled edits, benign controls and legitimate masks. Keep the editor, operation, format and mask size. Store transformed variants with the original. Lock a separate collection for Phase 5C. No current split establishes population independence. The proposals below are hypotheses. Scientific novelty remains unestablished.

| Priority | Experiment and evidence | Design, cost and stopping criterion |
|---|---|---|
| 1 | Measure modern local edits and benign edits on newly acquired paired sources. Frozen editing stack missed 9/20 previously examined GPT-Image-1 outputs and 38/60 CocoGlide edits. | Run the frozen models first. Compare candidate local features at equal benign false-positive rate on a separate calibration split. Report family-paired recall changes by editor and mask area with coverage. Requires masks or independently reviewed labels and noncommercial rights review. Medium implementation cost, high data-curation cost. |
| 2 | Test retaining complementary spatial evidence. AutoSplice intersection mean IoU 0.156 versus CAT-Net 0.448 on six positives. | Compare single-stream, rank-pooling and reliability-conditioned spatial policies on the same eligible JPEGs and separate non-JPEG cohorts. Predefine IoU and authentic highlighted-area limits. Cached float arrays keep a first ablation CPU-only. Development improvement on this cohort alone is insufficient. |
| 3 | Profile scale and compression. One edited CASIA image lost all thresholded IoU under half-resolution inference with edited pixels still present. | Sample independent cameras and edit sizes. Use paired original/native/tiled views with aligned masks, matching JPEG quantization where practical. Record delta IoU, recall, cost and max VRAM. Monitor false alarms on benign edits. Multi-scale GPU runs can multiply per-image cost. |
| 4 | Study abstention and selective escalation. Quick Scan delivered seven correct origin decisions but eight inconclusive final verdicts on eight originals. | Model the cost of deferring to Deep Scan using recorded latency, conditional risk and coverage. Test calibrated confidence only after collecting disjoint labels. Keep origin and manipulation ground truths separate. An incorrect confident answer is a failure even when escalation is cheap. |
| 5 | Evaluate source- and domain-aware calibration if a diverse new cohort exists. Frozen face ensemble ECE 0.085 on 90 reused frames. | Fit candidate calibrators on new calibration families and estimate Brier, log loss, ECE and error under domain shift on validation families. Compare against frozen forecasts. Scaling is cheap; obtaining independent positives and negatives is the limiting cost. |

New detector candidates, adaptive routing, anomaly pooling and out-of-distribution gating require separate model-license review and memory measurements. Budget one GPU worker. The present experiments support starting data curation and controlled ablations. Release decisions require an unopened Phase 5C cohort and a documented power or precision target.

## First public-data intake

Staged 17 first-turn MagicBrush families from row group zero of the first development shard at revision 6c254560879df7851233ea0fd2ae2a62764d0ef2. Selection followed physical row order before any detector scoring. Each COCO family contains the publisher's source, edit and requested edit mask plus a locally encoded quality-85 JPEG control with 4:2:0 subsampling. The pinned card declares CC BY 4.0 for the dataset. Individual photograph rights and upstream model training membership still require review. The publisher's first-turn sources are processed inputs; raw camera files and capture provenance are unavailable here. [Publisher card and schema](https://huggingface.co/datasets/osunlp/MagicBrush/blob/6c254560879df7851233ea0fd2ae2a62764d0ef2/README.md)

Verified all 68 stored digests and all 17 masks contained both black and white pixels. Compared every source, edit and JPEG control against 623 unique digests from the six historical manifests, including a 64-bit pHash screen at Hamming distance at most six. Zero exact or candidate matches. Missing source IDs, transformed crops, other historical collections and unknown pretrained memberships can still conceal overlap. These families are reserved for development intake.

Every source is 500 by 500 pixels and every edit and request mask is 1024 by 1024. File size, encoding and resolution could therefore predict the label. Before running a discriminative experiment, include matched-resolution and matched-encoding benign controls, stratify by native versus resampled input, and keep every variant of a source in the same partition. A requested edit mask records the instructed area; actual changed-pixel ground truth needs independent review. Report a separate localization endpoint only on reviewed masks.

For an independent validation study, a planning target of 97 independent edited families gives an approximate worst-case 95% binomial margin of ten percentage points for a single recall endpoint. For a separate benign endpoint, zero false alarms in 59 independent families would give a one-sided exact 95% upper bound just below 5%. These are planning examples for one observation per family. Repeated variants, comparisons across editors, abstention and paired model comparisons require separate precision or power calculations. Record editor release, photographer/source identifiers, operation and control recipe before assignment. Seal final-test families before model selection.

Reproduce the intake from the project root with `.venv\Scripts\python -m scripts.phase5_data_intake`. It requires the Phase 5A historical-leakage artifact and its local inputs. The ignored data directory holds the versioned manifest, source instructions and media. No detector was scored in this collection step.

## Phase 5B.3 outcome

[Stage 3](../PHASE_5B_STAGE3_REPORT.md) evaluated fixed component rules at three benign-area ceilings. Prioritize independent replication of strict strong-single retention, source-linked PNG fallback analysis and additional small-region references before any production change.

## Phase 5B.4 outcome

Carry ordinary FUSED So-Fake and its full-frame/tile intersection into independent PNG replication alongside TruFor and the strict prior policy. For Phase 5B.5, define per-image control tolerances and acquire source- and donor-disjoint calibration families with verified tiny-edit masks before fitting thresholds. [Stage 4 report](../PHASE_5B_STAGE4_REPORT.md)

## Phase 5B.5 disposition

Keep the original JPEG-aware fusion link as the offline routing reference. Independent fit, operating and validation families are still needed before production calibration. [Stage 5 report](../PHASE_5B_STAGE5_REPORT.md)

## Phase 5B.6 disposition

Carry the always-two and FUSED-alone references into candidate comparison. The coverage-oriented dual exit requires independent false-alarm evaluation. [Stage 6 report](../PHASE_5B_STAGE6_REPORT.md)

## Phase 5B.7 disposition

Architecture and evaluation procedures are frozen. Stage 7 retains the fixed pair and FUSED-alone comparator, the dual-exit challenger, and separate JPEG/PNG spatial comparators. Enroll connected families into four disjoint roles and freeze independent numerical parameters before releasing the final test. [Independent protocol](../PHASE_5C_EVALUATION_PROTOCOL.md) Â· [Package and reproduction](phase5b7/v1/METHODS.md)

## Independent enrollment handoff

Phase 5C.1 staged camera controls, traditional copy-move pairs and TGIF source evidence. Phase 5C.2 awaits independently admitted fit and threshold families. [Intake and governance report](../PHASE_5C_STAGE1_REPORT.md) · [Custody instructions](phase5c/stage1/v1/CUSTODY.md)
