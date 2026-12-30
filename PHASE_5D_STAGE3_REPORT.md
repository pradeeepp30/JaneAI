# Phase 5D.3 — Dataset-driven fusion and robustness

**Decision.** Keep the Phase 5B reference for further research. The additive alternative lowered development recall at the same observed false-positive count. Neither is ready for production promotion or independent validation.

## Intake and scope

Selected native GLIDE inpainting pairs from the existing local CocoGlide collection using publisher filename linkage and per-item CC BY 2.0 records. Two source IDs (208901, 553094) are new to the screened Phase 5B/5D and historical detector prediction ledgers. Item 525322 was initially selected but later found in older production evaluations; its measurements are preserved and excluded from the new-family counts. These are two new development sources, both with an airplane prompt. Donor independence and upstream model exposure are unknown. No claim of unseen training data. No media redistributed.

Each original served as its paired benign control. Both arms underwent identical native PNG, 384-pixel resized PNG and 384-pixel JPEG quality 85 / 4:2:0 treatment. Supplied masks cover 3.89% and 16.67% of the frame. They represent publisher edit support, not independent changed-pixel reviews. The dedicated development inbox contained no new approved dossiers for clothing changes, background replacement or facial retouching. Genuine category labels, native pairs, reviewed masks and export histories remain human dependencies. No Phase 5C or final collection was opened.

## Detector and fusion results

24 new-family GPU forwards and 12 historical-family forwards were performed sequentially. Across six new edit observations, mean publisher-mask IoU was 0.599 for TruFor and 0.668 for FUSED So-Fake (raw fields >=0.5 projected to source geometry). Both policies flagged all three variants of 208901 and missed all three of 553094. Neither flagged any of the six corresponding benign variants. Thus observed recall was 1/2 families in each format, observed FPR 0/2, coverage 100%, with no abstention in this specific binary screening protocol. Variants cannot enlarge the family denominator. No qualifying independently reviewed regional strata emerged; the failed Phase 5D.2 regional extension was retained without refitting.

Mean timed detector forward per new-family input was 0.259 s for TruFor and 0.603 s for FUSED, with peak allocated GPU memory of 561,292,288 and 2,050,322,944 bytes, respectively. Maximum sampled process RSS was 3,722,821,632 bytes. These timings exclude loading, decoding, fusion and case handling. The per-forward archive contains scores, provenance keys, mask sizes, IoU, Dice, highlighted area, latency and memory.

## CPU robustness screen

Compared the five-feature Stage 5B.2 format-aware standardized logistic reference with an additive ablation dropping the two format-score interactions. Both use the same cached detector features and family-held-out fitting. Training cutoffs use the higher 95th percentile of training-family maximum benign responses. Applied the development-only final fits to the two additional families without tuning. The Phase 5B.5 dual-threshold/abstention protocol is separate.

| Held-out development observations (136, 17 families) | Recall | FPR | AUROC | Brier | Coverage |
|---|---:|---:|---:|---:|---:|
| 5B.2 reference | .853 | .015 | .972 | .051 | 1 |
| Additive | .809 | .015 | .976 | .049 | 1 |

The two fits made one false-positive call per 68 controls. Slightly better AUROC and Brier did not improve operating-point recall. On the 68 observations with archived complete production assessments, production integrity had 20/34 recall, 0/34 false positives and full decision coverage. At that same empirical FPR the retrospectively read ROC envelopes for both research policies reached 32/34 recall. This is a descriptive comparison using labeled outcomes to locate the ROC point, not an independently selectable zero-FPR threshold. Experimental forecasts remain uncalibrated for deployment. The two-family probe cannot support calibration or threshold selection.

## Native-coordinate alignment

Six authorized 256-pixel source controls each supplied two affine derivatives (rotation, scale, translation, anisotropic stretch and clipping), plus a mismatched source from the next family. On accepted positives we mapped a 17-by-17 native grid through the known forward transform and estimated inverse, restricting to visible points. ORB accepted 12/12 positives and rejected all six mismatches; median of per-pair mean errors was 0.221 native pixels. SuperPoint + LightGlue likewise accepted 12/12, rejected six mismatches and measured 0.296 pixels. No learned substitution warranted. These cyclic negatives reuse sources; neither result bounds real-world false registration rates. Existing landmark rejection remains documented in 5D.2.

## Reproduction and readiness

From repository root run the existing venv Python with modules research.phase5d3.intake, research.phase5d3.fusion and research.phase5d3.align, in that order. Preserve the shipped intake manifest to replay its historical comparator. Reuse the digest-pinned Stage 5D.2 ONNX asset and local dataset. Per-forward and per-alignment JSON checkpoints resume by completed input/action. Results reside in research/phase5d3/v1. For regression run python -m pytest -q tests/test_phase5d3.py tests/test_phase5d2.py tests/test_phase5d1.py (12 passed). Production config and models matched v0.4.0. No frontend, production or research admission changes.

Engineering and bounded development comparison completed. Category-level robust fusion, independent calibration and promotion are blocked. Next step: obtain reviewed native edit/control pairs from new source and editor families, with independent annotations and documented rights, before testing regional features or adjusting operating thresholds.
