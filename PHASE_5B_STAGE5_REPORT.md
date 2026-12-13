# Phase 5B.5 — Task-specific calibration and false-alarm control

## Decision

**Keep the JPEG-aware fusion score as the simpler research baseline.** Adding a regularized Platt layer increased Brier score from **0.0598 to 0.0729** and log loss from **0.217 to 0.280** on held-out development families. Lower is better for both. The paired difference in Brier was +0.0131, with a descriptive family-bootstrap interval of +0.0041 to +0.0220. Both methods saw the same outer families. The adjustment had only four or five families per calibration fold. This result supports retaining the simpler baseline for replication, without establishing calibrated probabilities on uploads.

| Completion gate | Result |
| --- | --- |
| Engineering | CPU calibration, profile compatibility checks, decision replay, mathematical tests and an optional research viewer implemented |
| Exploratory research | Completed on previously consumed data with separate fit, calibration, operating and outer evaluation roles for the primary experiment |
| Independent calibration and validation | **Blocked.** Zero admitted independent fit or validation families. No certified threshold or production profile. No final-test collection provisioned by this study. |

![Reliability bins and selective risk on matched development observations](research/phase5b5/v1/development-calibration.png)

## A–B. Audit, acquisition and statistical unit

Stage 4 verification passed for 54 artifacts, 419 completed native records and 23 unsupported requests. The initial 175-test suite passed. The baseline comparison covers production model and configuration files against v0.4.0. Prior experimental files, checkpoint digests, the existing roadmap edits and production behavior were preserved. The calibration study used cached outputs on CPU. The primary fitting and serialization command took 10.05 seconds on this workstation.

The primary data consist of **17 MagicBrush source families**, each observed as a source/edit pair at two sizes and two encodings, for 136 labeled observations. The 816 forecast records are repeated policy evaluations. Each of the four family blocks is used once for outer evaluation. The other three blocks separately fit the five-feature fusion, estimate its calibration link and select thresholds. Derivatives stay with their source. Published Stage 2 results use a different fitting allocation and are provided only as historical references. [Registered protocol](research/phase5b5/v1/PROTOCOL.md) · [Exact family assignments](research/phase5b5/v1/folds.json)

Two version-pinned CC0 photographic texture derivatives were acquired and checked against 232 historical input digests and perceptual hashes. Neither produced a candidate match. The files have publisher provenance but lack paired positives, independently verified forensic labels and evidence of representative sampling. They remain in quarantine. The acquisition review identifies camera sources and generator corpora requiring rights, training-overlap and family review. New work needs disjoint cameras, donors, identities and edit systems across fit, threshold selection and validation, including independently reviewed tiny-edit masks. [Admission manifest](research/phase5b5/v1/admission.json) · [Acquisition sources and methods](research/phase5b5/v1/METHODS.md)

## C. Calibration by task

| Task and development cohort | Measurement | Interpretation |
| --- | --- | --- |
| Local integrity, 136 observations, 17 families | Fusion identity Brier 0.0598; extra Platt 0.0729; FUSED So-Fake + Platt 0.1151; TruFor + Platt 0.1403 | Identity also had lower five-bin ECE (0.073 versus 0.109). ECE depends on bin boundaries and counts. |
| Whole-image origin, 114 archived synthetic-probe observations | DDA + Platt Brier 0.0747, log loss 0.285 | Many origin groups are digest-based. Distinct bytes alone cannot establish distinct capture or generator families. |
| Facial integrity, 226 archived frames, 113 recorded groups | GenD PE: beta 0.0671, isotonic 0.0707, Platt 0.0774 Brier | Isotonic log loss was 0.429, worse than beta's 0.221. Source-group folds do not certify identity or training-set independence. |
| Frozen combined assessment, original 90-frame face comparison | Brier 0.0523, log loss 0.191 | Different cohort from the 226-frame refits. Avoid ranking these numbers as a matched comparison. |
| Provenance | Credential state and metadata semantics audited | There is no labeled probability endpoint for authenticity of the image content. |

The score inventory distinguishes model revisions, activation output, pooled anomaly responses, the learned reliability field, fitted margins, and actual logits. Frozen decision-policy references retain their original thresholds. Their ranking and threshold metrics are separate from probability metrics. No new model weights were used. [Detector and production-profile inventory](research/phase5b5/v1/detector-inventory.json) · [Historical reference](research/phase5b5/v1/historical-reference.csv) · [Origin and face results](research/phase5b5/v1/origin-face-metrics.csv)

Temperature scaling used actual saved FP16 classification logits on four compression-study families. Recomputing binary softmax differed from the archived scores by at most 6.3 × 10⁻⁸. Family-held-out temperature scaling reduced Brier from 0.2178 to 0.1626 in this small diagnostic. Temperatures ranged from 2.49 to 3.89 across folds. This is a replication candidate, with four families providing far less information than the 64 representation-specific observations might suggest. [Raw-logit results](research/phase5b5/v1/temperature-shift.csv)

## D. False alarms, uncertainty and distribution shift

The identity fusion's dual thresholds issued 102 decisions on 136 images, with four errors among accepted cases (3.92% selective risk). At full coverage there were nine errors (6.62%). Thirty-four abstentions are recorded. Two of 17 benign families had at least one positive decision. Treating that count as a fixed-policy binomial endpoint would give a 32.6% one-sided upper bound. Because folds and fitted policies differ, the number is illustrative. The data cannot certify a 5% false-positive rate. [Decision records](research/phase5b5/v1/decisions.json) · [Risk and coverage](research/phase5b5/v1/risk-coverage.csv)

For zero errors under a **prespecified fixed policy**, the one-sided 95% upper bound is 1 − 0.05^(1/n). Reaching 5%, 2% and 1% limits takes at least **59, 149 and 299 independent representative negatives**, respectively, for each claim and stratum. Selection on those same negatives invalidates this fixed-policy interpretation. A conservative target of 97 positive families addresses approximately ±10 percentage points for a worst-case Bernoulli sensitivity estimate. It does not determine precision for paired IoU or calibration slope. [Precision plan](research/phase5b5/v1/precision-plan.json)

At nominal 90% family-level conformal coverage, four or five selection families cannot supply the required finite order statistic. All 136 identity-arm prediction sets contained both labels. The sets therefore contributed no decision information. Entropy and margin describe model ambiguity, detector disagreement describes evidence variation, and unavailable or out-of-domain evidence triggers abstention. None measures all sources of uncertainty.

On matched JPEGs and PNGs, the identity fusion's Brier scores were 0.0754 and 0.0443. Separate TruFor Platt fits gave 0.1562 and 0.1253, versus pooled-fit scores of 0.1519 and 0.1287 on the same respective formats. The small differences point in opposite directions. Treat score drift and disagreement as monitoring signals. Label-dependent error drift requires independently verified labels. The primary sampling prevalence is 50%; population prevalence and the assumptions for prior adjustment remain unknown. [Shift diagnostics](research/phase5b5/v1/shift-and-disagreement.csv) · [Calibration metrics](research/phase5b5/v1/metrics.csv)

## E. Spatial operating points

| Fixed policy | Edited / control images | Mean edit IoU | Mean benign area | Maximum benign area | Controls above 5% |
| --- | ---: | ---: | ---: | ---: | ---: |
| JPEG TruFor | 18 / 12 | 0.192 | 1.63% | 8.16% | 1 / 12 |
| JPEG strict component retention | 18 / 12 | 0.293 | 2.31% | 14.15% | 3 / 12 |
| PNG FUSED scale intersection | 6 / 6 | 0.392 | 4.28% | 9.07% | 3 / 6 |

TruFor's JPEG cutoff sweep from 0.4 to 0.6 reduced mean highlighted control area from 2.40% to 1.11% and mean edit IoU from 0.207 to 0.180. Missing JPEG family relationships limit this to a descriptive comparison. For PNG, impose a 5% cap on **every** selection control and compare cutoffs 0.4, 0.5 and 0.6. Five of six family folds had no eligible cutoff. The remaining fold selected 0.6, then highlighted **7.14%** of its held control. The fixed intersection also produced 8.5 false regions per control. Neither adjusting the threshold nor averaging the areas resolved the per-image problem. [Spatial operating points](research/phase5b5/v1/spatial-operating-points.csv) · [PNG fold decisions](research/phase5b5/v1/png-family-selection.json) · [JPEG region-size records](research/phase5b5/v1/jpeg-threshold-trials.json)

All six primary PNG edit masks cover at least 5.58% of the image. The prior JPEG/cross-format probe contained one natural edit below 1%, on which strict retention had zero IoU. Image-level calibration cannot establish sensitivity to independently annotated tiny edits. CAT-Net remains JPEG-only, and agreement across FUSED scales repeats observations from the same detector.

## F–G. Profile registry, verification and readiness

The 28 development profiles bind their task, preprocessing scope, score meaning, model identities, checkpoint pins, features, fit-family digest, fold, prevalence, coefficients and operating cutoffs. The verifier replays the base stack and each decision from the source scores. The optional viewer exposes fit domain, forecast, abstention, entropy and conformal set alongside profile identity. Unseen domains, missing evidence and mismatched profiles cannot supply a calibrated decision. [Profiles](research/phase5b5/v1/profiles.json) · [Research viewer](scripts/phase5b5_viewer.py) · [Methods, limitations and primary literature](research/phase5b5/v1/METHODS.md)

**Phase 5B.6 readiness:** cached offline routing research can use these development comparisons. Keep the identity fusion as a reference, investigate temperature on new compression families, and retain per-image control ceilings in replication. Production routing, population probability labels and certified false-alarm thresholds require new independent evidence. No profile was promoted.

## Regression and replay checks

The full Python suite passed all 190 tests with 122 warnings. A subsequent focused run passed all 15 Stage 5 tests. Both research viewer views were exercised. The final read-only verification checked 29 sealed artifacts and replayed all 816 forecasts from their source scores. These checks establish software behavior and artifact consistency. Independent scientific validation remains blocked by the cohort admission gate. [Verification manifest](research/phase5b5/v1/verification.json)
