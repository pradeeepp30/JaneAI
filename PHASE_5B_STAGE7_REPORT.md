# Phase 5B.7 — Candidate selection and pre-validation freeze

## Executive decision

**Carry the fixed TruFor/FUSED So-Fake pair into independent local-integrity evaluation.** Keep FUSED alone as its lower-execution comparator and dual exit as a coverage challenger. On the same 68 edited and 68 source observations, the pair made four errors in 102 issued decisions. FUSED alone detected four additional edits at the same observed false-positive count, but made eight errors in 99 decisions. Dual exit gained coverage while quadrupling false positives. Among the ten directly comparable policies, none met the exploratory 1% or 2% image FPR target.

**Freeze spatial candidates by format and false-alarm requirement.** Strict JPEG component retention and PNG FUSED scale intersection warrant replication under a 5% **mean** area budget. Both violated 5% on individual controls. Binary intersection on JPEG and tapered TruFor tiling on PNG were the only policies in their respective comparisons that kept every control below 5%. Their mean edit IoUs were only 0.115 and 0.112. A low false-alarm requirement changes which evidence the system can recover.

| Gate | Status |
|---|---|
| Engineering consolidation | Complete. Versioned registry, matched tables, weights audit, freeze and verification package |
| Exploratory selection | Complete on consumed development evidence |
| Independent calibration and candidate validation | Blocked. Zero admitted families in either role |
| Final scientific evaluation | Blocked. No final collection provisioned or numerical fit frozen |

## Evidence and comparison design

The Stage 6 verifier checked 35 digests, 1,360 image routes, 138 spatial traces and 12 genuine runs; 68 complete worker assessments were available on two matched arms. The initial Python suite passed all 200 tests. The production model/configuration diff against v0.4.0 was empty. We used cached predictions and map scores throughout. The registry covers 41 candidate contracts across integrity, JPEG localization, PNG localization, uncertainty, origin, face and provenance. Each entry identifies task, input domain, required releases, features, decision policy, coverage and cost evidence. The disposition table records the reason for retaining or rejecting each. [Selection protocol](research/phase5b7/v1/SELECTION_PROTOCOL.md) · [Candidate registry](research/phase5b7/v1/registry.json) · [Disposition by ID](research/phase5b7/v1/decisions.json)

Image comparisons match family, representation, truth and byte digest on 17 MagicBrush families. Each family supplied eight observations. The Stage 5 protocol separates base fit, calibration, threshold selection and outer evaluation by family. Stage 2 learned a new stack and control-maxima cutoff on the other 16 families of each leave-one-family-out fold. Its five JPEG-aware features have the same form, but its parameters and operating point differ. Stages 3 and 4 use their own native masks and reference digests. The 18 JPEG edits and 12 controls come from several sources with incomplete grouping. Six CocoGlide PNG families each contribute one source and one edit. Regions, scales and recompressions never increase the independent family count. [Matched cohort and reference-mask digests](research/phase5b7/v1/spatial-cohorts.json)

## Image integrity and routing

| Candidate | Recall | FPR | Coverage | Errors among decisions | Mean detectors |
|---|---:|---:|---:|---:|---:|
| Frozen production local branch | 66.2% | 2.9% | 100.0% | 18.4% | 4.00 |
| TruFor alone | 63.2% | 11.8% | 73.5% | 14.0% | 1.00 |
| FUSED alone | 77.9% | 2.9% | 72.8% | 8.1% | 1.00 |
| Fixed pair, identity link | 72.1% | 2.9% | 75.0% | 3.9% | 2.00 |
| Four specialists and experimental profile | 64.7% | 2.9% | 72.8% | 9.1% | 4.00 |
| Fixed-margin escalation | 79.4% | 8.8% | 83.8% | 9.6% | 1.40 |
| Dual exit | 82.4% | 11.8% | 86.8% | 11.9% | 1.26 |
| Format-specific exit | 82.4% | 14.7% | 91.9% | 14.4% | 1.18 |
| Disagreement extension | 88.2% | 14.7% | 91.2% | 12.9% | 1.37 |
| One-second forward budget | 63.2% | 11.8% | 73.5% | 14.0% | 1.00 |

The fixed pair covered 75% of each class and abstained 34 times. FUSED alone covered 86.8% of edits and only 58.8% of controls. These are materially different operating points even though each issued two false alarms. Dual exit introduced 11 newly incorrect decisions relative to the pair and corrected one prior error. Its family-paired recall difference was +10.3 points (bootstrap interval 0.0 to +20.6); FPR rose by 8.8 points (−1.5 to +23.5). The four-head experimental profile is dominated. The broader Pareto front includes opposing coverage, recall and false-alarm trade-offs. Screening additionally at 5% observed FPR leaves just the frozen local branch, fixed pair, FUSED alone and four-head profile. The complete production investigation has only 68 exact matches: it flagged 3/17 edited 500px JPEGs and 17/17 edited 1024px PNGs, with zero flags on the matching 34 controls. [All metrics by size and format, including class coverage, AUC and denominators](research/phase5b7/v1/integrity.csv) · [Complete worker comparison](research/phase5b6/v1/production-comparison.csv)

![Matched image-level decisions](research/phase5b7/v1/matched-integrity.png)

## Spatial selection

| Format and candidate | Mean edit IoU | Mean benign area | Worst control | False regions/control |
|---|---:|---:|---:|---:|
| JPEG TruFor | 0.192 | 1.63% | 8.16% | 3.08 |
| JPEG CAT-Net | 0.210 | 8.80% | 62.49% | 0.83 |
| JPEG union | 0.282 | 10.13% | 62.49% | 3.42 |
| JPEG intersection | 0.115 | 0.31% | 1.47% | 0.50 |
| JPEG supported components | 0.242 | 2.27% | 14.15% | 0.33 |
| JPEG strict retention | 0.293 | 2.31% | 14.15% | 0.42 |
| JPEG selective strict | 0.251 | 2.39% | 14.15% | 0.75 |
| PNG TruFor full | 0.128 | 1.65% | 5.19% | 2.67 |
| PNG TruFor tapered tiling | 0.112 | 0.68% | 3.82% | 1.00 |
| PNG TruFor scale maximum | 0.133 | 1.98% | 5.46% | 2.50 |
| PNG FUSED full | 0.378 | 7.70% | 21.84% | 7.50 |
| PNG FUSED scale intersection | 0.392 | 4.28% | 9.07% | 8.50 |
| PNG FUSED component support | 0.416 | 5.62% | 12.80% | 5.83 |
| PNG selective intersection | 0.399 | 6.41% | 21.84% | 5.67 |
| PNG focused crop | 0.381 | 8.75% | 22.77% | 11.83 |

At 2% mean area, JPEG intersection and TruFor qualify; strict retention does not. At 1% mean area, only JPEG intersection and PNG tapered TruFor qualify in their respective tracks. Neither track has a candidate satisfying a hard 1% ceiling on every control. On PNG there is also no hard 2% candidate. Results under each interpretation, including empty sets, are archived. [Mean and per-image screens](research/phase5b7/v1/budget-screens.json)

The six-family PNG mean IoU difference for intersection versus ordinary FUSED was +0.014 with a descriptive paired interval of −0.069 to +0.100. Pixel recall fell from 0.606 to 0.513. Three of six controls exceeded 5% highlighted area even with intersection. Cross-scale component support had the highest mean IoU but failed the 5% mean budget. Focused cropping examined only 39.1% at fine scale. The apparent ranking depends on how much missed region area, false-region count and extra work matter. All 15 spatial candidates were nondominated under the recorded seven simultaneous objectives; the budget screens are more informative here. The one natural JPEG edit below 1% had zero strict-retention IoU, while all six primary PNG edits exceeded 5%. [Dice, recall, region detection, coverage, dataset strata and per-image violations](research/phase5b7/v1/spatial.csv) · [Edit-size strata](research/phase5b7/v1/edit-size.csv) · [Paired PNG intervals](research/phase5b7/v1/png-paired-deltas.csv)

## Calibration, ablations and cost

- **Encoding features.** Within the Stage 2 LOFO protocol, adding the JPEG indicator and its score interactions raised 500 JPEG recall from 0.412 to 0.765 at zero observed FPR. At 1024 JPEG it raised recall from 0.706 to 0.941 while adding one false positive. PNG recall fell by 0.059 and 0.118 at 500 and 1024 pixels respectively. This comparison isolates the feature bundle and its consequent refit. [Paired feature ablation](research/phase5b7/v1/jpeg-feature-ablation.csv)
- **Calibration and abstention.** Identity versus additional Platt gave Brier 0.0598 versus 0.0729, log loss 0.217 versus 0.280 and fixed-bin ECE 0.073 versus 0.109. Paired Brier change was +0.0131 (+0.0041 to +0.0220). Without abstention the identity policy made nine errors in 136 decisions. Its two cutoffs reduced that to four in 102. A margin of 0.6 on the same forecasts gave 108 decisions and two errors; this is one point in a development sweep. Temperature scaling reduced Brier from 0.2178 to 0.1626 on four other compression-study families. Keep it as a replication candidate. [Calibration](research/phase5b7/v1/local-calibration.csv) · [Abstention sweep](research/phase5b7/v1/abstention.csv)
- **Origin, face and provenance.** Keep the frozen origin and facial policies. Facial Platt, beta and isotonic links gave Brier 0.077, 0.067 and 0.071 on 226 observations in 113 groups. The frozen combined comparison had 90 observations. DDA Platt used a different 114-observation origin probe. None establishes an independently validated replacement. Credential verification reports signed assertions, missing credentials or failure separately. A photographic-origin result cannot veto local-edit examination. [Task-specific diagnostics](research/phase5b5/v1/origin-face-metrics.csv)
- **Resource trade-off.** On one 500 JPEG family, warm means were 0.220 s for TruFor, 0.599 s for the fixed pair and 0.486 s for dual exit. The latter two both reached 2.42 GiB allocated and 2.52 GiB reserved. The historical prior overestimated the fixed pair’s warm predict interval by 0.535 s. FUSED alone saves a detector execution; its standalone end-to-end latency was not measured in that matched run. Spatial focused FUSED took 3.35 s versus 8.12 s for exhaustive crops on one pair. Those timings do not establish general latency or localization gains. [Measured image costs](research/phase5b7/v1/measured-cost.csv) · [Spatial timings](research/phase5b4/v1/direct-timing.json)

## Freeze and readiness

The architecture manifest pins research procedures, feature order, eligibility, config and source digests, software versions and model identities. All 14 locally checked release files matched their expected digests. Development coefficients remain available for replay only. Independent coefficients and thresholds are explicitly pending. The existing router rejects unseen inputs outside its development scope. Phase 5C needs an independently fitted and compatibility-tested execution profile before it can produce findings on new families. [Architecture manifest](research/phase5b7/v1/architecture.json) · [Checkpoint audit](research/phase5b7/v1/checkpoint-audit.json)

TGIF training catalog screening found four source-ID overlaps with prior research. The intake includes eight SD2-sp edits with dimension-matched publisher masks from only two edited source IDs. No matched original for those two families was present in the bounded source sample. Per-original attribution, label/mask review, upstream overlap and disjoint allocation remain outstanding. No family was admitted and no final partition was opened. [Admission audit](research/phase5b7/v1/ADMISSION.md) · [Pinned publisher documentation](https://github.com/IDLabMedia/tgif-dataset/tree/fc5c557bd1a2d49a5dabc3676a54cfc44798f4ea)

The Phase 5C protocol prespecifies fit, threshold, validation and final roles. For the primary fixed-policy family false-alarm test, 153 independent negative families give 93.1% power against a 5% null if the true rate is 1%. Up to three false-alarm families pass. Apply the enrollment separately to validation and final testing. Pixel counts, format variants and repeated inference cannot supply these families. The Phase 5B selections were informed by many previously examined candidates on small cohorts; reported intervals are descriptive and do not remove selection bias. [Independent evaluation protocol](PHASE_5C_EVALUATION_PROTOCOL.md) · [Precision calculations](research/phase5b7/v1/precision.json)

## Final verification

The full Python suite passed all **207 tests** with 122 warnings in 188.45 seconds, including the original 200 and seven Stage 7 tests. The Next.js production build, independent TypeScript check, pip dependency check and Git whitespace check passed. The production model and configuration diff against v0.4.0 was empty.

Read-only Stage 7 verification checked **66 digests and 41 candidate contracts**, reproduced the freeze and budget screens, and checked quarantined asset digests. Historical verification covered 72 Stage 3 inputs and 282 baseline comparisons, 419 completed and 23 unsupported Stage 4 native records, 816 Stage 5 forecasts and 1,360 Stage 6 image routes. Stage 7 used the archived GPU measurements. These checks establish engineering reproducibility; independent scientific validation still requires admitted families. [Integrity manifest](research/phase5b7/v1/integrity.json) · [Progress and handoff](PHASE_5B_STAGE7_PROGRESS.md)
