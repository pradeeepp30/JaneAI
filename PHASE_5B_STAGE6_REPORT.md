# JANE AI Phase 5B.6 — Adaptive detector routing

## Decision

**Retain always-run TruFor + FUSED So-Fake as the low-false-alarm development reference.** Letting TruFor exit early saved 0.74 detector executions per image and resolved 16 of the pair’s 34 inconclusive cases. It also raised false positives from 2 to 8 among 68 source observations. On the 102 images where both policies issued a decision, the pair made four errors and the adaptive policy made eleven. The extra errors therefore extend beyond the newly covered images.

The engineering result is a reproducible, opt-in cascade that preserves abstentions, partial spatial coverage and detector order. All twelve measured GPU paths matched replay exactly. Independent routing validation remains blocked. No production policy was promoted.

![Matched development coverage and detector use](research/phase5b6/v1/accuracy-cost.png)

## Baseline and protocol

The Stage 5 verifier checked 29 artifacts and replayed 816 forecasts from 28 development profiles. The starting suite passed all 190 tests. Production configuration and model code matched v0.4.0. Stage 6 lives under the research namespace. The prior two-head candidate, JPEG strict component policy, PNG intersection and Stage 5 identity fusion were reused from sealed inputs. The previously reported Stage 2 500-pixel JPEG margin result used a different fitting protocol; its 1024-pixel behavior already pointed to a size dependence. We registered the route matrix and GPU subset before Stage 6 evaluation. [Protocol](research/phase5b6/v1/PROTOCOL.md) · [Methods and reproduction](research/phase5b6/v1/METHODS.md)

Each of 17 MagicBrush families contributes a source and edit in two formats and two sizes. All four group roles from Stage 5 are preserved. The router receives task, size, format, checkpoint availability and a callback for one requested detector. It cannot index the evaluator’s labels or unrevealed detector scores. At each step it records its accumulated evidence, native score, profile identity, cutoffs, decision and escalation reason. Failure, cancellation or an exhausted forward budget ends the route and preserves observations already acquired. Single and pair decisions use the verified Stage 5 profile matching that fold, release and domain. A high genuine-origin score has no veto over image integrity. Face evidence requires facial eligibility, and credential status is kept separate. [Partitions](research/phase5b6/v1/partition-audit.json) · [Image traces](research/phase5b6/v1/traces.json)

## Image-level findings

Every row has 68 edit observations and 68 source observations. Recall includes all 68 edits. Risk is errors among issued decisions. A detector execution here is one selected detector on an image.

| Policy | Edits detected | False positives | Abstentions | Coverage | Selective risk | Mean executions |
|---|---:|---:|---:|---:|---:|---:|
| Frozen production local branch | 45 | 2 | 0 | 100.0% | 18.4% | 4.00 |
| TruFor alone | 43 | 8 | 36 | 73.5% | 14.0% | 1.00 |
| FUSED So-Fake alone | 53 | 2 | 37 | 72.8% | 8.1% | 1.00 |
| Always two, identity fusion | 49 | 2 | 34 | 75.0% | 3.9% | 2.00 |
| Four with development profile | 44 | 2 | 37 | 72.8% | 9.1% | 4.00 |
| Fixed margin | 54 | 6 | 22 | 83.8% | 9.6% | 1.40 |
| Dual-threshold exit | 56 | 8 | 18 | 86.8% | 11.9% | 1.26 |
| Format-specific first exit | 56 | 10 | 11 | 91.9% | 14.4% | 1.18 |
| Disagreement-triggered extension | 60 | 10 | 12 | 91.2% | 12.9% | 1.37 |
| One-second forward budget | 43 | 8 | 36 | 73.5% | 14.0% | 1.00 |

The production-local row replays the frozen review branch across all arms. We also recovered **68 complete production investigations** matching 500 JPEG and 1024 PNG. The full worker marked 3/17 JPEG edits and 17/17 PNG edits as suspected manipulation, with zero such flags on the 34 matching controls. The archive preserves the complete worker’s separate task findings and resource measurements. Its additional work makes its latency unsuitable as a two-head routing benchmark. [Full worker comparison](research/phase5b6/v1/production-comparison.csv) · [Worker assessments](research/phase5b6/v1/production-assessments.json)

**Escalation helped when TruFor abstained and hurt when TruFor exited too soon.** Dual routing requested FUSED on 36 images and resolved 18 TruFor abstentions with zero newly introduced errors relative to standalone TruFor. Against the fixed pair, it introduced 11 newly incorrect decisions and corrected one prior error, for a net increase from 4 to 14. Of 17 edits per arm, dual versus fixed-pair detections were 14 versus 9 on 500 JPEG, 14 versus 16 on 1024 JPEG, 14 versus 13 on 500 PNG and 14 versus 11 on 1024 PNG. False positives were respectively 3 versus 1, 1 versus 1, 2 versus 0 and 2 versus 0. A single margin or exit rule did not preserve the operating point across sizes.

The four-head disagreement extension improved recall but produced ten false positives. The one-second budget never admitted FUSED after TruFor because their combined estimated cost was 1.132 seconds. It reproduced single-detector coverage and left 36 requests inconclusive. With the same two observed false positives, FUSED alone warrants replication as a cheaper reference, with higher selective risk than the pair. Four heads with the experimental margin profile were dominated. The multi-objective frontier contains several policies because coverage and risk conflict. It supplies no unique winner. [Full metrics by arm](research/phase5b6/v1/metrics.csv) · [Risk, coverage and Pareto comparisons](research/phase5b6/v1/risk-coverage-cost.csv)

The dual-minus-pair differences were +10.3 percentage points for recall (descriptive family-bootstrap interval 0.0 to +20.6), +8.8 points for FPR (−1.5 to +23.5), and +11.8 points for coverage (+7.4 to +16.9). Related observations, repeated policy comparisons and consumption of these families in previous stages limit interpretation. The measurements cannot certify a false-positive target. [Family comparisons](research/phase5b6/v1/per-family.csv) · [Paired intervals](research/phase5b6/v1/paired-intervals.csv)

## Spatial escalation

The registered area gate requested the second stage when the observed first mask covered 1%–20% of the image. All policies examined the full frame at coarse scale. A focused PNG crop examined 39.1% at fine scale. The remainder has no fine-scale evidence.

| Format and policy | Mean edit IoU | Mean benign area | Controls over 5% | Extra work |
|---|---:|---:|---:|---|
| JPEG TruFor | 0.192 | 1.63% | 1/12 | None |
| JPEG strict TruFor + CAT-Net | 0.293 | 2.31% | 3/12 | CAT-Net on 30/30 |
| JPEG selective strict | 0.251 | 2.39% | 3/12 | CAT-Net on 17/30 |
| PNG FUSED full frame | 0.378 | 7.70% | 3/6 | None |
| PNG full/tiled intersection | 0.392 | 4.28% | 3/6 | Four tiles on 12/12 |
| PNG selective intersection | 0.399 | 6.41% | 3/6 | Four tiles on 9/12 |
| PNG focused crop | 0.381 | 8.75% | 3/6 | One tile on 12/12 |

Selective JPEG routing saved 13 CAT-Net calls but lost IoU and slightly increased benign highlighted area versus always-strict. TruFor alone was the only listed JPEG policy within a 2% mean-area budget. On PNG, selective intersection saved one tile per image on average but exceeded the 5% mean-area budget. Always-intersect met that mean budget while violating the per-image ceiling on half the controls. Focused cropping raised pixel recall to 0.655 versus 0.513 for intersection, but brought 11.83 false regions per control versus 8.50. None of the policies met the 1% mean budget. Natural tiny-edit performance remains unknown. [Spatial metrics, including 1%, 2% and 5% limits](research/phase5b6/v1/spatial-metrics.csv) · [Spatial traces](research/phase5b6/v1/spatial-traces.json)

## Sequential GPU measurements

Two registered 500-pixel JPEGs from one source family ran twice per policy on the RTX 3050 Laptop GPU. Each policy started with an empty model pool. All twelve traces matched cached order and final decision, and the maximum raw-score difference was zero. Times below cover decode through task decision. Warm statistics use the second pass on the source/edit pair.

| Policy | First source, including load | Cold model construction | Warm mean / median | Warm descriptive P95 | Peak allocated / reserved |
|---|---:|---:|---:|---:|---:|
| TruFor only | 2.865 s | 1.921 s | 0.220 s | 0.228 s | 0.70 / 0.78 GiB |
| Always two | 14.971 s | 13.047 s | 0.599 s | 0.632 s | 2.42 / 2.52 GiB |
| Dual exit | 18.735 s | 16.870 s | 0.486 s | 0.688 s | 2.42 / 2.52 GiB |

Dual routing escalated the source and exited early on the edit. Warm elapsed time improved on average for these two images, while its slower case took longer than the fixed pair’s slower case. The cost prior **overestimated** the pair’s warm predict interval by 0.535 s on average and dual’s by 0.188 s. This is large enough to reverse a budget decision. A budget intended to limit actual service time needs direct measurement across sizes, residency and hardware. Peak sampled route-end RSS was 3.75 GiB. Decode, synchronized adapter execution, load and remaining routing/fusion time are recorded separately. Preprocessing and postprocessing inside each adapter share its measured predict interval. [Direct runs](research/phase5b6/v1/genuine.json) · [Cost-model residuals](research/phase5b6/v1/cost-comparison.csv)

## Governance and readiness for Phase 5B.7

The two rights-cleared photographic intake files stayed in quarantine. Coffee was an exact match to earlier development evidence. The clock image had no candidate match against 234 historical image digests and perceptual hashes, but lacks independently verified manipulation labels and a matched positive family. Zero independent families entered calibration or validation. A replication needs disjoint camera, donor and editing-system families plus independently annotated small edits. The final Phase 5C partition was not accessed. [Acquisition record](research/phase5b6/v1/intake.json)

Phase 5B.7 can compare the fixed pair and FUSED-alone references, with dual exit as a coverage-oriented challenger. The cost estimates and the spatial area gate require replication before selection. Stage 6 provides no basis for a production change or a population-level authenticity decision.

## Regression and artifact verification

The final full Python suite passed **200 tests** with 122 warnings in 213.36 seconds, including the 190-test baseline, routing failures and scope checks, genuine-result parity, sealed replay and all three viewer views. The Next.js production build, separate TypeScript check, pip dependency check and Git whitespace check passed. The model and configuration diff against v0.4.0 was empty. Read-only verification matched 35 file digests and replayed every image route. Spatial results and measured GPU runs are preserved by digest. [Integrity manifest](research/phase5b6/v1/integrity.json) · [Progress and handoff](PHASE_5B_STAGE6_PROGRESS.md)
