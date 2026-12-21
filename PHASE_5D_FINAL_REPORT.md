# Phase 5D final report — consolidation and candidate readiness

**Decision.** Keep the format-aware TruFor/FUSED So-Fake logistic model as the local-integrity research reference and ORB as the registration baseline. All 5D alternatives remain experimental. Phase 5D consolidated evidence and engineering; independent fitting, candidate validation and final release remain blocked. The Phase 5B.2 fitting and cutoff procedure used for development comparisons differs from the Phase 5B.5 identity-link and abstention procedure specified for independent evaluation.

## What survived testing

| Experiment | Matched evidence | Decision |
|---|---|---|
| 5D.1 fusion | 17 consumed families, 68 edit and 68 control observations. Logistic recall .853, FPR .015, F1 .913, AUROC .972, Brier .051. The depth-two tree had recall .824 and FPR .059. | Retain logistic. Full decision coverage in this binary experiment. |
| 5D.2 spatial | Six PNG edit/control families. Full-frame and full-plus-regional each detected 4/6 edits with 2/6 false positives. Mean edit IoU fell from .128 to .067; eight of twelve inputs supported a crop. Tiling yielded 4/6 and 1/6 with .112 IoU. | Reject general regional extension. No verified category-level recovery. |
| 5D.3 simplification | Removing JPEG interactions detected 55 rather than 58 of 68 edits, both at 1/68 false positives. Brier improved slightly (.049 vs .051). On 68 matched production observations the descriptive ROC recall at zero observed FPR was 32/34 for both research fits; frozen production detected 20/34. | No promotion from a retrospective ROC point. |
| Additional GLIDE sources | Two new-to-screened-ledger source families, both airplane prompts. One detected and one missed across native and resized PNG and JPEG; neither benign source flagged. Mean publisher-support IoU .599 TruFor, .668 FUSED. A third source already in production evaluation was excluded from new-family counts. | Too few editors, families or verified masks to select a replacement. |
| Registration | Six original families, twelve known transforms and six cyclic mismatches. ORB and SuperPoint + LightGlue accepted all known transforms and rejected all mismatches. Median native transfer error .221 vs .296 pixels. Landmark-only registration also rejected a true transformed portrait in 5D.2. | Retain ORB. Learned correspondence and face geometry alone cannot verify local pixel alignment. |

## Portrait and unresolved failure modes

The supplied 400-square JPEG received a photographic-origin finding while both local raw maps reached the viewer (8 TruFor and 2 CAT-Net regions). The default fitted local branch scored .492 against .792, and FUSED So-Fake .827 against .999983. The resulting review margin .203 was below .5. Explicit custom localizer selection skipped the fitted ensemble with a recorded reason. No routing/display defect was reproduced. Cheek samples responded more than jacket and background samples, but lack reviewed truth. The supplied reference failed native registration; even 20 learned inliers on the diagnostic canvas had no corroborating textured cells. Preserve rejection and original bytes. Do not derive masks or retune thresholds from this incident.

JPEG re-encoding at Q95/Q50 reduced FUSED from .827 to .195/.001 on that portrait. Crops failed to establish recovery; image score, highlighted area and map evidence have distinct semantics. The historical compression and cost experiments show format/geometry sensitivity, including nonmonotonic effects. Larger-image focused crops sometimes saved time without a proven localization gain. Native JPEG coefficients remain necessary for CAT-Net. Clothing, background, skin and tiny natural edits still lack adequate reviewed, matched cohorts.

## Measurable engineering and research gates

For future **development screening**, register candidate, validation unit and geometry before looking at outcomes. Use identical eligible family sets, separate held-out editors, matching benign export histories and explicit failure/abstention counts. Require complete artifact provenance, deterministic replay, preserved native map geometry and successful serial operation within 4 GiB VRAM/16 GB RAM. Report cold/warm median and P95 latency and peak allocation/RSS on matched inputs. No universal millisecond target has been measured.

Advance a detector challenger for independent consideration only with higher full-denominator recall at a prespecified matched family FPR, no loss of class-conditional coverage, and a positive lower bound for the paired recall difference on newly reviewed families. For localization require positive paired IoU improvement at the same prespecified benign-area budget (show 1%, 2%, 5% budgets and individual violations), reporting Dice, pixel recall and edit-size strata. For registration require lower native transfer error with no increased false acceptance or reduced true-transform coverage on preregistered family controls. Report uncertainty and calibration/Brier, including unsuccessful comparisons. Insufficient precision means inconclusive. These are proposed engineering screens; the frozen Phase 5C protocol remains authoritative, including the one-sided family-FPR test against 5% and family-level sampling.

## Integration and reproduction

1. Keep separate origin, facial, local integrity, spatial and provenance outputs. Candidate registry pins code, results and recorded checkpoint identities. Replay only the necessary upstream script if a pin fails; investigate drift before interpreting results.
2. Expose any future challenger initially through the isolated offline evaluator. Store eligibility, format, profile ID, native geometry, held-out family, raw response semantics, missingness, cost and failures. Compare fixed detectors and frozen production on identical inputs.
3. Freeze architecture/procedures first. Only fit with admitted fit data, select thresholds on their own role, and validate before final custodial release. Product integration would require a separate reviewed change, compatible profiles, failure-path tests and rollback to the frozen baseline. No deployment is authorized.
4. From repository root run python -m research.phase5d4.verify, python -m pytest -q, and git diff --exit-code v0.4.0 -- config src/models. No new inference experiment is needed for consolidation.

Package: research/phase5d4/v1/registry.json, COLLECTION.md, development-form.json and RESUME_5C.md. Detailed source reports: PHASE_5D_STAGE1_REPORT.md through PHASE_5D_STAGE3_REPORT.md, PHASE_5B_FINAL_REPORT.md and PHASE_5C_EVALUATION_PROTOCOL.md.
Verification: the full Python suite passed 238 tests with 122 warnings in 273.28 seconds. The registry verifier matched 31 pinned dependencies. Git comparison against v0.4.0 showed no differences in config or src/models, and neither directory contained untracked files. The archived checkpoint audit was pinned; heavyweight checkpoint bytes were not rehashed in this pass.
