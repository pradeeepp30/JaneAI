# JANE AI Phase 5B.3 spatial localization study

## Decision

Advance strict strong-single-stream retention on the TruFor/CAT-Net pair to an independent development replication. On 18 previously used edited JPEGs it reached **0.293 mean intersection over union (IoU)** and highlighted **2.31%** of pixels on 12 matched controls. Simple union reached 0.282 and highlighted 10.13%. Pixel recall was slightly lower with the candidate, 0.344 versus 0.354. At a 2% control-area ceiling the candidate was ineligible and standalone TruFor led. Small edits and PNG fallback remain important failure cases.

![Measured localization and JPEG compression results](research/phase5b3/v1/development-tradeoffs.png)

## Stage A. Verification and scope

All 14 pinned Stage 2 artifacts passed SHA-256 checks, including the cross-validation predictions, compression experiment and routing simulation. The five detector logs cover 64 cases apiece. The Stage 3 verifier checks each of the 320 record signatures and compares production model code and configuration with v0.4.0. The initial Python run had 155 passes and one frozen-worker cache failure. The worker hashes all Python modules under src. Moving the experimental module into research/phase5b3 restored the original worker signature. Its corruption and resumption test subsequently passed. Prior experiment files were read in place.

The probe has 48 inputs. Thirty are matched JPEGs, 12 are source-linked CocoGlide PNG controls and edits, and six GPT-Image-1 edits lack verified pixel references. The latter contribute availability observations only. Four compression parents generate 20 derivatives. Four software-fixture inputs share a donor-connected family. This gives 72 distinct inputs and 76 study rows because four original JPEGs also serve as compression controls or edits. Every input is development material. Twenty-four original probe rows lack a source-group ID. A hash identifies their bytes but cannot establish family independence. No independent calibration or validation family entered the analysis. The sealed final evaluation remains unopened.

## Stages B and C. Evidence and fixed policies

The experiment uses the native anomaly arrays and TruFor's learned reliability output. The archive contained 48 TruFor and 30 CAT-Net responses. TruFor replay reproduced all 48 archived response arrays with maximum absolute difference zero. CAT-Net reused the 30 original JPEG maps. New sequential forwards supplied the other fields. All four unrestricted streams completed on 72 inputs each. CAT-Net completed on 50 JPEGs and returned unsupported status for 22 PNGs. Missing evidence is excluded from eligible comparisons. The two FUSED variants share a backbone design.

The graph uses up to 256 components per detector, direct pixel-intersection counts, directional and symmetric overlap, and bounded proximity. The viewer exposes original masks, learned reliability, selection rationale and supporting component IDs. See the [detector inventory](research/phase5b3/v1/detector-inventory.json), [registered policies](research/phase5b3/v1/candidate-registry.json), and [feature definitions, literature review and reproduction commands](research/phase5b3/v1/METHODS.md). Prior multi-scale forensic map fusion, complementary detector fusion and learned reliability all precede this implementation. The study makes no novelty claim.

## Stage D. Matched localization results

Mean control area is the average fraction of pixels highlighted across controls. False regions count connected predictions without reference overlap. The budget applies to the cohort mean. Individual images may exceed it. The fixed cutoff was 0.5 for native maps and the rank policies used their predefined within-image rule. All 282 historical comparable observations reproduced the earlier IoU, Dice, recall, highlighted fraction and false-region counts exactly.

| Method on matched JPEGs | Edit IoU | Pixel recall | Mean control area | False regions per control |
| --- | ---: | ---: | ---: | ---: |
| TruFor | .192 | .227 | 1.63% | 3.08 |
| CAT-Net | .210 | .247 | 8.80% | .83 |
| Intersection | .115 | .120 | .31% | .50 |
| Union | .282 | .354 | 10.13% | 3.42 |
| Any-overlap supported components | .242 | .292 | 2.27% | .33 |
| Symmetric 20% support | .242 | .292 | 2.27% | .33 |
| Directional 15%, minimum 16 pixels | .161 | .206 | .67% | .42 |
| Learned reliability gate | .215 | .238 | 2.27% | .33 |
| Strict strong-single retention | .293 | .344 | 2.31% | .42 |
| Closing, hole fill and pruning | .242 | .293 | 2.27% | .33 |
| Support-constrained dilation | .126 | .134 | .47% | .42 |

Proximity, minimum endpoint size, weighted reliability and 4-connectivity gave the same aggregate IoU as the symmetric policy on these JPEGs. The hard reliability gate lost overlap without reducing mean control area. Boundary refinement scarcely changed the result. The loose single-stream variant had slightly lower IoU and higher control area than the strict rule on JPEGs. Retain these negative results in the [complete baseline and ablation table](research/phase5b3/v1/paired_jpeg-summary.csv).

| Mean benign-area ceiling | Best full-coverage JPEG result | Best full-coverage result across formats |
| --- | --- | --- |
| 1% | Directional support, .161 IoU | Reliability rank across available streams, .019 IoU |
| 2% | TruFor, .192 IoU | Strict single-stream retention, .223 IoU |
| 5% | Strict single-stream retention, .293 IoU | Loose single-stream retention, .227 IoU |

Across formats there were 24 edits with references and 18 controls. No individual detector met the 1% budget on either cohort. The best eligible individual detector at 5% was TruFor on JPEG and FUSED So-Fake across formats (.179 IoU). The strict rule improved JPEG IoU by .101 absolute over eligible TruFor, at a higher control area inside the same budget. Fixed ceilings permit different realized control areas. The [budget results](research/phase5b3/v1/budget-comparisons.json) and [cross-format table](research/phase5b3/v1/cross_format-summary.csv) include full-coverage eligibility.

**Small regions.** On the natural cross-format probe, strict retention had zero IoU on the one edit below 1% area, .015 mean on eight edits covering 1–5%, .349 on eight medium edits and .346 on seven large edits. On the two constructed splices the actual pixel-difference areas were 0.24% and 3.84%, correcting the protocol estimates. Corresponding IoUs were .085 and .993. Both fixtures use the same source and donor. Their behavior cannot establish small-region sensitivity on natural edits. [Area-stratified measurements](research/phase5b3/v1/size-strata.csv)

**Compression.** For the same two edited parents, strict retention gave .491 IoU on originals, .460 at Q95, .452 at Q85, .490 at Q75 and .373 at Q50 with 4:2:0 subsampling. Q85 with 4:4:4 gave .443. These results show a decline at Q50 and a nonmonotonic response above it. Two parents cannot establish a quality cutoff or a compression-aware routing policy. The two control parents and all per-condition comparisons are in the [compression table](research/phase5b3/v1/compression.csv).

## Stage E. Multi-stream experiments and runtime

At fixed symmetric support, adding So-Fake to the pair increased JPEG edit IoU from .242 to .251, with control area rising from 2.27% to 8.62%. Adding DetectiveSAM yielded .248 and 15.57%. Combining all five streams reached .647 recall but .235 IoU and **59.03%** control area. Reject all-stream symmetric support at the registered ceilings. Shared detector architecture and containment of a small component inside a large prediction can both inflate apparent complementary support.

There were 308 new forwards and 30 reused CAT-Net maps. On the local RTX 3050 Laptop GPU, peak allocated memory ranged from 0.47 GiB for DetectiveSAM to 2.09 GiB for TruFor. CPU graph preparation and strict pair fusion took 3.21 ms median on the matched JPEGs. Symmetric support took 3.27 ms with the pair and 21.23 ms with five streams. These timings sum alignment, component extraction, graph construction and policy execution. The ordinary product worker has different end-to-end costs. Resource measurements include per-input resolution and graph size, individual forward times, process memory and map-cache storage. [Resource measurements](research/phase5b3/v1/resources.json)

## Stage F. Uncertainty and candidate selection

The 18 edited JPEGs lack verified independent family relationships for a cohort-wide interval. Their observed improvements are descriptive. The six source-linked CocoGlide edit families support a limited paired bootstrap with 2,000 draws and seed 2028. On these PNGs the strict pair policy uses TruFor alone, screening for unusually strong components. It missed five of six edits entirely. Its mean paired IoU difference against ordinary TruFor was ?0.116, with a descriptive 95% percentile interval of ?0.258 to ?0.020. This is a failure of the fallback even though the aggregate cross-format comparison favors the candidate. The [family-level differences](research/phase5b3/v1/known-family-differences.json) identify the stream set as well as the comparison. Selection across multiple candidate policies on consumed data introduces optimism. Detector performance on a new editor or a new camera pipeline remains unknown.

For Phase 5B.4, carry the strict two-stream rule, TruFor, plain supported components and simple union into a matched small-region and scale replication. Acquire rights-cleared, disjoint source and donor families and independently aligned references. Predeclare the control-area ceiling and minimum number of tiny edits. Evaluate the PNG fallback separately. Hold production promotion until independent calibration and validation are available.

## Stage G. Reproduction and regression

The optional [spatial viewer](scripts/phase5b3_viewer.py) loads archived evidence locally. Its Streamlit application test opened the viewer and exercised a detector-selection change. The Next.js production build, independent TypeScript validation, pip dependency check and Git whitespace check passed. The [integrity manifest](research/phase5b3/v1/verification.json) pins the analysis code, stage artifacts and per-input results. The map manifests carry individual native array archive digests. See [per-image measurements](research/phase5b3/v1/per-image.csv), [dataset breakdowns](research/phase5b3/v1/dataset-means.csv) and the [partition audit](research/phase5b3/v1/partition-audit.json).

The final complete Python regression run passed **164 tests** with 122 dependency and deprecation warnings in 96.31 seconds. Eight mathematical and geometry tests cover the new research path. They include missing reliability, unavailable JPEG evidence, source mismatch, graph bounds, endpoint support, interpolation, unsupported consensus and one-stream ranking semantics.
