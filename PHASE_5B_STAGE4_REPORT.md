# Phase 5B.4 — When does tiling help localize an edit?

## Decision

**Carry FUSED So-Fake full-frame/tiled intersection into an independent PNG replication.** On six previously consumed CocoGlide edits, intersecting the two masks raised mean intersection over union (IoU) from 0.378 to 0.392 while reducing mean highlighted area on six source controls from 7.70% to 4.28%. Pixel recall fell from 0.606 to 0.513. The six-family paired mean IoU difference was +0.014, with a descriptive 95% bootstrap interval of −0.072 to +0.105. The data establish a measured operating-point trade-off. The direction of the IoU gain on new families remains uncertain.

**Natural tiny-edit recovery remains unverified.** The smallest annotated edit in the primary PNG cohort occupied 5.58% of its image. The constructed tiny-splice tests have exact references, but derivatives from a single source and donor share one family. Independent calibration and validation remain open.

![Measured operating points on six edited PNGs and six paired controls](research/phase5b4/v1/png-tradeoffs.png)

## A. Repository and evidence audit

Work began on the clean Phase 5B.4 branch at a72bd33. The prior verifier checked 72 inputs, 96 artifacts and all 282 historical spatial comparisons. It also checks the 14 Stage 2 artifact digests, 320 earlier detector record signatures and the frozen production model/config comparison with v0.4.0. The starting regression suite passed all 164 tests. Research code and results live outside the production source namespace.

The scored cohort contains 30 inputs: 12 paired CocoGlide PNGs, four prior splice fixtures, seven JPEG observations and seven new camera/brick fixtures or controls. Two edited/control JPEG parents account for six compression observations. The seventh JPEG is a larger IMD2020 edit. New source and donor images are CC0; neither produced an exact or perceptual candidate in the bounded screen of 225 historical inputs. Pretraining membership remains unknown. The study provisioned zero independent calibration or validation families and no final-test collection. A separate, unmasked development image contributes a resource observation only. [Input register](research/phase5b4/v1/cases.json) · [Partition audit](research/phase5b4/v1/partition-audit.json) · [Acquisition record](research/phase5b4/v1/acquisition.json)

## B. Geometry and scientific controls

The protocol fixes the primary endpoint, area ceilings, tiling grid and small-region thresholds before scoring. RGB boxes use half-open oriented coordinates. Edge windows anchor to the source boundary. Valid contributions are normalized per pixel; an uncovered tile mosaic contains NaN. The focused hybrid has full coarse coverage and reports its fine-scale footprint separately. The 36-window and one-megapixel research limits bound admission. The single GPU worker processes tiles serially and checks for cancellation between them.

TruFor normally retains native source dimensions up to a 1024-pixel long side. Each fixed-input FUSED or DetectiveSAM prediction uses the published 512-square network geometry. The experimental FUSED tile therefore changes field of view at fixed network input size. CAT-Net uses original JPEG coefficients. Its internally padded tensor, native logit dimensions and orientation are recorded separately from the restored map. The 23 PNG requests to CAT-Net retain unsupported status. The [methods and literature review](research/phase5b4/v1/METHODS.md) document coordinate transforms, scale semantics, related work, licensing context and reproduction commands. The prior literature already covers multi-scale forensic fusion and adaptive windows. These experiments supply no basis for a novelty claim.

## C. Native, tiled and compressed inputs

The main run produced **419 completed detector requests**: 212 TruFor, 200 FUSED So-Fake and seven original-byte CAT-Net full-frame requests. There were zero failed requests. Full-frame baselines for five models were reused where available. The opt-in native TruFor probe executed at 1152 × 768 versus the archived 1024 × 683 input. Mean absolute response difference on the common grid was 0.0763. It took 2.13 seconds and peaked at 1.80 GiB allocated. The absence of a verified mask precludes a localization accuracy comparison on that image. [Native probe](research/phase5b4/v1/native-probe.json)

On the 1024 × 768 IMD2020 image, native-bounded TruFor, the 384-long-side variant and the tiled variant each returned zero IoU for an edit occupying 1.19%. Single-window CAT-Net and its existing overlapping-window path differed by 0.0125 mean absolute response and 0.1768 maximum. They matched exactly on the six smaller JPEG inputs. For the same AutoSplice parent, CAT-Net IoU was 0.068 on the original, 0.000 at Q85 and 0.246 at Q50. The other compression parent is a control. These observations cannot support a JPEG-quality routing rule. [Compression observations](research/phase5b4/v1/compression.csv)

On the predefined PNG pair, the FUSED edit's tapered-mosaic IoU was 0.690 with four 160-pixel tiles, 0.693 with nine more-overlapping tiles and 0.752 with four 192-pixel tiles. This single-family ablation suggests that changing context can matter more than adding overlapping requests. Across the 12 PNGs, median full-versus-tiled mean absolute map differences were 0.040 for TruFor and 0.087 for FUSED. Signed response changes near internal tile edges were negative for both at the median. The records include overlap RMS, seam-touching false regions, tile coordinates and resource usage. [Scale and boundary measurements](research/phase5b4/v1/scale-resources.csv)

## D–E. Cross-scale fusion, non-JPEG fallback and small regions

| Mean benign-area ceiling | Highest mean IoU among eligible policies | Edit IoU | Actual control area |
| --- | --- | ---: | ---: |
| 1% | TruFor tapered tiles | 0.112 | 0.68% |
| 2% | TruFor maximum of full-frame and tapered tile responses | 0.133 | 1.98% |
| 5% | FUSED So-Fake intersection across the two scales | 0.392 | 4.28% |

Each row covers the same six edits and six controls. These are post-comparison choices among fixed policies. The 5% ceiling applies to the mean: three of six controls exceeded 5% for the winning method and the maximum was 9.07%. It produced 8.5 false regions per control versus 7.5 for ordinary FUSED. Fewer highlighted pixels can still form more separate regions. [All eligible and ineligible operating points](research/phase5b4/v1/png-comparison.csv) · [Per-family differences](research/phase5b4/v1/family-differences.json)

The earlier strict PNG fallback hit one of six edit masks, giving 0.012 IoU. Ordinary TruFor hit five, giving 0.128 IoU. The fine-component rescue policy tied ordinary TruFor at the displayed precision. FUSED maximum tile pooling had higher IoU (0.427) but highlighted 10.29% of benign pixels. FUSED cross-scale component support reached 0.416 and 5.62%, just above the loosest ceiling. The full-frame and tiled observations come from the same model. Only the explicitly named cross-detector rescue checks another detector.

On the camera/brick 16-pixel insertion, occupying 0.098% of the image, tapered FUSED tiling raised IoU from zero to 0.009. Intersecting those responses returned zero. On the 64-pixel insertion the corresponding IoUs were 0.026 full-frame, 0.121 tiled and 0.071 intersection. On the 128-pixel insertion they were 0.080, 0.065 and 0.008. The PNG candidate can therefore discard useful fine evidence. The 30-image cohort cannot meet the registered planning target of 97 independent tiny-edit families. [Small-region strata](research/phase5b4/v1/small-regions.csv) · [Per-image results](research/phase5b4/v1/per-image.csv)

## F. Accuracy and cost

On the six-family PNG cohort, one FUSED tile chosen by the coarse response reached 0.381 IoU with 8.75% control area. Choosing the first raster tile gave 0.394 and 10.12%. Exhaustive full/tile maximum gave 0.393 and 11.21%. None met the registered 5% mean ceiling. Focused sampling remains an exploratory compute-saving option. It has no demonstrated advantage over a fixed crop for subtle natural edits.

In a separate direct replay on one source/edit pair, full-frame plus one focused FUSED crop averaged 3.35 seconds, versus 8.12 seconds with all four crops. Corresponding TruFor times were 0.49 and 1.02 seconds. All 12 replayed maps matched their cached counterparts exactly. The two-image timings include decode, inference and fusion and exclude initial model loading. Order and warm-up affect the comparison. GPU peak allocation during the main run was 0.72 GiB for TruFor, 1.91 GiB for FUSED and 0.98 GiB for CAT-Net. The native probe is reported separately. [Measured latency and accuracy on identical inputs](research/phase5b4/v1/matched-accuracy-cost.csv) · [Resources](research/phase5b4/v1/resources.json)

## G. Research disposition

Replicate FUSED intersection alongside ordinary FUSED, TruFor and the prior strict policy on independently annotated PNG families. Include realistic tiny edits and per-image control ceilings. Do not promote fine rescue, JPEG-quality routing or adaptive crop placement on these observations. The optional [research viewer](scripts/phase5b4_viewer.py) displays native maps, coverage, boundaries, disagreement and measured region decisions. No product assessment or production checkpoint was changed.

The final Python regression suite passed **175 tests** with 122 warnings (114.06 seconds), including all 164 prior tests and 11 Stage 4 test cases. The Next.js production build, independent TypeScript check, pip dependency check and Git whitespace check passed. Streamlit application tests exercised the default research view and CAT-Net's unsupported PNG state. The [integrity manifest](research/phase5b4/v1/verification.json) covers 54 study files and separately pins the analysis code. The verifier checks source and mask bytes, all 419 completed native records, the 23 unsupported requests, restored displays and the prior archive.
