# JANE AI Phase 5B.1 scientific foundation

## Scope and decision

**Main finding.** On the same 17 development edits, the frozen fitted policy flagged all 17 at both PNG resolutions. JPEG quality 85 reduced that to 8/17 at 1024 pixels and 3/17 at 500 pixels. Removing EXIF while preserving native edit pixels changed none of the 17 fitted margins. Compression robustness is the first candidate experiment for independent sources.

The experiment is a development study of partial editing. All 17 DALL-E 2 families were already open for research. The principal scientific constraint is that the DetectiveSAM authors trained on MagicBrush and SIDA. The local source IDs can identify reuse within JANE AI, but the upstream per-checkpoint training IDs are unknown. Treat this cohort as same-domain, potentially overlapping evidence. An independent editor-specific validation or final-test claim requires a new collection. The production models, user interface, thresholds and fitted profiles were outside the change set. [DetectiveSAM paper](https://openreview.net/pdf/40e21d47ab2d65e8419b8927c9f32e15bdb8680a.pdf) · [MagicBrush paper](https://papers.neurips.cc/paper_files/paper/2023/file/64008fa30cba9b4d1ab1bd3bd3d57d61-Paper-Datasets_and_Benchmarks.pdf)

## Data and confounders

The intake retained all 68 original intake artifacts, including the 17 previously derived JPEG controls. The first 48 worker outputs survived an interrupted workstation session and passed independent checksum verification before resumption. Worker times sum active calls across the two sessions and include their cold starts. They do not measure uninterrupted service throughput. The 51 publisher assets comprise 17 first-turn sources, 17 edits and 17 request masks. Reconstructed controls create 170 role/condition assignments with 153 distinct encoded digests. The assignments cover source and edit at native encoding plus 500 and 1024 square outputs in RGB PNG and JPEG. Derivation uses RGB conversion, cleared ancillary metadata, Lanczos when geometry changes, PNG compression level 6, or baseline JPEG quality 85, 4:2:0 subsampling, no optimization or progression. No crop, stretching of a nonsquare input or EXIF rotation was needed for these square fixtures. Quantization tables, actual file sizes, metadata keys, parent digests, color modes and tool versions are in the manifest. Derived control media occupy 52.55 MiB. JPEG derivatives are research controls. [Control manifest](research/phase5b1/v1/controls.json)

All 17 native sources had no Pillow info keys. All 17 native edits carried EXIF. Sources were 500 square and edits 1024 square. Every native image decoded as RGB PNG. Native median byte size was 372,232 for sources and 1,039,142 for edits. Under 1024 RGB PNG the medians were 1,149,195 and 1,039,062. Under 500 JPEG they were 50,532 and 45,092. Matching an output encoder does not recover the pre-publication compression history, camera demosaicing, editor resynthesis, color management or spatial bandwidth of the original source. The direction of the size imbalance can even reverse. The paper documents DALL-E 2, while exact per-image editor builds are unknown.

All derivatives inherit their COCO family and development assignment. The duplicate screen checked exact SHA-256 and 64-bit pHash distance at most six across families, against the six historical manifests plus the fitted editing evaluation. The six manifests plus fitted observations covered 851 unique historical assets. Adding all locally staged CocoGlide source/edit pairs expanded the screen to 1,635 unique comparison files. It found zero candidate matches and zero known matching CocoGlide source IDs. Unknown donors, crops and pretraining overlap remain unresolved. Two additional publisher-attributed camera RAW files, totaling 11,804,733 bytes, came from the raw.pixls.us catalog with individual CC0 declarations and verified publisher SHA-256. They remain quarantined for camera development pending scene/photographer review and a documented RAW conversion protocol. [Admission checks](research/phase5b1/v1/admission.json) · [Camera receipts](research/phase5b1/v1/camera-intake.json) · [RAW catalog](https://raw.pixls.us/json/getrepository.php)

### Dataset coverage and acquisition decisions

| Source | Coverage | Access, grouping and resource decision |
|---|---|---|
| MagicBrush | Documented single-turn instructions include object replacement, insertion, removal, background and appearance edits. | Dataset card declares CC BY 4.0. Retain source-photo rights separately. Previously acquired cohort only. Native source is a published raster. [Pinned card](https://huggingface.co/datasets/osunlp/MagicBrush/blob/6c254560879df7851233ea0fd2ae2a62764d0ef2/README.md) |
| DEFACTO | Traditional splicing, copy-move and removal with probe and donor masks. | Source is MS COCO, shared with MagicBrush and CocoGlide. Donor graphs must join components before splitting. Over 100,000 splices alone makes whole-dataset acquisition inappropriate. Pilot ceiling of 100 MiB after source-license and donor-ID checks. [Publisher](https://defactodataset.github.io/) |
| Apple Pico-Banana | OpenImages source photographs with Nano-Banana edits, including clothing and backgrounds. | Noncommercial/no-derivatives terms and underlying image rights need review for transformations and redistribution. The release describes roughly 400k triplets. Request a metadata-first subset after clearance, with a 250 MiB pilot ceiling. Exact transfer requires selecting shards. [Publisher release](https://github.com/apple/pico-banana-400k) |
| PPR10K | Portraits with three professional retouches per image and photographer groups. | Group source, all retouchers and session. Human-region masks do not delineate changed skin. A skin-specific operation requires independent verification. Research-use photos with identifiable people need usage/privacy clearance before a bounded sample download. [Publisher](https://github.com/csjliang/PPR10K) |
| RAISE and raw.pixls.us | Camera-origin sources for a separately versioned benign RAW development pipeline. | RAISE offers 8,156 RAW files at approximately 350 GB for the full release, with subset selection. Prefer item-level rights and scene provenance. Current intake used only two per-file CC0 entries from the latter catalog, with a 9 MiB per-file cap. [RAISE](https://loki.disi.unitn.it/RAISE/download.html) |
| OpenMFC | Provenance-linked manipulation data and traditional editing. | Registration and license required. No agreement accepted. Dataset eligibility and sizes require authorized inventory access. [NIST](https://mfc.nist.gov/) |

This stage used local inference and public downloads with zero paid API calls. Download ceilings describe prospective disk budgets. Public preview access alone does not settle licensing. Independent modern OpenAI edits, documented skin retouching, clothing replacements, consent for personal images and source-matched benign control collections remain acquisition priorities. The existing GPT/CocoGlide data are consumed development sources.

### Partitions and annotation

Independent calibration, candidate validation and Phase 5C final evaluation each contain **zero admitted families**. There is no sealed final-test manifest. The [partition register](research/phase5b1/v1/partitions.json) records the empty independent partitions and the 17 admitted development families. A future custodian must obtain cleared independent sources and keep the final media and labels out of routine development access. The review queue distinguishes requested, automatically estimated, human-reviewed and verified reference masks. All 17 await independent annotation. The review importer validates exact edit geometry and grayscale labels, retains reviewer submissions and excludes disagreements from consensus. Human identity, independence and adequate registration require coordinator review. No primary MagicBrush pixel-accuracy metric is available. [Review queue](research/phase5b1/v1/review-queue.json) · [Review instructions and stopping rules](research/phase5b1/v1/PROTOCOL.md)

## Statistical design

Endpoint planning uses families as sampling units. With 97 independent positive families per editor the worst-case normal-approximation recall half-width is about 0.10 at 95%. Simultaneous Bonferroni intervals for four named editors would need about 156 per editor at that precision. Zero false positives in 59 independent benign families yields a one-sided exact 95% upper bound of 4.95%. Any observed false positives require a new interval. Do not recruit until a desired outcome appears.

For a two-sided exact conditional McNemar test at 5%, under the **assumed** family-pair gain/loss probabilities 0.15/0.05, the first sample size with at least 80% unconditional power is **168**. The calculation integrates over the random discordant count. A paired IoU-difference standard deviation of 0.25 would require approximately 97 independent reviewed families for a 0.05 normal-interval half-width. Under 60% independent acceptance, 112 families provide at least 95% probability of obtaining 59 accepted decisions. Selective accuracy needs class-specific counts and coverage. Three repeated variants with intrafamily correlation 0.5 imply a design effect of two. Using one paired summary per family avoids treating image variants as independent. Review assumptions on separate development families before registration. [Executable design calculations](research/phase5b1/v1/design.json)

## Modern-edit specialist audit

| Detector | Release and operation | Operating point, applicability and limitations |
|---|---|---|
| DetectiveSAM newer-editor | SAM2.1 Hiera base-plus with localizer/adapters. The 512 RGB bilinear input is paired with blur and deterministic noise streams. CUDA autocast produces a sigmoid pixel map. The top 1% mean is the local image summary. Official code 2ca86f1 and weights a90e147 are pinned with digests. | Archived standalone review cutoff 0.9985745. This is a localization summary. Its contribution to the fitted stack uses a separate coefficient. Authors describe MagicBrush/SIDA training and later editor-specific adaptation. Individual training membership remains unavailable. MIT wrapper source, separate SAM2 terms and unresolved weight redistribution. [Paper](https://proceedings.iclr.cc/paper_files/paper/2026/hash/262dd62fd1bbb30d6a6b4d578f5e65ff-Abstract-Conference.html) · [Publisher weights](https://huggingface.co/Gertlek/DetectiveSAM) |
| FUSED OpenSDID | Trainable SparseViT and frozen CLIP ConvNeXt-XXL semantic branch with sparse mixture of experts. ImageNet-normalized 512-square RGB input. Native softmax class 1 is the image score, sigmoid logits give the tamper map. Code e8580eb and weights b7dfe0c. | OpenSDID SD1.5 training. Frozen standalone cutoff 0.6722779. DALL-E 2 is an editor-domain transfer experiment. The local GPU path uses FP16 convolution/linear weights with FP32 normalization. Pinned revision lacks a root code license. [Official release](https://github.com/AntonNuzhdin/FUSED) |
| FUSED So-Fake | Same construction with separate So-Fake-Set weights and channels-last storage. The two variants share backbone architecture and are correlated evidence. | Standalone cutoff 0.99998295 also supplies the specialist review branch. Fitted stack cutoff 0.7917664. The exported composite score is a normalized review margin. An earlier pinned reference comparison recorded zero class-score difference and maximum mask difference 0.000229 on one input. Broader implementation equivalence and per-example training exclusion are unverified. [Prior parity check](results/fused_evaluation/native_parity.json) · [Rights notices](THIRD_PARTY_NOTICES.md) |

The prior joint FUSED research pass recorded about 1.91 GiB peak allocated GPU memory. Normal worker telemetry supplies job-level peaks and per-classifier measurements. Specialist-specific isolated peaks cannot be inferred by attributing the full worker peak to every model. Missing detections can reflect specialist domain, preprocessing or the high fitted operating thresholds. This design can identify paired sensitivity but cannot assign a unique mechanism or supply a new operating threshold.

## Recommended next experiments

1. Obtain source-family and rights clearance for an independent modern-editor collection and a separate set of benign camera processing controls. Review changed pixels and uncertain regions, with two independent annotators. Quantify achieved edit categories against documented instructions.
2. Compare the frozen policies on balanced, grouped, resolution/encoding-controlled inputs and report recall at a predeclared benign false-positive ceiling. A per-image rank intervention must account for forced hotspots on authentic images.
3. Consider OpenSDI MaskCLIP as a **research comparator** for a demonstrated gap in image or pixel localization on inpainted regions. First verify training-family overlap, license, reference preprocessing, unchanged baseline measurements and single-image memory on this hardware. IML-ViT is a separate possible traditional-edit comparator with known CASIA training, precluding an independent comparison on the consumed CASIA sample. No new checkpoint is necessary for this stage. [OpenSDI authors](https://iamwangyabin.github.io/OpenSDI/) · [IML-ViT authors](https://github.com/SunnyHaze/IML-ViT)

## Engineering verification

The complete Python suite passed **151 tests** with 122 warnings in 101.58 seconds, including the existing regression tests and nine stage-specific checks. The Next.js production build, independent TypeScript check and Python dependency check passed. The final verifier checked 68 intake file hashes, 170 control assignments, 102 checksum-bound worker results and the running experiment's source/configuration hashes. The Git comparison of production models and configuration with v0.4.0 was clean. The existing frontend changes in the working tree predate this stage. [Regression log](research/phase5b1/v1/regression.log) · [Build](research/phase5b1/v1/build.log) · [TypeScript](research/phase5b1/v1/typecheck.log) · [Dependency check](research/phase5b1/v1/dependencies.txt) · [Artifact digests](research/phase5b1/v1/verification.json)

## Measured development results

The table uses one first-turn source and one DALL-E 2 edit from each of 17 families per condition. Flags count the frozen fitted local review decision. AP is average precision. AUROC and AP use the continuous local review margin. Coverage counts completed fitted decisions. The independent image-integrity dimension is recorded separately.

| Worker condition | Edited flags | Benign flags | Coverage | AUROC | AP | Edit scored above its source |
|---|---:|---:|---:|---:|---:|---:|
| native | 17/17 | 1/17 | 34/34 | 1.000 | 1.000 | 17/17 |
| 500_jpeg | 3/17 | 0/17 | 34/34 | 0.830 | 0.847 | 16/17 |
| 1024_png | 17/17 | 0/17 | 34/34 | 1.000 | 1.000 | 17/17 |

![Measured development outcomes](research/phase5b1/v1/development-results.png)

| Worker condition | Integrity decisions / eligible | Integrity flags, edits / controls | CAT-Net map status | Size-only AUROC |
|---|---:|---|---|---:|
| native | 34/34 | 17/17 edits, 1/17 controls | {'unsupported': 34} | 1.000 |
| 500_jpeg | 34/34 | 3/17 edits, 0/17 controls | {'available': 34} | 0.356 |
| 1024_png | 34/34 | 17/17 edits, 0/17 controls | {'unsupported': 34} | 0.381 |

The size diagnostic ranks larger files as edited. AUROC below 0.5 indicates reversed ordering. Native dimensions and EXIF presence alone separate these two labels perfectly on this cohort. No result here establishes that a particular model read EXIF.

| Model, matched 500 JPEG | Edited flags / 17 | Benign flags / 17 | AUROC | AP |
|---|---:|---:|---:|---:|
| TruFor | 11 | 0 | 0.903 | 0.929 |
| FUSED OpenSDID | 12 | 7 | 0.630 | 0.618 |
| FUSED So-Fake | 0 | 0 | 0.938 | 0.958 |
| DetectiveSAM newer-editor release | 0 | 1 | 0.637 | 0.567 |

The machine-readable summary includes each specialist under every worker condition, both global-origin model outputs, origin abstentions, execution states, paired counts and unscored inputs. The cohort contains partial edits and camera-derived sources. A global generation score has no fully generated positive reference here. CAT-Net returns JPEG localization without a standalone image-level decision. [Worker summary](research/phase5b1/v1/baseline-summary.json)

### Controlled factor effects

Mean paired changes below are differences in the normalized review margin. Each comparison changes a specified processing factor and retains the same 17 content families. Bootstrap intervals describe variation across these development families. The results do not establish effects for other editors or camera pipelines.

| Role and contrast | Mean paired change | Family resample interval | Flags gained / lost |
|---|---:|---:|---:|
| source:500_jpeg minus 500_png | -0.007 | -0.058 to +0.039 | 0 / 1 |
| source:1024_jpeg minus 1024_png | +0.036 | -0.012 to +0.095 | 1 / 0 |
| source:1024_png minus 500_png | -0.002 | -0.049 to +0.038 | 0 / 1 |
| source:1024_jpeg minus 500_jpeg | +0.041 | -0.013 to +0.099 | 1 / 0 |
| edit:500_jpeg minus 500_png | -0.449 | -0.503 to -0.391 | 0 / 14 |
| edit:1024_jpeg minus 1024_png | -0.294 | -0.359 to -0.230 | 0 / 9 |
| edit:1024_png minus 500_png | -0.008 | -0.024 to +0.007 | 0 / 0 |
| edit:1024_jpeg minus 500_jpeg | +0.147 | +0.080 to +0.220 | 5 / 0 |

Operation counts use the requested instruction. Some groups have one image. Full per-family margins and counts by operation are available for inspection. [Paired contrasts and operation strata](research/phase5b1/v1/paired-factors.json)

### CPU spatial comparison

| Policy | Edits / controls | Mean IoU | Dice | Pixel recall | Benign area highlighted | False regions per control |
|---|---:|---:|---:|---:|---:|---:|
| catnet | 18 / 12 | 0.210 | 0.264 | 0.247 | 8.80% | 0.83 |
| intersection | 18 / 12 | 0.115 | 0.145 | 0.120 | 0.31% | 0.50 |
| max_rank | 18 / 12 | 0.206 | 0.288 | 0.322 | 8.93% | 10.08 |
| mean_rank | 18 / 12 | 0.124 | 0.180 | 0.145 | 1.85% | 3.50 |
| reliability_rank | 18 / 12 | 0.119 | 0.176 | 0.137 | 1.77% | 3.08 |
| supported_components | 18 / 12 | 0.242 | 0.289 | 0.292 | 2.27% | 0.33 |
| trufor | 18 / 12 | 0.192 | 0.227 | 0.227 | 1.63% | 3.08 |
| union | 18 / 12 | 0.282 | 0.340 | 0.354 | 10.13% | 3.42 |

The two binary masks disagree on 10.49% of pixels on average across 30 common JPEGs. Union admits single-model pixels and increases both recall and benign highlighted area. Requiring support somewhere in each connected component retains more evidence than strict pixel intersection. These comparisons use consumed historical references. The remaining 18 inputs are unsupported by CAT-Net. Eligible single-stream results are in the [spatial summary](research/phase5b1/v1/spatial-summary.json).

### Hardware and verification

The i5-12450H workstation reported 16,831,897,600 bytes of system RAM and an RTX 3050 Laptop GPU with 4,096 MiB and driver 610.91. Across 102 serialized deep-worker calls, recorded time totaled 3008.7 s. Median was 21.91 s and p95 was 71.91 s. Peak allocated/reserved GPU memory was 2.09/2.20 GiB. Largest sampled end-of-call RSS was 8.98 GiB. Timings include cold and warm local cache conditions and varying workstation load.
- trufor measured a maximum 2.09 GiB allocated during isolated forwards. Reference score absolute difference from the worker was 0.
- sota_top measured a maximum 0.47 GiB allocated during isolated forwards. Reference score absolute difference from the worker was 0.
- fused_opensdi measured a maximum 1.91 GiB allocated during isolated forwards. Reference score absolute difference from the worker was 0.
- fused_sofake measured a maximum 1.91 GiB allocated during isolated forwards. Reference score absolute difference from the worker was 0.

### Byte and metadata checks

Re-encoding all 136 derived assignments reproduced their saved bytes. Every matched JPEG in each size condition shared one quantization-table set and 4:2:0 sampling. Every 1024 PNG edit retained exactly the native edit's decoded RGB. Among 17 comparable edit pairs, the maximum absolute change in the fitted review margin after PNG re-encoding and EXIF removal was 0. This observation applies to the measured margin and these files. [Control verification](research/phase5b1/v1/control-verification.json)
