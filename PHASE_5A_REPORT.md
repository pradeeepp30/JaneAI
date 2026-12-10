# JANE AI Phase 5A scientific baseline

## Executive result

The frozen system was substantially better at its original whole-image origin task than at detecting several types of local edits in these development probes. The fitted integrity assessment flagged 2 of 10 edits in the fresh 16-input edit experiment, both GPT-Image-1 outputs. It missed both examples from each of AutoSplice, CASIA, CocoGlide and the IMD mirror. All six controls were below the review threshold. Separately, the earlier, larger GPT-Image-1 audit gives a less optimistic result for that editor: the same frozen stack flagged 11 of 20 previously examined outputs. These groups overlap and must not be added together.

The work supports a Phase 5B development study. The Phase 5C population benchmark remains unopened and unprovisioned. A claim of competitive accuracy, generalization to current editing tools or forensic authenticity would exceed this evidence.

## Execution and scientific status

| Stage | Delivered and verified | Boundary |
|---|---|---|
| 5A.1 Method | Research questions RQ1–10, separated tasks, primary endpoints, versioned protocol, source review, hashes of the actual models' configuration files and runtime code. | Targeted review. Some publisher training details, source-image rights, compute costs and community checkpoint provenance remain unknown. |
| 5A.2 Governance | Six historical manifests audited. 629 records, 623 unique file digests, six exact cross-partition matches and 33 perceptual candidate pairs. The audit exports both sides of each match. The exploratory face partition retained 50 development and 12 validation records after family quarantine. | Historic split names belong to different studies. The audit does not imply leakage in every original study. The internal split contains previously consumed examples. No verified final holdout family. |
| 5A.3 Engine | Offline serial worker, task and model selection, per-sample atomic persistence, status, per-detector metadata, restart checks, integrity verification, bounded output admission, paired analysis and exports. Experiment IDs cover launch configuration, source hashes, environment and manifests. | Local single-process runner. Use a separate configuration or folder for an independent execution. Archive replay is identified separately from fresh inference. |
| 5A.4 Baselines | 28 research inputs and 92 genuine worker runs. Eight distinct classifiers across origin and face experiments. Default fitted Deep Scan, TruFor, CAT-Net, DetectiveSAM and both FUSED releases evaluated through applicable paths. Separate Community Forensics whole-frame experiment, eight forwards. Frozen image/face stack replay on 423 rows. Frozen edit-review replay on 202 consumed evaluation rows. | Main pilot has only two observations per available class and stratum. The SHA-selected sample contains 16 entries with unknown family IDs. Personal ViT, Swin and DeiT weights unavailable. |
| 5A.5 Robustness and cost | Eight transformations of each of eight origin images, paired mask-preserving diagnostics on two CASIA images, eight standalone CPU/GPU localizer calls, tile/full-frame comparison, worker latency and allocator measurements. | Same laptop and previously examined inputs. Process RSS at sample boundaries misses transient peaks. No independent cloud timing. |
| 5A.6 Analysis | Task- and cohort-specific confusion data, ROC/PR, calibrated-face reliability bins, risk/coverage diagnostics, paired source-family bootstrap, conditional coverage, spatial CSV, errors, timings, resource figure and dashboard. | Small or unresolved subgroups have descriptive results only. Uncalibrated raw responses never enter probability reliability plots. |
| 5A.7 Verification | Full offline regression suite, build, independent TypeScript validation, dependency check, live production proxy, upload and Grad-CAM, plus benchmark resume and replay checks. | Open research limitations are listed below. |

## Main measurements

| Decision on original inputs | Result |
|---|---|
| Origin | B-Free 8/8 correct, DDA 8/8, Community Forensics 6/8. The independent origin assessment classified seven correctly and abstained once. The final Quick Scan verdict returned Uncertain on every image under the existing preliminary-review policy. |
| Facial manipulation | Each GenD branch classified 3/4 correctly. SigLIP v1 classified 0/4, ViT v2 and ashish-001 each classified 1/4. Facial assessment abstained on all four. |
| Partial edits | On ten edits and six controls, TruFor flagged two edits, DetectiveSAM one, FUSED OpenSDID one and FUSED So-Fake two using their existing standalone operating points. Each raised zero flags on these six controls. The worker's fitted integrity policy flagged two. A specialist score and its thresholded review flag are distinct from an editing probability. |
| Previously measured combined scores | On previously consumed evaluation partitions, 110/114 synthesis examples, 84/90 face frames and 31/32 viral examples classified correctly at 0.5. Same-input paired results and full denominators are exported. The archival cut excludes later production abstention gates. |
| Pixel localization | Re-evaluated 96 archived TruFor/CAT-Net sample requests and 30 compatible binary intersections. The Phase 3 image-level findings remain 5/30 edits flagged, 0/18 controls flagged and 0/6 GPT edits flagged for TruFor. CAT-Net had 18 unsupported non-JPEGs. For six AutoSplice masks, mean IoU was 0.448 for CAT-Net, 0.206 for TruFor and 0.156 for their intersection. |
| Credentials | The existing signed-fixture tests exercised SDK signature, binding, trust, missing and unsupported states. These are protocol fixtures with specified outcomes, outside classifier metrics. |
| Uncertainty | Combined minus GenD PE on 45 recorded source groups gave an exploratory mean accuracy difference +3.33 percentage points, with a 95% family-bootstrap interval spanning −1.11 to +7.78. No superiority conclusion. |

The user-facing verdict, the task-specific dimension and the raw model output are three different endpoints. A detector can correctly rank a generated image while the review policy abstains. Across the 28 original worker runs, 154 detector records were completed, 30 were not applicable and eight were skipped. No original worker job failed. The full experiment emits status and denominator information per model and cohort.

## Hardware and efficiency

HP Victus, Intel Core i5-12450H, NVIDIA RTX 3050 Laptop GPU (4096 MiB), Windows, 16,831,897,600 bytes of system RAM. The worker retained the existing Python 3.12.1 and PyTorch 2.2.2+cu121 environment. The 92 measured worker calls took 656.26 seconds in aggregate, or 0.140 calls/s for this workload mix. Origin runs (72, including transforms) had median 2.365 s and p95 5.384 s. Default deep edit runs (16) had median 15.710 s and p95 64.884 s. The four face runs had median 4.138 s; their tail is too sparsely sampled for a reliable service estimate. Peak recorded CUDA allocation was 2,048,836,096 bytes and peak reservation 2,294,284,288 bytes. Largest observed end-of-call process RSS was 7,720,685,568 bytes.

On the same edited CASIA fixture TruFor took 0.298 s on CUDA and 2.165 s on CPU, CAT-Net 0.622 s and 1.043 s respectively. The six-window TruFor GPU run took 0.445 s. On the larger IMD fixture CAT-Net's tiled/full GPU calls took 1.415/0.831 s; the mean absolute map difference was 0.0321 and the maximum was 0.5789. Initialization and machine state affect single timings. Original Phase 3 measurements remain in their original paths.

## Verification and reproduction

- The 132 pre-existing tests passed before final integration. The expanded suite passed with 141 tests, including genuine classifier and localizer regression cases. Warnings concerned existing dependencies and model APIs.
- Next.js production build, independent TypeScript validation and pip check succeeded. A fresh loopback API and production proxy served the 28-image experiment summary. The existing upload integration submitted one real job and rendered its Grad-CAM result. It used an isolated temporary case database.
- A four-image auxiliary Quick Scan run was submitted twice with identical settings. The second invocation resolved the same experiment ID and skipped all four stored calls. A selected-model run exercised the CLI selection path.
- Historical score replay checked profile hashes and numerical agreement without refitting. No production thresholds, checkpoints, fitting scripts or model logic were changed for this investigation.

[Protocol](research/EXPERIMENT_PROTOCOL.md) · [Literature](research/LITERATURE_REVIEW.md) · [Datasets and licensing](research/DATASET_REGISTRY.md) · [Baseline tables and reproduction commands](research/BASELINE_EVALUATION.md) · [Errors](research/ERROR_ANALYSIS.md) · [Phase 5B plan](research/PHASE_5B_RESEARCH_PLAN.md).

The local workspace retains per-image JSON files, metrics.csv, paired.csv, curves.json, runtime.csv, cost-accuracy.png, risk-coverage.csv and paired-transforms.csv in results/phase5a/4bd45bb1a59a71d9212e9d27ad75fd1cf0a2266a37e028c83d816befa364b434. Parent-directory exports retain historical-leakage.json, internal-face-splits.json, legacy-frozen-metrics.csv, paired-families.json, archival-calibration.json, archival-edit-metrics.csv, archival-edit-review.csv, spatial.csv, localizer-devices.json and localizer-reference.json. Original media and licensed weights are excluded from Git.

## Research risks and readiness

Source families are unresolved for several mirrors and the origin sample. Source-level detector training overlap cannot be ruled out. Previously selected editing policies have already seen these development domains. GPT audit input photos can themselves be synthetic, and the local GPT edits lack pixel masks. Current ChatGPT, Gemini, artist-specific Photoshop edits, clothes replacement and skin retouching on genuine camera originals have no representative independent evaluation here. Six repeated hashes across historical partition names make reuse particularly unsuitable for a final test. Images without positive and negative labels in the same cohort have undefined ranking metrics. Hardware measurements describe a single machine.

Proceed with the ranked Phase 5B experiments once their acquisition terms, paired originals, benign controls and calibration families are documented. Preserve untouched Phase 5C sources and predeclare the operating point before final evaluation.
