# Advanced local-edit candidates (GPU study)

The user identified ChatGPT/OpenAI as the editing tool. Four advanced released
checkpoints were investigated: DetectiveSAM baseline and newer-editor release
(ICLR 2026), and FUSED OpenSDID and So-Fake variants (2026 preprint).
Primary repositories: https://github.com/Gertlek/DetectiveSAM and
https://github.com/AntonNuzhdin/FUSED . DiffusionPrint was also inspected, but its
official repository still says pretrained weights will be released shortly;
it could not be evaluated. FakeShield's large VLM and ForMa's custom CUDA scan
requirements do not make them straightforward verified drop-ins on this Windows
4 GB GPU. No performance claims are assigned to untested candidates.

Both DetectiveSAM releases were actually evaluated on the frozen 394-image local
probe. Their mask heads have no dedicated image classifier. At calibration-real
95th-percentile domain cutoffs, baseline top-1% mask mean flagged 12/60 GLIDE edits
with 4/122 real false alarms; newer-editor top-1% flagged 7/60 with 1/122 false
alarms. Fitting a nonnegative stack with TruFor yielded only 13/60 flags with
1/122 real alarms, a negligible improvement over 12/60. These candidates were not
promoted merely for being newer. Their native map parity was exact (262,144
pixels, maximum absolute difference 0) with identical pixel-only perturbations.
Native aliases seed noise with filenames/reference paths; JANE AI instead hashes
resized RGB pixels so renaming an upload cannot affect its prediction.

A publisher-released GPT-Image-1 audit subset adds 40 edited outputs with a fixed
20/20 fit/test split, seed 2030, excluding generation tasks and low-quality/QC-DROP
cases. Its source images may be synthetic, so **none are labeled genuine**. The
stratified audit is not representative of current ChatGPT editing. Dataset
revision, instructions, selected IDs, exact bytes and SHA256 are recorded in
`data/openai_edit_probe/manifest.csv`. The genuine controls remain the existing
source-disjoint face, viral and CocoGlide images. OpenAI outputs are never sent
to an API. Source: https://huggingface.co/datasets/UCSC-VLAA/GPT-Image-Edit-1.5M .

FUSED uses its native class head and actual forgery mask, with pinned task weights
and a separately pinned CLIP ConvNeXt-XXL semantic backbone. Tensor-only loading
requires every task parameter; only four explicitly observed obsolete release
tensors can be unused. Every live semantic parameter loads strictly. For the
4 GB GPU, conv/linear weights are FP16, normalization is float32, TF32 is disabled;
So-Fake uses channels-last storage. These local protocols require their own
measurement, not the paper's accuracy. Full model inputs remain 512x512, with the
native resize and normalization. Main synthesis/face stack remains independent.

Commands: `python scripts/install_detectivesam.py`, `python scripts/install_fused.py`,
`python scripts/prepare_openai_edit_probe.py`, `python scripts/benchmark_advanced_edits.py`,
`python scripts/benchmark_openai_probe.py
python scripts/benchmark_fused.py`. The OpenAI TruFor/DetectiveSAM pass is recorded
in `results/advanced_edits/openai_initial.csv`; final candidate scores and fitting
parameters go to `results/fused_evaluation/`. A local evidence stack fits only
calibration labels with fixed L2 and nonnegative coefficients, then fixes its
cutoff from genuine calibration controls. Test labels enter reporting only.

# Detector selection for JANE AI

## Whole-image + face correction

The face-only ensemble failed the separate whole-image synthesis probe. Two further
official models were therefore implemented and run on CUDA: [DDA, NeurIPS 2025](https://github.com/roy-ch/Dual-Data-Alignment)
and [B-Free, CVPR 2025](https://github.com/grip-unina/B-Free). Their native-resolution
transforms are preserved. DDA uses a 336 px center crop; B-Free averages five 504 px
patch views. DDA LoRA is merged algebraically and every tensor is loaded strictly.
B-Free reproduced all four released reference-image logits within 0.000007.

On the previously examined 114-image synthetic probe, DDA classified 106 correctly
and B-Free classified 102 correctly, against 58 for the old face-only ensemble.
These are development diagnostics on two generators, not fresh universal validation.

The mixed-task experiment additionally uses the B-Free viral image publisher's source
IDs, which group different web versions of one story. Fitting and test stories stay
separate; downloads require exact publisher MD5 matches. Of 100 selected links, 83
verified images remain: 51 fitting images from 20 stories, 32 test images from 14
other stories. No changed/dead URL is silently relabeled or replaced.

`scripts/benchmark_combined.py` records whole-image detector scores alongside actual
face-region scores. Absent faces are recorded as absent, not as fabricated face-model
outputs. A nonnegative logistic stack learns how to combine evidence from both tasks,
with source/domain balancing and fixed regularization. Its parameters are frozen
before test-label metrics. The app's combined pipeline mirrors those preprocessing
and aggregation rules. B-Free is restricted to nonprofit informational/research use;
DDA uses Apache-2.0. Full notices accompany both adapters.

Selection is based on benchmark protocol, released weights, and measured behavior.
A publication date or an isolated accuracy claim is not a ranking. Face manipulation,
fully generated images, and temporal video detection are different tasks.

## Primary evidence checked

- [GenD paper, Tables 2 and 4](https://arxiv.org/html/2508.06248v2): compares older
  methods including SBI, FTCN, LSDA and LAA-Net with foundation-model detectors.
  Its reproduced 14-dataset comparison favors the GenD family over Effort and
  Forensics Adapter on average. Individual datasets have different winners. The
  paper's video-level protocol and RetinaFace alignment are different from JANE AI's
  image-level MTCNN experiment; published numbers are not app accuracy.
- [DeepfakeBench](https://github.com/SCLBD/DeepfakeBench): standardized detectors,
  preprocessing, and evaluation; useful for checking comparability across years.
- [Community Forensics, CVPR 2025](https://github.com/JeongsooP/Community-Forensics):
  evaluates general image synthesis and compares against older CNN and universal
  CLIP detectors, rather than assuming that a face detector solves general synthesis.
- [Effort official release](https://github.com/YZY-stack/Effort-AIGI-Detection):
  face and general-image checkpoints are different. The official FF++ checkpoint
  download returned a Google Drive quota-exceeded page in this session. No result
  is attributed to an unavailable checkpoint.
- [Forensics Adapter official release](https://github.com/OUC-VAS/ForensicsAdapter):
  strong face-forgery candidate; CC-BY-NC-4.0 research-only license and a custom
  architecture. Researched, not run or represented as part of the ensemble.
- [GenD DINOv3 release](https://huggingface.co/yermandy/GenD_DINOv3_L): researched,
  not run. Its declared transformers 4.56.2 architecture is outside the existing
  4.51.3 runtime. No benchmark score is invented for it.

## Candidates actually run

| Candidate | Reason | Official checkpoint |
| --- | --- | --- |
| GenD CLIP-L/14 | Strong face-forgery cross-dataset baseline | `yermandy/GenD_CLIP_L_14` |
| GenD PE-L/14 | Different encoder; complementary errors must be measured | `yermandy/GenD_PE_L` |
| Community Forensics ViT-S/16, 384 px | Different architecture and general-synthesis training | `OwensLab/commfor-model-384` |
| Existing ViT-v2 | Retained as a measured baseline, with no SOTA claim | `prithivMLmods/Deep-Fake-Detector-v2-Model` |

Every checkpoint revision is pinned in `config/models.yaml`. Full tensor-key loading
is strict. Adapters use safetensors and locally reviewed architecture code, preserve
the author's transform, and resolve class meanings from model config plus YAML.

## Local experiment

`scripts/prepare_candidate_benchmark.py` excludes every source-prefix group and exact
image hash from the previous study. It then makes a deterministic grouped fitting /
test split. Four input conditions are fixed before inference: original, JPEG quality
50, maximum side 128 px, and the combination. Corruption happens before detection.
Only complete single-face, paired groups are compared across all conditions; all
exclusions are recorded. This is a community-data experiment, not an official
Celeb-DF protocol, and identity independence or detector training overlap is unknown.

`scripts/benchmark_candidates.py` requires CUDA and records the hardware, actual
model device, float32 policy, latency, peak allocated VRAM, labels, per-image scores,
and checkpoint fingerprints. Five fitting folds keep source groups together.
Nonnegative probability calibration and nonnegative fusion weights are fitted on
those groups only. The fixed objective penalizes mean and worst-condition log loss.
Weights are frozen before test-label metrics are calculated. No coefficient is
forced positive simply to make the system look like a larger ensemble.

`scripts/evaluate_external.py` is a separate, unfitted whole-image domain-shift probe
on two fixed shards of the official Community Forensics evaluation release. It uses
real and generated examples from Firefly Image 3 and Midjourney v6.1. This small probe
is neither the full benchmark nor JANE AI's face-crop protocol. Its labels never enter
the weights. The Deepfake-Eval-2024 release was also checked but requires manually
approved access, so no results are claimed for it.

Measured outputs live under `results/gpu_candidates/` and `results/external_probe/`.
No finite test establishes perfect detection or universal robustness. Classifier
errors, quality-scope review, and actual automatic coverage must be distinguished.
## Advanced measured outcome

Final policy: generic stack plus a separately thresholded FUSED So-Fake specialist.
The stack alone flagged 6/20 OpenAI and 22/60 GLIDE examples with 4/122 genuine
review flags; the So-Fake specialist alone flagged 11/20 OpenAI and 0/60 GLIDE
with 3/122 genuine flags. Their union flagged 11/20 OpenAI and 22/60 GLIDE, with
5/122 genuine flags. The union was chosen after comparing development results;
it is not a fresh blind test. Both cutoffs come solely from genuine calibration
images. No claim of current ChatGPT clothes/skin accuracy is supported.

Generic coefficients: TruFor 0, DetectiveSAM top-1% .2163417193, FUSED OpenSDID
.0636724483, FUSED So-Fake .1483365819; intercept -.1170894876. Stack cutoff
.7917664148; specialist cutoff .9999829531. Final review strength is the sigmoid
of the maximum branch logit margin. The value is not a calibrated probability.
Strong local evidence revises a previously likely-real assessment to uncertain;
an already likely-fake synthesis verdict stays likely fake when local evidence
agrees. Failed local models produce incomplete-evidence review, retaining genuine
outputs from the other models. Models and map selectors expose each actual model.

Raw predictions, inference fingerprint, all candidate metrics, measured GPU peak,
and fitted artifact: results/fused_evaluation/. The prior local-check comparisons
are 0/20 OpenAI, 12/60 GLIDE and 1/122 genuine review flags. Peak allocated FUSED
memory was 1.90849 GiB in the measured standalone GPU inference pass. Numbers are
local measurements, not copied paper metrics. Partial-edit live behavior and
remaining misses are recorded separately as branch-coverage examples.

# Local edits of genuine photos: TruFor probe

The synthesis/face stack misses some partial edits because its tasks differ from
local manipulation localization. We tested the official CVPR 2023 TruFor release
against its public CocoGlide GLIDE-inpainting pairs, plus existing genuine face
and viral web controls. Primary source: https://github.com/grip-unina/TruFor .
The pinned adapter and exact release provenance are in `src/models/_trufor/README.md`
and `config/model_configs/trufor.json`; see the nonprofit license notices.

394 actual CUDA inferences: 60 calibration pairs + 60 test pairs, 68/45 genuine
calibration/test face images, and 24/17 genuine calibration/test viral images.
Per-source grouping and seed 2029 prevent paired original/edited leakage.
An independent review cutoff uses only calibration-real scores: maximum of 0.5
and the per-domain 95th higher quantile, strict greater-than. Float32, TF32 off,
max side 1024, native /256 normalization; peak allocated GPU memory 1.590 GiB.

Frozen cutoff 0.8234754801 flags 12/60 held-out inpaintings and 1/122 held-out real
images (1 CocoGlide, 0 face/viral). Image ROC-AUC .8133, mean per-edited-image
pixel ROC-AUC .8967. **48 edited images are missed.** This probe cannot support a
universal accuracy claim or validate skin retouching/clothes changes. Detector
training overlap is unknown; no user-provided edited example was available.

The app shows its manipulation/reliability maps separately and flags possible
local editing for review, retaining the synthesis/face probability unchanged.
The model cannot identify whether AI or conventional editing produced a trace.
Full raw scores/manifest/report: `results/local_edits/`; reproduction commands and
limitations are in README. The live detected/missed example check is selected for
branch coverage only and must not be described as an independent accuracy test.


Native FUSED forward-class check under the evaluated FP16 protocol: class score
matched exactly; maximum mask probability difference was 0.000228912 over 262,144
pixels (below one 8-bit map display step). The semantic weights were strictly
loaded once and shared with the native constructor to avoid a duplicate download.
See results/fused_evaluation/native_parity.json. This is numerical adapter
verification, not a reproduction of the paper's accuracy.
