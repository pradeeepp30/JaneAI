<img src="assets/icon.svg" width="64" height="64" alt="">

# JANE AI

Local image authenticity and digital forensics investigation workstation.
See [platform architecture and operating limits](PLATFORM.md) for scan modes,
evidence retention, case archives, and device configuration.

## Hybrid image authenticity and manipulation

The **Multi-stream evidence** panel compares the existing whole-image synthesis
scores with TruFor and, for native JPEGs, CAT-Net v2. It displays absolute-scale
maps, bounding boxes in oriented image coordinates, top-four patch means on an
8 × 8 grid, maximum pixel response, connected area, and spatial agreement
when both models returned maps. TruFor's map is weighted by its pixel reliability.
The map's 0.5 region display level is a feature definition. Image verdicts use a
separately fitted cutoff. EXIF and trusted C2PA source declarations are tracked
independently, and a missing validated SRM model is reported explicitly.

To enable CAT-Net v2 evidence on a new machine, install the optional JPEG reader
and the checkpoint.

```powershell
python -m pip install -r requirements-catnet.txt
python scripts/install_catnet.py
```

CAT-Net uses original JPEG quantized coefficients and RGB pixels before
orientation correction. It blends block-aligned native tiles and restores
display orientation at the end. The checkpoint is about 916 MB before
conversion and remains local. PNG and WebP have no native JPEG coefficients.

The multi-stream verdict stays **Inconclusive** unless a matching
`config/multistream.json` is present. To fit a candidate, prepare JSONL with
`source_group`, `sha256`, `split` (`fit`, `validation`, or `test`), `label`,
and `streams` from the API's `multistream_assessment`. Use all four labels shown
by the assessor (Likely authentic, Fully AI-generated, Locally manipulated, and
Mixed manipulation). Keep originals, donors and derivatives in one group.
For optional edit type attribution, add verified `edit_method` labels
(`AI editing` or `Traditional editing`) to the locally manipulated rows. The
separate edit-type model excludes provenance and abstains without a matching
held-out calibration. Select available streams in advance and use an error
target and minimum group count suited to the intended validation protocol.

```powershell
python scripts/fit_multistream.py evidence.jsonl --output candidate.json --streams global trufor catnet agreement --max-validation-error 0.1 --minimum-validation-groups 30
python scripts/evaluate_multistream.py --output results/multistream-development --groups 6
```

The development probe uses controlled mixed splices and a shared JPEG export.
It writes separate fit, validation and test results. Confirm performance on
independent, representative sources before activating a candidate in the
serving configuration.

The image results show the existing synthesis/face verdict, independent local
editing results, a hybrid assessment, and digital forensic measurements. The
TruFor and FUSED maps include an overlay on the uploaded image preview. Digital
forensics includes native-scale 128 px noise and Fourier energy blocks, JPEG
recompression error for JPEG input, and translation-consistent SIFT matches
on a view bounded to 1600 px. EXIF and C2PA appear separately.

Optional image settings enable MVSS-Net and overlapping 512 px TruFor windows
with stride 384 and a 36-window limit. Tiling blends scores into a preview map.
Run `python scripts/install_mvssnet.py` to install the pinned official CASIA
checkpoint and architecture before enabling MVSS-Net. Its file download is
about 588 MB. Check the upstream terms before redistribution.

The hybrid classifier supports likely authentic, fully AI-generated, AI-edited,
traditionally manipulated, and mixed manipulation. It reports inconclusive if
the fitted profile is missing, the detector profile changes, a required score
is missing, or the fitted confidence cutoff is not reached. The app ships
without a five-way profile because the available cohorts lack adequate verified
mixed examples and source-grouped coverage across all five classes. Local
review scores still use the independently fitted validation rules.

To fit a taxonomy once labeled data is available, export image-analysis jobs
using Combined Vote and MVSS-Net, then build a JSONL file with `source_group`,
`split` (fit, validation, or test), `label`, and `result` (API result object).
Group every original, altered image, benign derivative and donor relation
before assigning splits. The fitter rejects cross-split group and exact-hash
collisions. It fits model weights on fit data, learns temperature and an
abstention cutoff on validation data, and measures the frozen policy on test
data. Supply a validation error target suitable for the application.

```powershell
python scripts/fit_hybrid.py grouped-results.jsonl --output config/hybrid.json --max-validation-error 0.1
python scripts/prepare_hybrid_probe.py
python scripts/evaluate_hybrid_probe.py
```

The probe writes per-image scores and cohort metrics to `results/hybrid_probe/`.
Viewer copies from the CASIA, IMD2020 and AutoSplice mirrors omit original IDs
and may be recompressed. They are reserved for test-only probes. The IMD mirror
contains processed inpainting examples. The AutoSplice mirror contains edited
images without matched pristine controls. CocoGlide pairs and the held-out
GPT-Image-1 outputs come from the prior development studies. Benign resize and
recompression controls share groups with their originals. This protocol
measures development performance. For independent comparisons, obtain the
native datasets, audit donor relationships and checkpoint training overlap, and
reserve source groups and edit methods before fitting.

IMDL-BenCo is a useful reference for paired image/mask benchmarks. It stays
outside the serving environment to avoid changing the pinned Windows PyTorch
stack. The local probe accepts CSV manifests with image paths, mask paths,
cohort names, binary labels, source groups and SHA-256 digests.

Image results include **Content Credentials** for JPEG, PNG and WebP uploads.
The bundled C2PA SDK verifies embedded signatures and file binding locally
using the original bytes. Results distinguish a trusted signer, a valid
signature with unconfirmed signer trust, an invalid credential, and missing
credentials. Remote manifest and OCSP fetching are disabled. Recorded actions
and declared software reflect the active signed manifest.

The **Detector scorecard** is under Models. It compares saved benchmark results
within each cohort, including generated images, local edits, and compressed face
edits. After updating the benchmark reports, run `python scripts/build_scorecard.py`
and rebuild the frontend to refresh the displayed snapshot.

## Advanced local-edit models

For ChatGPT/OpenAI-edited photos, stronger released candidates are installed and
benchmarked locally on CUDA: **FUSED So-Fake / OpenSDID** and **DetectiveSAM**.
When `config/advanced_edits.json` is installed, the image pipeline automatically
uses its separately fitted local-edit coefficients. Models with zero coefficients
are excluded. Models screen and result details show the actual local detectors,
raw scores and coefficients. This check is separate from the synthesis/face stack;
its numeric score is never mixed into that stack without a fitted joint model.

Install research checkpoints once (FUSED adds approximately 4 GB of downloads):

```powershell
python scripts/install_fused.py
python scripts/install_detectivesam.py
python scripts/install_trufor.py
npm --prefix frontend run build
node scripts/start.mjs
```

A positive local check changes a previously likely-real result to **Possible local
editing / Uncertain**. An already likely-fake synthesis result stays likely fake
when the local check agrees. Missing required local detectors keep the remaining
actual model results but require review. No fake neutral prediction is inserted.
Only TruFor supplies a reliability map; other models explicitly show its absence.
All maps use an absolute 0?1 scale and are projected back to the input aspect ratio.

The advanced study adds 40 publisher-released GPT-Image-1 edited outputs, with 20
fitting and 20 test examples, alongside the prior genuine controls and GLIDE edits.
Audit inputs may themselves be synthetic and are never assumed genuine. This is
an older-model, selected audit probe, not a claim of accuracy for current ChatGPT
or the user's exact skin/clothes edits. Pretrained training overlap is unknown.
Full raw predictions and the final measured report are in `results/fused_evaluation/`.
See MODEL_RESEARCH.md for candidates rejected after testing and native-map parity.

Reproduce after preparing the existing genuine-control and local-edit study:

```powershell
python scripts/prepare_openai_edit_probe.py
python scripts/benchmark_advanced_edits.py
# results/advanced_edits/openai_initial.csv records the OpenAI TruFor/DetectiveSAM pass
python scripts/benchmark_openai_probe.py
python scripts/benchmark_fused.py
# Inspect the final measured report before replacing an active policy:
Copy-Item results/fused_evaluation/report.json config/advanced_edits.json
```

Fitting uses calibration labels only, fixed L2 and nonnegative coefficients, with
source/domain-balanced loss. Each review-branch cutoff uses calibration-real controls only.
The artifact checks code/preprocessing fingerprints, model metadata and weight
checksums. Label meanings remain in model config + config/models.yaml. Media and
maps stay local in RAM; downloaded public research data remains gitignored.

FUSED's pinned code revision has no root LICENSE and DetectiveSAM's weight card
uses `other` terms. This is the requested local research integration; resolve
rights before broader distribution or commercial packaging. See THIRD_PARTY_NOTICES.md.

### Measured advanced result (development study)

At the installed cutoffs, the old local check flagged **0/20 GPT-Image-1 edits**
and **12/60 GLIDE edits**. The new policy flagged **11/20** and **22/60**,
respectively. Genuine-control review flags increased from **1/122 to 5/122**.
Those flags request review; they are not proof that a genuine photo is fake.
Nine OpenAI edits and 38 GLIDE edits remain missed. Source audit inputs are not
counted as real controls, and the policy was selected during candidate comparison:
this is a development result, **not a new blind accuracy test**.

The generic local stack has positive logit coefficients DetectiveSAM 0.216342,
FUSED OpenSDID 0.063672, FUSED So-Fake 0.148337, intercept -0.117089. TruFor's
coefficient is zero after fitting; its independent maps remain available. General
stack cutoff is 0.791766. The So-Fake specialist has its own calibration-real
cutoff 0.9999829531 so its OpenAI-edit signal is not diluted by other tasks.
Either branch can request review. Each cutoff uses the per-domain 95th higher
quantile of genuine calibration controls, with a 0.5 floor. The union may flag
more genuine photos than either branch alone.

Displayed **review strength** is `sigmoid(max(logit(branch score)-logit(branch cutoff)))`,
with decision boundary 0.5. It is a normalized review margin, not a probability
of AI use. JSON exposes both raw branch scores/cutoffs and logit contributions.
The existing synthesis/face probability remains unchanged. On this RTX 3050,
standalone FUSED peak allocation was about 1.91 GiB. Live verification includes a
partial edit with synthesis/face score 0.213 and weak TruFor signal 0.145 that now
requires review; a genuine control stayed likely real. These selected examples
verify behavior, not accuracy. Cold loading took about 48 seconds in the live
check; subsequent verified images took roughly 4?12 seconds on this machine.

## Partially edited real photos

Whole-image synthesis and face-swap classifiers can return **Likely real** for a
photo with AI-replaced clothes/background or retouched skin. Their score is not
an authenticity certificate. Still images now also receive an independent
[TruFor local manipulation check](https://github.com/grip-unina/TruFor).
It exposes actual manipulation and reliability maps on a fixed 0–1 grayscale
scale. A strong signal changes the overall assessment to **Uncertain / possible
local editing**, requiring source review. It never changes the fitted ensemble
probability, and cannot establish which editing tool was used. Negative evidence
does **not** rule out editing. Videos explicitly show this check as not run.

Measured on the RTX 3050 GPU using float32 with TF32 disabled: 60 source-disjoint
CocoGlide original/inpainted test pairs, plus 45 genuine face images and 17 genuine
viral images. The threshold **0.8234754801** was selected only from 152 calibration
real images (60 CocoGlide, 68 faces, 24 viral), using the highest domain's 95th
percentile and a strict `score > threshold` rule. At that conservative threshold:

| Held-out cohort | Result |
| --- | --- |
| GLIDE-inpainted images | 12/60 flagged; 48 missed |
| Original CocoGlide images | 1/60 falsely flagged |
| Genuine face / viral controls | 0/45 and 0/17 falsely flagged |
| CocoGlide ranking ROC-AUC | 0.8133 |
| Mean per-edited-image pixel ROC-AUC | 0.8967 |

This adds limited, useful evidence; **it does not solve subtle retouch detection**.
No dedicated clothes/background-replacement or pimple-removal cohort was tested.
Public pretrained training overlap is unknown, source labels are not independently
audited, face/viral controls reuse development test sources, and web versions can
be correlated. Resizing/recompression can erase forensic traces. The model works on
the whole image, bounded to 1024 pixels on the longer side; tiny/extremely narrow
inputs are explicitly unavailable. The first local check caches CPU weights and
offloads after inference. Uploads and returned maps remain local and in memory.
Missing weights or a stale profile produce a visible error and require review.

Install once, rebuild, and launch:

```powershell
python scripts/install_trufor.py
npm --prefix frontend run build
node scripts/start.mjs
```

TruFor is **informational/nonprofit use only**, not a permissive commercial model.
See `third_party/TruFor_LICENSE.txt` and `third_party/TruFor_CMX_LICENSE.txt`.
The architecture is vendored at a pinned revision; the official release MD5 is
checked, restricted-unpickled once, then converted to strictly loaded safetensors.
Label interpretation is from the installed config plus `local_edits` labels in
`config/models.yaml`. The evaluated review artifact is `config/local_edits.json`.
Its hash, model revision, weight checksum and mapping must agree.

Reproduce after preparing the existing face/viral benchmarks documented below:

```powershell
python scripts/prepare_local_edit_benchmark.py
python scripts/benchmark_local_edits.py
# Inspect results/local_edits/report.json before installing a new policy:
Copy-Item results/local_edits/report.json config/local_edits.json
python scripts/check_local_edits.py
```

The benchmark writes its source-disjoint manifest, every raw score, and metrics
under `results/local_edits/`. Seed 2029 fixes pair selection; each source's original,
edit and mask stay in one partition. The live check selects one detected and one
missed public edit to exercise both branches; these selected examples are plumbing
checks, not another accuracy estimate. JSON exports include the maps and full
provenance; CSV includes local-check status, score, threshold and review flag.

## Original file and metadata inspection

Image results now include expandable **File properties** in Overview and Details:
original filename, exact bytes/SHA-256, actual format and MIME, extension mismatch,
stored dimensions, color/channels/transparency, frame count, JPEG sampling/table
statistics, and selected EXIF camera/lens/software/exposure/date fields. Inspection
runs before resizing or RGB conversion. Relevant PNG text and JPEG XMP are inspected
for tool-name mentions and AI-source wording. All findings are editable, unverified
clues; the fitted model score and verdict do not gain confidence from them.

Missing metadata does not establish AI generation; camera tags do not establish
authenticity. A C2PA marker is reported as **not validated**, without a signature or
asset-binding claim. See the [C2PA guidance](https://spec.c2pa.org/specifications/specifications/2.4/guidance/Guidance.html).
GPS coordinates, device serial fields, raw binary metadata and raw XMP are omitted.
Text is bounded and rendered as text. Metadata stays in the existing local session
and appears in JSON exports; CSV includes basic properties and findings.

No new accuracy figure is claimed for these clues: using names or unsigned metadata
as prediction features would need separate fitting and source-disjoint validation.
`python scripts/check_properties.py --image path/to/photo.jpg` verifies actual GPU
score invariance under renaming and spoofed PNG declarations with unchanged pixels.

## Whole-image and face ensemble (current)

JANE AI now runs **DDA + B-Free on the whole image**, and **GenD PE + GenD CLIP on
detected faces**. The previous face-only default missed fully generated images.
Images without faces now retain a genuine whole-image synthesis check. Detectors
keep their own input scope; a face-trained model is not substituted for a whole-image
detector. The experimental default uses the fitted JSON stack in `config/combined.json`.

The four positive coefficients are learned with source/domain-balanced, nonnegative
logistic fitting on **187 images from 88 fitting groups**. Missing faces are absent
features with a presence indicator; no face prediction is invented. Parameters are
frozen before test metrics. This differs from a weighted probability mean: the UI
shows actual stack coefficients, and JSON/CSV expose logit contributions.

| Test cohort | Correct / total | ROC-AUC | Scope of evidence |
| --- | ---: | ---: | --- |
| Face manipulation | 84/90 (93.33%) | 0.9709 | Existing 45-group development test, reused |
| Generated-image probe | 110/114 (96.49%) | 0.9929 | Existing two-generator development probe, reused |
| Viral web images | 31/32 (96.88%) | 1.0000 | 14 source stories excluded from fitting; correlated web versions |

These are forced decisions at 0.5, including all errors. The small cohorts do not
establish universal or production accuracy. Published labels, identity independence,
and overlap with detector training data are not independently audited. The old
face-only ensemble classified only 58/114 generated-probe images correctly; changing
the scope of analysis addresses that measured failure. No test threshold is tuned.

DDA's official checkpoint is revision-pinned; its rank-8 LoRA is algebraically merged
and every tensor must load strictly. B-Free's official archive checksum is verified,
then converted to safetensors. Its four published demo logits reproduce within
0.000007 on this machine. Identical small-image patch views share one forward pass.
Models run sequentially on CUDA and offload cached weights to host RAM.

**B-Free is restricted to informational and nonprofit use.** This default is for
the requested local research/project use, not a permissive commercial deployment.
See `third_party/BFree_LICENSE.txt` and `THIRD_PARTY_NOTICES.md`. DDA is Apache-2.0.

After installing the Python/CUDA requirements, install the research weights once:

```powershell
python scripts/install_research_models.py
npm --prefix frontend run build
node scripts/start.mjs
```

Whole-image DDA Grad-CAM and rollout are mapped to the actual central 336 px crop;
pixels outside it remain untouched. B-Free's five-view spatial explanation is not
implemented, so the UI selects DDA for whole-image explanations. Face explanations
continue to use the selected GenD detector. Videos, near-boundary scores, missing
required models, almost-uniform images, small inputs/faces, and JPEG compression
beyond the observed fitting bound require review.

Reproduce the mixed-task experiment after running the preceding
`scripts/benchmark_candidates.py` face experiment:

```powershell
python scripts/prepare_viral_benchmark.py
python scripts/evaluate_external.py --prepare-only
python scripts/benchmark_combined.py
python scripts/profile_combined_inputs.py
python scripts/report_combined.py
```

Viral downloads require exact publisher MD5 matches and source-story splits. Dead
or changed links are excluded without replacement. Results are retained under
`results/combined_evaluation/`. Evaluation does not automatically install its output.

Live verification after startup: `python scripts/check_combined.py` checks a real
and fake viral test image against the recorded GPU scores.
`python scripts/check_api.py --image path/to/portrait.jpg` verifies image scores,
DDA Grad-CAM, video aggregation, upload validation and cleanup through the API.

## GPU-tested face-only ensemble (previous default)

The current experimental ensemble uses the official **GenD PE-L/14** and
**GenD CLIP-L/14** checkpoints. Selection was based on cross-dataset evidence,
available official weights, and actual tests, not publication date. See
[MODEL_RESEARCH.md](MODEL_RESEARCH.md) for sources, candidates, and unavailable models.

The new experiment excludes every source-prefix group and exact image hash from the
initial study below. From 232 selected images, three paired groups were removed after
five failed image-condition face checks. The final comparison uses **136 fitting
images / 68 groups** and **90 test images / 45 separate groups**, balanced real/fake.
Each source is evaluated as original, JPEG quality 50, maximum side 128 px, and both
degradations together. Variants stay in their source's split; 360 test observations
are still only 90 distinct source images.

Four candidates were actually run on an **RTX 3050 Laptop GPU, 4 GB**, using
`torch 2.2.2+cu121`, float32, batches of two, and no TF32/autocast. Per-model CUDA
device, latency, peak allocation, labels, revisions, and all 3,616 predictions are
recorded under `results/gpu_candidates/`. Models are cached in host RAM and moved
onto the GPU one at a time, including explanations.

Nonnegative Platt calibration uses five source-group folds. The fixed weight objective
penalizes average and worst-condition fitting log loss. It was frozen before test
metrics were inspected. **PE weight: 0.5206433519; CLIP weight: 0.4793566481.**
Community Forensics and the old ViT earned zero weight on this face task and remain
optional. These weights apply to calibrated probabilities, not raw scores.

| Held-out condition | Previous ensemble accuracy | New ensemble accuracy | New ROC-AUC |
| --- | ---: | ---: | ---: |
| Original | 83/90 (92.22%) | 83/90 (92.22%) | 0.9788 |
| JPEG 50 | 73/90 (81.11%) | 76/90 (84.44%) | 0.9348 |
| 128 px | 79/90 (87.78%) | 80/90 (88.89%) | 0.9417 |
| 128 px + JPEG 50 | 67/90 (74.44%) | 73/90 (81.11%) | 0.8509 |

These are forced binary decisions, including errors. They are not percentages after
discarding difficult inputs. The conservative review policy remains separate:
87/90 original cases are automatic (81 correct), and every tested degraded case
requires review. The matching input profile uses unmodified fitting images only:
minimum face side 154 px and maximum mean JPEG quantization 7.2421875. Fitting on
some corruptions does not validate arbitrary compression, crops, screenshots, or
generators. A different model can be better on an individual condition; e.g. PE alone
has stronger JPEG-only AUC/log loss than this compromise ensemble.

This is still community-labeled, face-only data with unknown identity independence
and detector training overlap. The improvements do not establish statistical
significance or production robustness. Full-image fallback and unvalidated videos
remain review-only. A separate whole-image probe on the official Community Forensics
evaluation data is saved to `results/external_probe/`; it never influences weights.

The external 114-image probe exposes a major domain limit: the face-fitted ensemble
achieves only **58/114 (50.88%)** forced accuracy and **0.7356 AUC** on those whole
images. Community Forensics achieves **0.9557 AUC**, but only **76/114 (66.67%)**
accuracy at its unmodified 0.5 threshold. Its threshold is not tuned on this test.
These failures are retained; the face ensemble is not presented as a robust general
synthetic-image detector. The sample covers only Firefly Image 3 and Midjourney v6.1.

Install the NVIDIA runtime after the standard dependencies:

```powershell
python -m pip install -r requirements-api.txt
python -m pip install -r requirements-cuda.txt
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
node scripts/start.mjs
```

The production frontend must already be built (`npm --prefix frontend run build`).
No CUDA toolkit, API key, cloud GPU, or account token is required for these models.
The evaluation script fails explicitly if CUDA is unavailable.

Reproduce the locked experiment (about 939 MB of source parquet files plus models):

```powershell
python scripts/prepare_candidate_benchmark.py
python scripts/benchmark_candidates.py
python scripts/evaluate_external.py
python scripts/report_candidates.py
```

The previous artifact is preserved in `config/archive/initial_ensemble.json` for a
fixed comparison. Evaluation writes candidate artifacts under `results/` and does
not automatically replace the running app's configuration. Checkpoint downloads
are pinned; raw media, caches and prediction tables remain local and gitignored.

## Initial study and production startup (archived comparison)

JANE AI now uses a restrained monochrome interface with an input panel, results table,
processing log, and explicit review reasons. The default Next.js fusion method loads
the versioned artifact in `config/ensemble.json` when its model and preprocessing
fingerprints match the current configuration. If the artifact is missing or invalid,
the API does not advertise fitted fusion. Manual equal and configured weighted means
remain available and are labeled uncalibrated.

The initial artifact was **experimental**, fitted from public, community-provided data:

- Dataset: `thenewsupercell/with_id_celeb-df-image-dataset`, revision
  `d787b90650fc5b52f4e068855bda5501a6e2e921`.
- One real and one fake frame per source-prefix group, deduplicated by image SHA-256.
  Publisher validation and test rows were regrouped to prevent source-group overlap.
- Calibration: **66 images from 33 source groups**. Testing: **46 images from 23
  different source groups**. All selected images had exactly one MTCNN-detected face.
- Nonnegative Platt scaling is fitted with group-disjoint out-of-fold predictions;
  nonnegative weights summing to one minimize out-of-fold log loss with fixed
  regularization. Calibration is then refitted on the calibration groups only.
  The held-out labels do not determine weights or the fixed review band.
- Fitted weights: **GenD 0.9759242592**, **ViT-v2 0.0240757408**. Each raw model score
  is calibrated before weighting; these weights should not be applied directly to
  uncalibrated scores to reproduce the final score.
- Held-out forced binary accuracy: **42/46 (91.30%)**, ROC-AUC **0.9641**,
  Brier score **0.07588**, log loss **0.25249**. There were **4 errors**.
  The initial v1 review policy referred 2 cases, leaving 44 automatic decisions, of which 40
  were correct (**90.91%**). Review gates are not a guarantee of correctness.
- GenD alone had the same held-out accuracy and AUC. The fitted ensemble showed
  only a small probability-calibration improvement on this sample. This is not
  evidence that ensembling universally improves accuracy.

The dataset labels and provenance have not been independently audited, identity-level
independence is unknown, and overlap with detector training data is unknown. This
sample does not establish production accuracy, broad generalization, universal
AI-image detection, or temporal-video performance. Full-image fallback, failed or
missing required detectors, small face regions, substantial disagreement among
contributing detectors, and scores inside the review band return `Uncertain` with
reasons. Video summaries use the same selected faces and frames for model and
ensemble scores, including top-k aggregation.

Reproduce the study (downloads approximately 257 MB of benchmark parquet files):

```powershell
python scripts/prepare_benchmark.py
python scripts/calibrate_ensemble.py --manifest data/public_benchmark/manifest.csv --output results/initial_refit --artifact results/initial_refit/ensemble.json --sources yermandy/GenD_CLIP_L_14 prithivMLmods/Deep-Fake-Detector-v2-Model
```

Measured predictions, metrics, a group-bootstrap AUC interval, and plots are written
to `results/ensemble_evaluation/`. Raw benchmark media stays in gitignored `data/`;
user uploads are never included in this study. The JSON artifact records model
revisions, fingerprints, coefficients, fitted weights, sample counts, and limitations.

For a local production build:

```powershell
npm --prefix frontend ci
npm --prefix frontend run build
node scripts/start.mjs
```

This starts `next start` and a single local API worker, binds both to localhost, and
stops both processes together. The frontend sends standard anti-framing,
no-referrer, and content-type headers. Queued uploads are released on cancellation;
running computations cancel cooperatively between stages. This local deployment
configuration does not include public multi-user authentication or infrastructure.

Videos using these still-image-fitted weights always require review until a separate
labeled video-level evaluation has been completed. A compressed/resized video fixture
also showed a large score change during integration checks; frame scores should not
be interpreted as validated video probabilities.

Robustness diagnostics can be reproduced without refitting:

```powershell
python scripts/evaluate_robustness.py
```

This applies JPEG quality 50, a 128-pixel resize, and their combination to every
existing held-out image before face detection. The script checks that original
predictions reproduce within numerical tolerance and verifies that the calibration
artifact is byte-for-byte unchanged. It writes per-image predictions, forced-decision
metrics, automatic-decision coverage, and decision-flip counts to `results/robustness/`.
These are post-development diagnostics on an already examined sample, not fresh
independent validation. The API and evaluator use the same versioned review rules in
`src/models/review.py`. Live inference reports actual batch completion and checks
cancellation between batches.

The completed fixed-weight stress test found forced accuracy of **82.61%** after
JPEG quality 50, **84.78%** after 128-pixel resizing, and **73.91%** with both, versus
**91.30%** on the original 46 images. The combined transformation flipped 12 decisions.
The original review band failed to catch most errors. These findings are retained in
`results/robustness/report.json`; they are not hidden by refitting the weights.

The v2 policy adds observed input bounds in `config/input_scope.json`, derived only
from the 66 fitting images, without using labels: minimum detected face side **156 px**
and maximum observed JPEG quantization-table mean **7.2421875**. This is a narrow,
conservative envelope, not a general JPEG-quality estimate. All three tested degraded
conditions are now referred for review; their classifier scores and errors remain
unchanged. On original images, the new policy leaves 43 automatic decisions, of which
39 are correct. **Abstaining does not fix model accuracy.**

Non-JPEG files may contain earlier compression artifacts that these checks cannot
detect. Passing the observed bounds is not proof of being in-domain. Videos require
review in every fusion mode. Old artifact metrics describe v1; each live result records
its current review-policy version and input-scope information separately.

Rebuild the scope profile or replay current review rules over the saved, single-region
raw predictions without rerunning the classifiers:

```powershell
python scripts/evaluate_robustness.py --artifact config/archive/initial_ensemble.json --scope config/archive/initial_input_scope.json --review-only-from results/robustness --output results/robustness/scope_review
```

A locally runnable web application and training pipeline for detecting deepfakes in face images and short videos using an ensemble of Vision Transformer (ViT, Swin, DeiT) models with Explainable AI overlays (**Grad-CAM**, **Attention Rollout**, and **SHAP**).

## Research detector upgrade

The current default includes **GenD CLIP-L/14 and PE-L/14 (WACV 2026)**. ViT-v2,
Community Forensics, and the older ashish-001 checkpoint remain available as optional
model. The GenD authors report cross-dataset evaluation across 14 benchmarks; this
is published research evidence, not an accuracy measurement of JANE AI or its ensemble.

- Official code and paper: https://github.com/yermandy/GenD
- Official checkpoint: https://huggingface.co/yermandy/GenD_CLIP_L_14
- Pinned checkpoint revision: `891ce014a0308386c4d7d25b3dcf436a22db5504`
- First weight download: approximately **1.22 GB**; subsequent runs use the local Hugging Face cache.
- Adapter: `src/models/gend.py`, using the original normalized pooled-feature classifier
  and exact checkpoint key layout. All checkpoint tensors must load successfully.
- Inference, Grad-CAM, attention rollout, and on-demand SHAP share the existing interface.
- Labels: the released config omits explicit names, so transformers supplies `LABEL_0`
  and `LABEL_1`. Their meanings are mapped in YAML, verified against the author's
  `src/dataset/dataset.py` (`real=0`, `fake=1`). Inference does not hardcode these meanings.

GenD is a face-deepfake detector. Full-image fallback does not turn it into a validated
general AI-image detector. JANE AI still samples videos frame by frame. **FakeSTormer
(ICCV 2025)** is a research candidate for a future temporal-video adapter
(https://github.com/10Ring/FakeSTormer); it is not loaded by the current application.
**Effort (ICML 2025)** is another published detector family with official code at
https://github.com/YZY-stack/Effort-AIGI-Detection. No single model is established here
as the best across every dataset, image generator, compression level, or video task.
Manual raw-score weights remain configurable; the default fitted method uses the
separate versioned calibration artifact. Use measured evaluation outputs for a report.

No checkpoint-supplied Python is executed. The CLIP adapter uses existing pinned
PyTorch/transformers dependencies and safetensors; the upstream MIT notice is in
`THIRD_PARTY_NOTICES.md`.

## Next.js investigation workspace

The new **JANE AI** interface lives in `frontend/`. It connects to the same real PyTorch models through a local FastAPI service, without Streamlit dependencies in the HTTP request path. It includes a multi-file queue, live analysis events, model selection, fusion and threshold controls, per-face probabilities, video timelines, Grad-CAM / attention rollout / on-demand SHAP, session history, command palette (`Ctrl+K`), and JSON / CSV exports. Motion respects the operating system's reduced-motion preference.

Install Python dependencies in your activated virtual environment and frontend dependencies with Node.js 20.9 or newer:

```powershell
python -m pip install -r requirements-api.txt
npm --prefix frontend install
# Once, from the trusted operator account. Use legacy only for access to existing cases.
python -m src.api.identity create operator --tenant legacy --role admin
node scripts/dev.mjs
```

On Windows, double-click **Create JANE Account.cmd** in the project folder instead of running the first account command. This local window closes registration after the first account. Start the services separately with `node scripts/dev.mjs`. See [account provisioning, migration and revocation](PHASE_6_STAGE3_REPORT.md) before startup. Sign in at **http://127.0.0.1:3000**. The launcher starts the API on **127.0.0.1:8000** and Next.js on port **3000**; Ctrl+C stops both. It uses `.venv` by default; set `DETECTOR_PYTHON` to another Python executable when needed. Keep the local services bound to localhost.

Alternatively, run these in two terminals:

```powershell
python -m uvicorn src.api.server:app --no-access-log --no-proxy-headers --host 127.0.0.1 --port 8000
npm --prefix frontend run dev
```

For a production frontend build, use `npm --prefix frontend run build`, followed by `npm --prefix frontend start`, with the Python API running separately. `frontend/.env.example` documents the optional server-side `DETECTOR_API_URL`. Next.js forwards `/api/*` to Python with a streaming route handler; no model secrets or API keys are needed. Interactive API documentation is at **http://127.0.0.1:8000/docs**.

Models load on the first analysis, with individual failures and replacement suggestions reported in the activity feed. One worker serializes inference and explanations to avoid concurrent Grad-CAM hooks. Cancellation is cooperative between processing stages; an active model forward pass finishes before cancellation takes effect. The queue accepts at most eight retained jobs. Results and crops live in server memory for at most 30 minutes (cleanup checks every 30 seconds), and are released immediately when cleared. Reloading the browser clears its in-memory history. Video decoding uses a temporary file deleted in a `finally` block; multipart upload spooling is closed after reading. Restarting the API clears all jobs. Do not run multiple API workers because jobs and model caches are process-local.

Image verdicts use the most suspicious face. Video verdicts use the maximum face score per sampled frame, then mean or top-25% aggregation across frames with faces; frames without faces are explicitly marked and skipped. Full-image fallback is enabled by default so images without detectable faces still return a real prediction. Such results include an explicit warning that the face-trained models are not universal AI-image detectors. Disable fallback in Pipeline settings to require a face. Uploads start analysis automatically; turn off "Analyze automatically on upload" to use the manual Check for AI button. Reports contain actual predictions and settings; no accuracy metrics are inferred from an upload. CSV exports contain per-model and ensemble probabilities; JSON includes per-region predictions and full provenance without embedding uploaded media.

New code entry points:

- `src/api/server.py`: model registry, upload validation, queued analysis, progress, cancellation, expiry, and explanation endpoints.
- `frontend/src/app/page.tsx`: investigation workspace, evidence inspection, history, model selection, and settings.
- `frontend/src/lib/api.ts`: typed client and API result contracts.
- `frontend/src/app/api/[...path]/route.ts`: local streaming API gateway.
- `scripts/dev.mjs`: combined local development launcher.

The original `streamlit run app.py` interface and training scripts remain available.

To check the automatic upload flow against the running app with real inference, use
`npm --prefix frontend run test:upload -- path/to/no-face-image.png`. This DOM integration
check selects a file through the actual React upload control and waits for the verdict,
per-model results, and full-image warning. It uses no fabricated model responses.
The API regression tests are in `tests/test_api_images.py` and require the API dependencies
and access to the configured pretrained checkpoints (cached weights work offline).

---

## Features

- **Zero-training out-of-the-box inference**: Loads pretrained Hugging Face ViT deepfake detectors (`prithivMLmods/Deep-Fake-Detector-v2-Model` and `ashish-001/deepfake-detection-using-ViT`) with lazy loading, device auto-detection (`cuda` / `mps` / `cpu`), and batched `predict_proba`.
- **Dynamic label mapping**: Never hardcodes class meanings. Reads each model's `config.id2label` and resolves it against `config/models.yaml` (`fake_labels` / `real_labels`). Includes a **Label Calibration Check** panel in the UI.
- **Auto-upgrading local checkpoints**: Fine-tuned checkpoints saved to `checkpoints/vit`, `checkpoints/swin`, and `checkpoints/deit` are automatically detected and enabled on startup.
- **Ensemble fusion**: Supports **Weighted Vote**, **Soft Vote**, and **Stacking** (`checkpoints/meta.pkl`, hidden in UI unless present), plus model disagreement (`std`).
- **Face & video preprocessing**: MTCNN multi-face detection with margin padding (plus a fallback toggle when no face is found) and uniform video frame sampling with per-frame timeline charts and `mean` / `top-k mean` aggregation.
- **Explainable AI**: Architecture-aware Grad-CAM (ViT, DeiT including distilled CLS+dist tokens, Swin, SigLIP), Attention Rollout (ViT/DeiT), and on-demand SHAP partition explanations.
- **Privacy-first**: All media is processed locally in memory or short-lived temporary files that are deleted immediately. Reports can be exported as JSON/CSV in memory.

---

## Project Structure

```text
.
├── app.py                      # Streamlit web UI entry point
├── config/models.yaml          # Model registry, label maps, fusion weights, thresholds
├── .streamlit/config.toml      # Streamlit theme and upload configuration
├── src/
│   ├── models/                 # registry.py, wrapper.py, fusion.py
│   ├── data/                   # faces.py (MTCNN), video.py (frame sampling)
│   ├── xai/                    # gradcam.py, rollout.py, shap_explainer.py
│   ├── ui/                     # components.py, styles.py, charts.py
│   └── utils/                  # labels.py, device.py, report.py
├── scripts/
│   ├── extract_faces.py        # Video-level split face crop extractor
│   ├── train.py                # Fine-tune ViT / Swin / DeiT with HF Trainer
│   ├── fit_stacking.py         # Fit LogisticRegression meta-classifier -> meta.pkl
│   └── evaluate.py             # Evaluate models + ensemble -> results/ CSV & PNGs
├── tests/                      # pytest unit and smoke tests
├── checkpoints/                # Fine-tuned checkpoints & meta.pkl (gitignored)
├── results/                    # Evaluation metrics & plots (gitignored)
└── data/                       # Extracted datasets (gitignored)
```

---

## Setup & Installation

Python **3.10–3.12** is supported (tested in a fresh `.venv` on Python 3.12.1).

```bash
# 1. Create and activate a fresh virtual environment
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate

# 2. Install pinned, mutually compatible dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

> **Optional NVIDIA GPU acceleration (CUDA 12.1):**
> If you have an NVIDIA GPU and want CUDA-enabled PyTorch wheels instead of default CPU PyTorch:
> ```bash
> pip install torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cu121
> ```

---

## Run the Web App

```bash
streamlit run app.py
```

On first run, the default Hugging Face models will download to your local Hugging Face cache (`~/.cache/huggingface`). No API keys or secrets are required.

---

## Configuring Models (`config/models.yaml`)

Each entry under `models:` specifies:

- `name`: Display name in the UI and reports.
- `source`: Hugging Face repo ID or local checkpoint directory (e.g., `checkpoints/vit`).
- `architecture`: `vit`, `swin`, `deit`, or `siglip` (used by Grad-CAM / Rollout target-layer selection).
- `enabled`: Default toggle state (`auto_enable_if_exists: true` automatically activates local checkpoints when `config.json` and model weights exist).
- `weight`: Weight used in `weighted_vote` fusion.
- `fake_labels` / `real_labels`: Case-insensitive label names matched against each model's `config.id2label`.

Use the **Models & Calibration** tab in the UI to upload one known-real and one known-fake image and verify every model's label mapping before reporting results.

---

## Training & Evaluation Pipeline

### 1. Extract Faces (Split by Video)

Place raw videos in `data/raw/real/` and `data/raw/fake/`, then extract MTCNN crops so frames from the same video never cross train/val/test splits:

```bash
python scripts/extract_faces.py --input-dir data/raw --output-dir data/processed --frames-per-video 12
```

### 2. Fine-Tune ViT, Swin, and DeiT

Fine-tunes `google/vit-base-patch16-224-in21k`, `microsoft/swin-tiny-patch4-window7-224`, and `facebook/deit-base-distilled-patch16-224` with horizontal flip, random JPEG compression, Gaussian blur, color jitter, FP16 on CUDA, early stopping on validation ROC-AUC, TensorBoard logs, and label map `{0: "real", 1: "fake"}`:

```bash
python scripts/train.py --arch all --data-dir data/processed --output-dir checkpoints --epochs 5 --batch-size 16
```

View TensorBoard logs:
```bash
tensorboard --logdir checkpoints/vit/logs
```

Once saved under `checkpoints/vit`, `checkpoints/swin`, and `checkpoints/deit`, relaunching `streamlit run app.py` automatically detects and enables all three models in the ensemble.

### 3. Fit Stacking Meta-Classifier (Optional)

```bash
python scripts/fit_stacking.py --val-dir data/processed/val --output checkpoints/meta.pkl
```

When `checkpoints/meta.pkl` exists, **Stacking (meta.pkl)** automatically appears in the sidebar's Fusion method selector.

### 4. Evaluate (In-Domain & Cross-Dataset)

```bash
# In-domain test set
python scripts/evaluate.py --test-dir data/processed/test --dataset-name in_domain

# Cross-dataset benchmark (e.g., trained on FF++, tested on Celeb-DF)
python scripts/evaluate.py --test-dir data/celebdf/test --dataset-name celeb_df --cross-dataset
```

Outputs saved to `results/`:
- `metrics_<dataset>.csv` (accuracy, precision, recall, F1, ROC-AUC per model and ensemble)
- `roc_<dataset>.png`
- `confusion_matrix_<dataset>.png`

### Running Training on Free Colab / Kaggle T4

1. Upload your `data/processed/` face crops (or raw videos) to Google Drive or Kaggle Datasets.
2. In a T4 GPU notebook cell:
   ```bash
   !git clone <your-repo-url> dfd && cd dfd
   !pip install -r requirements.txt
   !python scripts/train.py --arch all --data-dir /content/data/processed --output-dir checkpoints --epochs 5 --batch-size 16
   !python scripts/fit_stacking.py --val-dir /content/data/processed/val --output checkpoints/meta.pkl
   !python scripts/evaluate.py --test-dir /content/data/processed/test --dataset-name val_test
   ```
3. Download `checkpoints/` and `results/` back to your local project root.

---

## Running Tests

```bash
pytest -v
```

---

## Limitations & Ethics

- **Generalisation**: Pretrained checkpoints may not generalise well beyond the datasets and manipulation methods they were trained on.
- **No temporal modeling**: Videos are analysed frame-by-frame; temporal inconsistencies, lip-sync, and audio tracks are not modelled.
- **Probabilistic output, not proof**: A high `P(Fake)` score or an explanation heatmap shows model focus and statistical likelihood, **not** forensic proof of manipulation.
- **High-stakes use**: Do not rely on this tool alone for legal, journalistic, or high-stakes verification decisions.

## Core infrastructure configuration

The local API exposes evidence identity, independent forensic assessments and per-detector execution records. See [the implementation and measurement report](PHASE_1_REPORT.md). Set these environment variables before launching the existing local server.

| Variable | Default | Unit or behavior |
|---|---:|---|
| JANE_MAX_IMAGE_BYTES | 104857600 | Encoded image bytes |
| JANE_MAX_PIXELS / JANE_MAX_IMAGE_SIDE | 25000000 / 32768 | Decoded pixel count and maximum side |
| JANE_MAX_JOBS | 8 | Retained job limit |
| JANE_RETENTION_SECONDS | 1800 | Completed-job lifetime |
| JANE_JOB_TIMEOUT_SECONDS | 900 | Cooperative deadline including queue wait, zero disables |
| JANE_MODEL_CACHE_MIB | 4096 | Host classification weight cache, zero evicts after execution |
| JANE_GPU_BUDGET_MIB | 0 | Optional PyTorch process allocator cap, zero uses normal CUDA behavior |
| JANE_DEVICE | auto | CPU or CUDA selection |
| HF_HUB_OFFLINE | unset | Set to 1 to require the local checkpoint cache |

Manage enabled detectors in config/models.yaml. Review config/checkpoint_manifest.json when changing a Hub revision, including secondary processor files. Download selected models through the existing manager. A completed download verifies file contents. Architecture compatibility is checked on model load. Keep HF_TOKEN in the backend environment if needed. Start one API worker on loopback.

## Phase 2 evidence

Still-image jobs include file properties, SHA-256, pHash, dHash, metadata consistency indicators, embedded Content Credentials and an evidence timeline. Quick Scan runs these checks with its existing global classifiers. Open **Metadata** in the case file to filter declarations, copy fingerprints and inspect credential checks and events.

Use `GET /jobs/{id}/evidence` for the structured evidence record while the local job is retained. Precise EXIF GPS is omitted from the normal response and exports. An explicit local `include_gps=true` request can read coordinates from the retained original. `JANE_C2PA_MAX_BYTES` limits native credential verification to 32 MiB by default. Verification is embedded-only and disables remote manifests and OCSP. The comparison endpoint accepts a `threshold` form field in Hamming bits (0–64, default 8).

See [Phase 2 implementation and verification](PHASE_2_REPORT.md) and [Research methodology](FORENSICS_RESEARCH.md).

## Phase 3 localization

Open Settings and choose Deep Scan. The default uses the fitted editing stack. Select TruFor, CAT-Net v2, both, or neither to run an independent investigation. CAT-Net needs the original JPEG. Quick Scan skips localizers. In the specimen viewer choose Localisation to inspect each response, TruFor reliability, thresholded agreement, and region boxes. Multi-stream evidence provides continuous NumPy raster downloads while the job is retained. A local response alone cannot identify the editor.

The Forensic Inspector accepts oriented pixel coordinates, adjustable region radius, JPEG quality and residual filter. The image comparison tool reports alignment geometry and overlap. Research commands, fixture results, release restrictions and remaining validation work are in PHASE_3_REPORT.md.

## Phase 4 investigations

Open Investigation Cases to create a case, save original still images, or attach a completed analysis before its temporary record expires. Evidence remains attached when a case is archived. Restore the case before editing annotations or submitting work. Deep and Forensic Investigation batches use the existing serialized worker. A retained original can be analyzed again with different settings without overwriting its earlier runs.

Use Verify investigation to check the audit chain and asset digests. Export portable package preserves saved originals and artifacts in a bounded JSON file. The case PDF presents recorded findings and limitations. The portable package contains private evidence and must be handled accordingly. See PHASE_4_REPORT.md for retention, quota, backup and recovery details.

## Scientific benchmarks

Run the offline development benchmark with `python -m scripts.phase5_run` in the project environment after provisioning the local research fixtures. The Benchmarks workspace reads completed summaries. The [evaluation guide](research/BASELINE_EVALUATION.md) documents reproduction, measured outcomes and coverage. The [Phase 5A report](PHASE_5A_REPORT.md) records the scientific limitations.
