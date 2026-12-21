# Phase 5D.5 — Fixed false-alarm development screen

**Keep the five-feature research reference. No promotion.** The actual production local stack remains separately defined by config/advanced_edits.json. No code from this package enters that stack. The primary screen used 17 previously consumed MagicBrush families (16 train, one held out per fold), 68 matched edits and 68 controls. Two image sizes and two formats per source are correlated. No independent Phase 5C records were used.

|Candidate|Recall at fold cutoff|FPR|AUROC|Brier|F1|Pooled recall at 1% / 2% caps|Disposition|
|---|---:|---:|---:|---:|---:|---|---|
|Reference|.853|.015|.972|.051|.913|.662 / .691|Keep reference|
|Four scores plus JPEG interactions|.853|.044|.965|.056|.899|.544 / .691|Reject, equal recall and excess alarms|
|Calibrated L1|.926|.044|.971|.054|.940|.779 / .824|Keep ablation only, inconclusive|
|Calibrated L2|.765|.029|.965|.056|.852|.485 / .735|Reject, lower recall and excess alarms|
|Monotone LightGBM|.897|.044|.962|.086|.924|.721 / .750|Reject for advancement, poor calibration and excess alarms|
|Grouped stacking|.794|.029|.969|.050|.871|.632 / .676|Reject, lower recall and excess alarms|

First reproduced all Stage 5B.2 decisions and forecasts to 1e-9. Each training fold takes the higher 95th percentile of within-family maximum benign scores, using strict greater-than. All arms issue decisions on all 136 records. The two right-hand recall values instead use one retrospective threshold on pooled out-of-fold scores with zero or one allowed false alarm. Fold-specific thresholds produce different decisions. Never deploy the pooled threshold. Even the reference observed FPR has a family-bootstrap interval of 0–4.41%. With 17 families, a single family's variants can change the conclusion. The policy target remains unverified.

The highest observed pooled 2% recall was L1, with paired change +13.2 percentage points (95% interval -20.6 to +17.6). All matched-cap recall differences include zero. At the reference fold cutoffs L1 gained five detections but made three false alarms versus one. No target or threshold was tuned to the portrait. See v1/metrics.csv for 2,000 paired family bootstrap percentile intervals conditional on the fitted predictions. These exploratory intervals omit refit variance, reuse consumed data and have no multiplicity adjustment. The empirical tail is discrete, tied scores are conservative, and zero bootstrap events cannot certify a zero population rate.

## Reproduction

From the repository root use the project venv and archived 5B.1–4 inputs. LightGBM is isolated outside the production environment. The segmentation restore step retrieves two small B0 heads only, checks hashes and caps each file at 20 MB. The SAM2 probe uses the existing local checkpoint.

~~~powershell
.venv/Scripts/python -m pip install --no-deps --target results/phase5d5/packages lightgbm==4.6.0
.venv/Scripts/python -m research.phase5d5.study
.venv/Scripts/python -m research.phase5d5.codec
.venv/Scripts/python -m research.phase5d5.restore
.venv/Scripts/python -m research.phase5d5.regions
.venv/Scripts/python -m research.phase5d5.sam
.venv/Scripts/python -m research.phase5d5.context
.venv/Scripts/python -m research.phase5d5.report
.venv/Scripts/python -m pytest -q tests/test_phase5d5.py
~~~

Seed 2028, software versions and run options are in v1. The reference uses standardized logistic C=1. Extended adds DetectiveSAM and FUSED OpenSDID plus JPEG interactions. L1/L2 use C=.25 and log side, and fit their sigmoid on four inner grouped folds. The stack fits a logistic meta-learner on two inner grouped score streams. LightGBM uses depth 2, four leaves, 35 rounds, learning rate .06, L1 .4 and L2 5, with positive constraints on detector score columns and unconstrained interaction terms. No detector fine-tuning on this cohort.

The five live adapters in detectors.py accept original bytes via detect(name, raw), using the identifiers trufor, fused_sofake, fused_opensdi, sota_top and catnet. Use serial invocation. Cache keys include original bytes, detector revision and checkpoint. CAT-Net skips unsupported formats and has no global score. DetectiveSAM score is derived. Prior detector outputs were reused for this run. Per-image archived timings, CUDA allocations and sampled host RSS are in resources.csv, excluding model load. They do not predict end-to-end latency. The new live adapter paths have not all been independently re-executed.

## Robustness and localization

Each of four archived stress families was scored by its own held-out fold. Reference recall at 500 px JPEG 4:2:0 Q50/75/85/95 was 1/4, 2/4, 3/4, 3/4. L1 produced 1/4, 3/4, 3/4, 3/4. Both flagged a control at Q75; L1 also flagged a Q85 4:4:4 control. Compression resilience remains inconclusive. arm.csv includes PNG, resized and double compression, with condition fields side-quality-subsampling-double. Social platform exports are missing. Two background/scene instruction families yielded 7/8 reference flags and 0/8 control flags versus L1 8/8 and 1/8. intent.csv uses prompt groupings only. Clothing and facial performance are unavailable.

The main matrix has one JPEG quality and no double-history variation. A separate four-family grouped codec pilot regenerated 64 variants with exact digest matching. It added nearest luminance quantization-table quality, a low-frequency AC histogram second-difference proxy and image side. The proxy is sensitive to content and does not establish prior compression. With three training families and maximum benign cutoff, reference recall/FPR was 23/32 and 4/32 versus 22/32 and 2/32. Reject both pilot fits for the target.

On six separate CocoGlide pairs, four SAM2 point prompts yielded possible segments on 12/12 images. ATR human parsing proposed a nonbackground class on 10/12. These are diagnostic support checks only. ADE SegFormer selected 11/12 images with eligible semantic diversity in cached 160-pixel native TruFor tiles. Selection maximized class diversity in the inner 112-pixel core, retaining 24 pixels of context per edge. The original full response was always retained. The paired regional feature was the cropped-core minus corresponding full-frame-core 99th percentile; missing regions contributed zero change. On this separate six-family feasibility test, full-only logistic yielded 4/6 detections, context 3/6, both 2/6 false positives. No evidence to adopt. A matched five-feature regional trial needs overlapping image scores and reviewed localization data. No segmentation label served as manipulation evidence.

FUSED So-Fake ordinary versus tapered tiles averaged .378 versus .395 IoU and .525 versus .544 Dice. Paired IoU difference +.016 (95% - .004 to +.043), Dice +.019 (-.006 to +.055), both inconclusive. localization.csv and spatial-paired.csv use source-family resampling and publisher-provided support masks. The logistic classifier itself emits no spatial field. Preserve native coordinates and compare each spatial method against its own full-frame detector. No cross-cohort ranking.

## Acquisition and review

Use the existing Phase 5D.4 DEVELOPMENT form and COLLECTION guide. Collect permissioned native captures with clothing swaps (garment and occlusion boundaries), background changes (hair, shadows and reflection edges), facial retouching (consenting adults, skin and feature boundaries) and object insertions/removals. Cross categories with masked diffusion inpainting, instruction-based editing and reference-conditioned replacement. Record exact editor release, settings, seed where available, prompt, source, donors and export history. Retain first output and an unedited export through the same pipeline. For each edit and benign control produce PNG, Q50/75/95, resizes to 500/1024, and a documented second-generation JPEG. Collect platform round trips only with explicit upload rights and record platform, date and returned bytes. Do not simulate a real platform label.

Group transitive source, subject, scene, donor and duplicate links before role assignment; hold out editor families for generalization. Preserve the frozen independent protocol, fit separate calibration and threshold roles, and size each intended 2% claim using its own family-level design. Two blinded reviewers inspect verified native correspondence, delineate changed pixels separately from prompts, record ambiguity and adjudicate disagreements. Reject unreliable geometry for pixel scoring. Report per-class coverage, missing and failed cases, category, edit fraction (<1%, 1–5%, >5%), device, editor and format. Require paired improvement excluding zero, an independently supported false-alarm bound and a preregistered compression noninferiority margin before promotion. See SURVEY.md for primary sources, practical licensing limits and cost evidence.
