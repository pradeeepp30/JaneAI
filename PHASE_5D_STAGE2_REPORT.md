# Phase 5D.2 — Region-aware inspection and reference registration

## Decision

Keep these policies experimental. Region inference did not improve detection on this bounded screen. SuperPoint + LightGlue generated plausible correspondences on the submitted reference, but the reference failed independent pixel checks. The earlier unreliable ORB result remains preserved.

## Local integrity experiment

Six consumed CocoGlide source families each supplied one edit, its publisher mask and one matched benign original. Cached Phase 5B full-frame and tile fields were digest checked. Native-size RGB selection used a Haar face proposal where available and a central object proposal otherwise, followed by three GrabCut iterations. Only foreground selection pixels received crop responses; a padded exclusive-edge box mapped predictions back to the original grid. Outside the selection, the full-frame field remained available. The selector saw neither labels nor forensic maps. Eight of twelve inputs yielded an eligible region (one face proposal, seven object proposals); four retained full-frame evidence alone. Selection is not a semantic annotation. Background and clothing sensitivity are unresolved: a foreground complement can include missed objects and a torso box can contain skin or scenery. This cohort has no independently reviewed clothing, face or background edit strata.

TruFor ran sequentially on the new crops. Mean timed crop prediction plus restoration was 0.333 s among eight executions. Maximum CUDA allocation was 360,457,728 bytes and maximum sampled process RSS was 1,642,754,048 bytes. These are warm-path measurements excluding selector and model load. Six-family leave-one-family-out standardized logistic regression used full-field 99th percentile, tiled percentile, or full plus regional percentile. All models used a fixed 0.5 forecast cutoff. Spatial statistics threshold raw fields at 0.5 independently.

| Method | Recall | FPR | F1 | AUROC | Mean edit IoU | Dice | Mean benign area |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full | .667 | .333 | .667 | .778 | .128 | .201 | 1.65% |
| Tiled | .667 | .167 | .727 | .639 | .112 | .164 | 0.68% |
| Full plus regional | .667 | .333 | .667 | .750 | .067 | .120 | 1.72% |

Every arm issued 12 decisions. All detected four of six edits; regional inspection produced two false positives, the same count as full frame. This sample cannot establish FPR equivalence. Decision coverage of 100% includes fallback; regional execution coverage was 67%. This is a new spatial-feature ablation, not an extension of already fitted numerical Phase 5B coefficients. Earlier 17-family JPEG-aware fusion and frozen production comparisons use different cohorts and thresholds; do not rank them against this table. Category-specific training, matched comparison to the production stack and independent validation remain open.

## Compression and geometry

Reused phase5b2/v1/gpu-summary.json (four edits, four sources per condition). At 500 px, FUSED So-Fake mean edit score was .710 at quality 85 with 4:4:4, versus .461 with 4:2:0. At 384 px with otherwise matching quality/subsampling it was .758. Single quality 75 averaged .050; quality 95 followed by 75 averaged .055. These small paired means do not establish format-invariant detection. No CAT-Net crop forwards were made on PNG or synthesized JPEG coefficients. The Phase 5D.1 native portrait CAT-Net trace remains the JPEG reference.

## Registration challenge

The previously supplied images and failed native alignment remain archived separately. For this bounded comparison, both images were brought to a 320-square diagnostic canvas. A genuine portrait derivative generated with a recorded 9-degree rotation, scale, translation, anisotropic stretch and boundary crop provided the known positive. It is a registration control, not an edit mask. The ORB comparator used the existing verifier. Learned matches used affine RANSAC, minimum inlier counts, inlier ratio, convex-hull support, positive determinant, overlap and intensity correlation in distributed textured cells. Five MTCNN landmarks were tested only for a single face in each input. Matrices in the JSON are canvas transforms; rejected transforms must never be displayed as registered evidence.

On the derivative ORB aligned (285 inliers), LightGlue accepted (405/474, 16 corroborating cells, 1.29 s), and facial landmarks rejected (3/5 inliers, 3 cells). On the unverified reference ORB was unreliable; landmarks rejected; LightGlue found 48 matches including 20 inliers, but zero corroborating cells (1.53 s). This is one success control and one uncertain real pair, not a population-level failure-rate estimate. The landmark rejection on a true derivative is a negative result. No generated mask or subject identity inference was used.

## Reproduction, licensing and handoff

Run from repository root with the existing venv:
- python -m research.phase5d2.study (input and cached map manifests from Phase 5D.1/5B; regional fields resume under results/phase5d2).
- Place the public v2.0 superpoint_lightglue_pipeline.onnx in results/phase5d2, then python -m research.phase5d2.registration EDITED_JPEG SUPPLIED_REFERENCE_JPEG. The runner pins the SHA-256 and checks both authorized portrait digests. CPU inference used ONNX Runtime. Without the checkpoint the method records unavailable.
- python -m pytest -q tests/test_phase5d2.py tests/test_phase5d1.py (9 passed). Reports in research/phase5d2/v1 include coordinates, per-input fallback, resources and separate registration outcomes.

LightGlue code/weights are distributed under Apache-2.0; the upstream SuperPoint extractor carries separate restrictive terms. This was a local research run; no combined weights are bundled or cleared for product redistribution. [LightGlue license notes](https://github.com/cvg/LightGlue#license) and [pinned ONNX release](https://github.com/fabio-sim/LightGlue-ONNX/releases/tag/v2.0). MTCNN used the existing facenet-pytorch bundled P/R/O-Net files; package code is MIT, separate weight redistribution clearance was not established. OpenCV Haar cascade uses the license embedded in the installed XML. TruFor revision, digest and non-commercial research restrictions are in research/phase5b3/v1/detector-inventory.json. No new production dependencies, policy changes or Phase 5C access.

Next required evidence: reviewed category masks, linked donor/source groups and matched benign exports. Expand registration controls across families and transformations, measuring native-coordinate transfer error, before integrating any new alignment policy.
