# Phase 5D.1 — Local-edit development study

## Incident and execution

The submitter identified clothing, background and acne removal in one edited portrait. The original incident mode is unknown. We replayed the exact 400 × 400 JPEG bytes through the local Next upload proxy with four enabled origin detectors in Deep Scan. There was no EXIF orientation tag. Two sequential jobs tested the default fitted local ensemble and explicit TruFor/CAT-Net selection. The latter correctly returned an inconclusive integrity assessment and an explicit reason for skipping the fitted ensemble. Photographic origin allowed both local streams in both jobs.

In the default run TruFor scored 0.111 at 400 × 400. FUSED OpenSDID, FUSED So-Fake and DetectiveSAM scored 0.003, 0.827 and 0.746 respectively at 512 × 512. The fitted local decision score was 0.203 against the existing 0.5 review threshold; no detector error was recorded. These are different detector scales. CAT-Net consumed 2,500 original JPEG luminance blocks. The source-specific 16-bit raw maps contained eight TruFor regions and two CAT-Net regions. The actual React viewer mounted against the genuine job rendered both selected map sources and their matching box counts. Its overview read “No image-level edit flag.” Default run time was 62.97 s with peak allocation 2,059,231,744 bytes and peak reservation 2,315,255,808 bytes. This is a single run, including model and pipeline work.

**Finding.** For the replay the missed flag is a sensitivity limitation of the fitted image-level decision on the reported edit. No routing or display defect was reproduced. There is no reviewed changed-pixel mask or original for this portrait. No region-level hit, IoU or attribution to a particular editor can be established. The original user session cannot be reconstructed from the image alone. At 400 pixels the default 512-pixel tile covers the image. Archived genuine regional and tiled trials on larger images are more informative than repeating the same frame.

## Data and spatial comparisons

Six authorized previously consumed CocoGlide original/edited families were re-indexed from the prior development manifest. Every image and publisher mask was checked against its recorded SHA-256. Each original serves as its matched benign source control. These publisher masks carry no new independent review. The 17-family historical image-level cohort below is separate. No Phase 5C intake images or final partition were read. Do not admit the portrait, these derivatives or future exposed development families to an independent evaluation.

The versioned archive pins reference per-image spatial outputs and genuine resource measurements without duplicating maps. JPEG strict TruFor/CAT-Net retention achieved mean IoU 0.293 across 18 edits and mean highlighted area 2.31% across 12 controls; it fails the 2% mean-area ceiling. On the six PNG pairs, FUSED full/tiled intersection reached 0.392 IoU versus 0.378 ordinary FUSED, with 4.28% benign area. Focused inference previously averaged 3.35 s versus 8.12 s for exhaustive four-crop FUSED on one source/edit pair. Neither accuracy advantage nor benefit for facial retouching is established. CAT-Net requires native JPEG evidence. New category-specific evaluation awaits reviewed masks and matched benign exports.

## Matched CPU fusion experiment

The Stage 5B.2 logistic pipeline and a fixed depth-two tree (minimum leaf eight, seed 2028) received identical cached features: TruFor, FUSED So-Fake, JPEG indicator and both score-by-JPEG interactions. All variants of one source family were held out together. For each learner, the decision cutoff used the higher 95th percentile of training-family maximum control responses; predictions strictly above it flag. All archived logistic decisions and scores replayed within 1e-9 absolute score tolerance. This is a consumed development screen on 68 edited and 68 control observations, 17 families, four encoding/size conditions, with no abstention in either policy. The Stage 5B.5 identity/dual-threshold protocol remains separate.

| Policy | Recall | FPR | F1 | AUROC | Brier | Coverage |
|---|---:|---:|---:|---:|---:|---:|
| Logistic | 0.853 | 0.015 | 0.913 | 0.972 | 0.051 | 1.00 |
| Depth-two tree | 0.824 | 0.059 | 0.875 | 0.901 | 0.084 | 1.00 |

Retain logistic as the development comparator. The small grouped comparison gives no basis for promotion or category-specific operating thresholds. Brier is reported for out-of-fold forecasts on this balanced cohort. It does not establish real-world calibration.

## Reproduction and checkpoints

From repository root with the existing venv and local services running:

1. Run `.venv/Scripts/python -m research.phase5d1.pairs` and `.venv/Scripts/python -m research.phase5d1.fusion`. Outputs are in `research/phase5d1/v1`. The CPU replay checks historical input integrity and logistic parity.
2. Run `.venv/Scripts/python -m research.phase5d1.portrait PATH_TO_AUTHORIZED_JPEG`, optionally with `--custom`. Completed private job responses under ignored `results/phase5d1` resume by digest and mode. The public traces omit image bytes. To repeat the viewer check while a genuine default job is live, run `node_modules/.bin/tsx.cmd scripts/check-local-review.tsx JOB_ID` from frontend. A cached job ID can expire on the server.
3. For new collection use private development-only `data/phase5d1/development/`. Retain native camera bytes, authorization and edit settings using the Stage 1B capture-form and external-edit workflow as templates in this separate inbox. Include an unedited export matched for geometry, rotation, resampling and JPEG history. Independently review an aligned changed-pixel mask. Record source, donor, subject and scene connections under one connected_family before any split. Keep independently edited regions distinct in review notes. Do not use prompt masks as truth.
4. Supply a JSON record with role=development, connected_family, editor, edit_regions, control_history, reviewer, mask_provenance=independently_reviewed_changed_pixels, relative paths original, edited, matched_control, mask, rights_record, review_record, and a digests object keyed by those six path fields. Run `.venv/Scripts/python -m research.phase5d1.intake RECORD.json`. Indexing validates bytes/geometry; a human must authenticate permissions, mask review and lineage, check historical overlap using Stage 1B tools and approve use. The indexer grants no automatic admission.
5. Run `.venv/Scripts/python -m pytest -q tests/test_phase5d1.py`. Six targeted checks passed. Both genuine viewer assertions (map selection and regions) passed. No production patch, threshold change or Phase 5C enrollment was made.

**Resume at human review:** obtain the authorized unedited portrait, a matched benign export, and a separately reviewed mask for each reported change. The development pair and fusion checkpoints can already be reproduced without them.

## Edited portrait follow-up — independent of reference registration

The submitted 1000 × 755 reference yielded two consistent matches to the 400 × 400 edited image. The preserved unreliable alignment provides no changed-pixel truth. The digest-keyed portrait-benchmark.json registers one development diagnostic family with submitter-reported regions, excluded from fitting and independent evaluation.

Using unchanged production review code on the original scores, the stack was 0.492063 against 0.791766 and the FUSED So-Fake specialist was 0.826922 against 0.999983. Both branches declined review. The reported 0.203047 is their normalized review margin. In retrospect, adjusting a cutoff to this single observation would contaminate evaluation.

Sequential full-frame experiments kept dimensions at 400 × 400 and re-encoded decoded RGB as JPEG 4:2:0. Quality 50 and 95 respectively gave FUSED So-Fake 0.0013 and 0.1946, TruFor 0.2349 and 0.1112, and production review margins 0.05737 and 0.10728. The refitted development-only Phase 5B.2 two_plus_jpeg comparator scored the original at 0.51413 versus its 0.82449 development cutoff, and the two derivatives at 0.03371 and 0.03811. These are second-generation encodings, not evidence about the inaccessible pre-export pixels. Extra JPEG processing affected the scores but cannot explain the original miss causally.

Four overlapping 256 × 256 windows covered the original decoded raster. TruFor crop scores ranged 0.183–0.309; FUSED So-Fake ranged 0.017–0.376. The tapered mosaics had 4.43% and 42.85% of pixels respectively at response >=0.5. Neither map area nor crop score is a validated image-level review decision. CAT-Net evidence was evaluated on the original coefficient stream, never on re-encoded crops.

Descriptive native raw-map samples (mean response, TruFor / CAT-Net) were cheek 0.570 / 0.768, jacket 0.017 / 0.026 and background 0.005 / 0.018. Coordinates and maxima are recorded in portrait-windows.json. These windows are visual samples, not annotations; the observations cannot establish region recall or IoU. The trace supports a below-threshold fusion decision with heterogeneous detector sensitivity and clear encoding dependence. It provides no evidence of a routing, orientation or display defect. No production change is justified.

Reproduce from the project root using the existing venv: run python -m research.phase5d1.perturb PATH_TO_EDITED_JPEG, python -m research.phase5d1.windows (requires the cached private default job), then python -m research.phase5d1.probe_fusion. Versioned JSON holds per-forward scores, map summaries, inference dimensions and timings. The original runtime and memory measurements above apply to the original Deep Scan only. The 17-family metrics remain the matched development comparison; this one case supplies no new estimate of FPR or calibration.
