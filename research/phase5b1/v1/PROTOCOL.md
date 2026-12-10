# Stage 1 development protocol, version 1

## Population and estimands

All 17 first-turn MagicBrush families remain in development. The editor is DALL-E 2 at dataset level. Intention is available as free text. Verified editor build, donor history and achieved edit category are unknown. Use a single paired observation per family per arm. The exploratory worker schedule specifies 102 calls before completion, spanning source and edit for all families in the native, 1024 PNG and 500 JPEG conditions. Keep the 500 PNG and 1024 JPEG conditions for factor-specific follow-up. No early stopping on scores. Stop on completion, incompatible cache or exhausted resources. Report errors against the intended denominator.

Primary descriptive endpoints are edited images flagged per eligible edited family and benign images flagged per eligible benign family under the frozen integrity policy. Report coverage, all abstentions, continuous score AUROC, average precision and within-family sign/difference. Standalone specialist cutoffs come from the frozen evaluation profile. CAT-Net has no independent image score in this worker. Origin models measure global generation. Preserve their numeric outputs and report their domain separately. Secondary endpoints are runtime, sampled RSS, CUDA allocator peaks and stability across arms. The single-editor cohort cannot estimate cross-editor variation.

The registration for a future independent comparison must precede model selection and access to final-test media. Select one primary recall difference at a benign false-positive operating point fixed on calibration. Validate paired differences on separate source families. Also report all-input coverage and error conditional on acceptance, authentic highlighted fraction, false component counts and per-image mask IoU/Dice/recall. Resample independent families, including all their variants together. Where camera, person or donor groups overlap, merge the connected groups before splitting. Use family-level intervals or report descriptive counts when independence cannot be defended. Preassign editors and exclusions, signs of hypotheses, tie handling, admissible masks and multiplicity correction. Record numerator, eligible denominator and abstentions for each comparison.

## Independent partitions and stopping

Development is open. Calibration, candidate-selection validation and final Phase 5C each currently have zero admitted independent families. A future custodian should hash and store final-test media, labels and family assignments outside the development checkout, and publish a signed or separately timestamped manifest digest. Keep the development process unable to read that storage. A local manifest hash alone cannot enforce access isolation. Stop recruitment at the preregistered family counts within each stratum. Allow extensions only for predetermined eligibility failures or a fresh protocol on fresh sources. Do not use accumulating final-test scores for stopping or tuning.

## Mask review

Use the existing local image comparison viewer to inspect the source and native edited image at corresponding visual locations. The existing case rectangles can record alignment concerns. They do not support arbitrary per-pixel uncertainty. Each reviewer independently draws a grayscale PNG in a local image editor at native edited-image geometry. Reviewers should work blind to detector outputs, requested masks and other annotations. Use 255 for clearly changed content, 0 for confidently unchanged content and 127 for ambiguous pixels, unalignable background or boundaries. Record scale/alignment concerns. Never interpret raw absolute pixel differences as definitive change. Images with irreconcilable framing are ineligible.

Run the following command once per reviewer, using distinct local reviewer identities. There is no independent identity authentication. A coordinator must establish independence and review the edit alignment and meaningful coverage before admitting a file to primary evaluation.

```
python -m scripts.phase5b_review submit coco:140513 reviewer-id path/to/mask.png "alignment and uncertainty observations"
```

After independent review, a separate coordinator runs `python -m scripts.phase5b_review approve coco:140513 coordinator-id "independence, registration and coverage checks"`. A separate approval record binds the accepted reference digest. Human-reviewed submissions retain their own digest. The derived consensus ignores every disagreement or uncertain pixel and requires at least one agreed positive and negative pixel. A reviewer attesting to independence may still make systematic errors. The requested masks remain in their own source field. The queue distinguishes requested, automatic, human-reviewed and verified references. No automatic change labels were generated for this cohort.

## Spatial ablation

Reuse archived continuous responses, verify their digests against Phase 5A and align to oriented source geometry by bilinear interpolation before applying the Phase 3 pixel cutoff of 0.5. Report separate common-JPEG and unsupported-CAT-Net groups. Compare singles, AND, OR, mean midrank, maximum midrank, reliability-weighted midrank and union of components with any other-detector support. Each midrank uses all pixels in its own model/image with tied values assigned average rank. The one fixed exploratory 95th-percentile rank boundary highlights relative hotspots and can highlight authentic backgrounds. A rank has no probability interpretation. Reliability modulates only TruFor's contribution to the rank average. Archived confidence was absent, so reconstruct it on CPU and require the original anomaly map to match within 0.001 absolute error everywhere. Record missing reliability and eligible denominators. A false region is an eight-connected predicted component with zero annotated-positive pixels. Unannotated positives stay out of mask summaries. Historic dataset masks have the limitations of the source release. This exercise cannot certify them as newly independently reviewed.

## Execution

Run from the project root in the existing environment. The controls runner uses the existing offline sequential worker, schema checksum and input identity. Derived media are content-addressed under the ignored data directory. The fixed cohort bounds record count. The scientific result files contain hashes, settings and numeric summaries.

```
python -m scripts.phase5b_controls
python -m scripts.phase5b_governance
python -m scripts.phase5b_design
python -m scripts.phase5b_spatial
python -m scripts.phase5b_summary
```

### Additional controlled contrasts

The two remaining matched conditions run through the four local specialists in model-major order. The study retains one model on the GPU and validates an original-input score against the frozen worker for each detector at absolute tolerance 0.00001. The fitted local score uses the production review function. These dedicated timings exclude the web worker and model loading. The 2 by 2 design yields matched JPEG-versus-PNG contrasts within each resolution and matched size contrasts within each encoding. Each contrast retains sign, magnitude and paired decision transitions. Ten thousand family resamples with seed 1707 describe sensitivity to the composition of this development sample. Five instruction groups, coded from the uploaded text, summarize requested operations. A single removal and small overlapping semantic categories cannot support an editor-operation generalization claim.
