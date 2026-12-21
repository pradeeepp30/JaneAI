# Phase 5C.1B — Dataset expansion and admission readiness

**The next step is independent human review. Phase 5C.2 remains blocked.** Seven new public source families now have original photographs linked to specific edits. Four traditional pairs are ready for native-mask review. Across both intake stages, all 32 provisional connected groups remain quarantined. Independent fit, threshold, validation and confirmed final enrollment are all zero.

## What the acquisition established

| Batch | Acquired evidence | Review disposition |
|---|---|---|
| COCO-CMFD v1.1 | Four distinct training sources, four edited PNGs and four source/target trimaps. All four underlying photos have CC BY 2.0 records and resolved Flickr credits. | The source, edit and trimap dimensions match for each case. Exact RGB changes covered every target pixel and zero pixels outside it. Target sizes were 10,393, 6,585, 7,618 and 7,518 pixels. These four cases have the clearest evidence for a blinded native-mask review. |
| MagicBrush | Three first-turn DALL-E 2 training edits with the native working source, edited image, input mask and linked COCO rendition for each. Two underlying photos have BY-SA terms and one has BY terms. | Working sources measure 500 × 500. Edits and input masks measure 1024 × 1024. Preserve the original grids until a reviewer establishes the coordinate transform and verifies changed regions. Two creator credits resolved. COCO 435242 still needs credit. |
| Controlled tiny-edit demonstration | A deterministic 12 × 12 copy-move on the first CMFD source changed 144 of 307,200 pixels (0.046875%). Lossless output and exact changed-pixel mask reproduced. | This constructed derivative stays in its source family. Independently reviewed natural tiny-edit enrollment is zero. |

The two acquisitions add 24 publisher/source media records across seven families. Including the controlled derivative and its source reference gives 27 expansion records and 26 distinct file digests. Together with Stage 1, the queue references 74 records. The selection was bounded by training archive order and permissive per-photo licenses. It cannot support a population-level estimate. The previous RAW controls remain prospective review candidates. The new COCO source renditions are paired photographic references whose benign status still needs review. [Traditional acquisition](research/phase5c/stage1b/v1/traditional.json) · [Modern acquisition](research/phase5c/stage1b/v1/modern.json) · [Mask checks](research/phase5c/stage1b/v1/mask-checks.json)

Only the corrected v1.1 BY partition was sampled from CMFD. Its publisher withdrew v1.0 following a source-license audit. MagicBrush's dataset license and the original photographers' terms are recorded separately. Six of seven new photo credits were recovered from item-specific Flickr responses. Rights and consent for an intended distribution still require review. BBC-PAIR's publisher requires a separate access process and source reconstruction from Open Images. No agreement was accepted. [CMFD release and licensing](https://huggingface.co/datasets/harshitajainn/coco-cmfd/blob/9d77efb01a19f6746422049bb2474e0f11a6677e/LICENSING.md) · [MagicBrush license](https://github.com/OSU-NLP-Group/MagicBrush/blob/main/LICENSE) · [BBC-PAIR access](https://github.com/bbc/PAIR) · [Item attribution ledger](research/phase5c/stage1b/v1/credits.json)

## Existing quarantine and overlap

Publisher EXIF corroborates camera make/model and contains capture timestamps for all four earlier RAW samples. Three include a populated serial-related field. Sensitive values remain local. The evidence does not resolve subject permission, device custody or publication history. Both legacy TGIF photo IDs still returned 404 through the photo-ID attribution lookup. Their attribution and the missing native-size original for 135561 remain open. The CG-1050 masks still need native geometry or independent retracing. No existing hold was cleared on metadata alone.

The combined screen reused the 235 historical fingerprints and found zero historical exact/perceptual candidates among the expansion imagery. It recorded eight within-intake candidate pairs involving new records. Source/derivative grouping keeps the controlled example and its original together. Item-level upstream training membership remains unknown. Public COCO-derived imagery warrants particular scrutiny because earlier detector training and development used COCO-derived pools. [Overlap ledger](research/phase5c/stage1b/v1/overlap.json) · [Prior evidence](research/phase5c/stage1b/v1/prior-evidence.json)

## Enrollment and custody

| Role | Eligible positive families | Eligible negative families | Unique admitted | Positive / negative deficit |
|---|---:|---:|---:|---:|
| Fit | 0 | 0 | 0 | 120 / 120 |
| Threshold selection | 0 | 0 | 0 | 120 / 120 |
| Candidate validation | 0 | 0 | 0 | 171 / 153 |
| Final, custodian-confirmed | 0 | 0 | 0 | 171 / 153 |

All six JPEG/PNG edit-size strata have zero independently reviewed positive families. The frozen protocol retains its variance-dependent spatial design floors and seed 2028. No custodian has confirmed an unseen final cohort. No designated final images or outcomes were accessed. [Enrollment dashboard](research/phase5c/stage1b/v1/dashboard.json) · [Frozen protocol](PHASE_5C_EVALUATION_PROTOCOL.md)

## Verification and human handoff

The complete suite passed **226 tests** including all 218 prior tests and eight additional targeted checks, with 122 warnings. The Stage 1 integrity verifier reproduced its 47 records and 74 transfers. Production configuration and model files matched v0.4.0.

The prospective workflow accepts native nonfinal camera files, rights evidence and capture history. It supports deterministic copy-move edits and importing authorized external AI edits with their working sources and generation settings. The prospective queue was empty at the freeze. The independent reviewer can start immediately with the four native CMFD pairs. The custodian must reconcile family links, exposure and rights, authenticate reviews, and hold any final material separately before enrollment. [Reviewer queue](research/phase5c/stage1b/v1/review-queue.json) · [Collection and custody handoff](research/phase5c/stage1b/v1/HANDOFF.md) · [Reproduction commands](research/phase5c/stage1b/v1/REPRODUCE.md)
