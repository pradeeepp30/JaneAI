# Phase 5C.1 — Independent dataset acquisition and governance

**Decision. Phase 5C.2 is blocked.** The bounded acquisition added 19 media files (55,641,596 bytes) and reused 28 TGIF records. All 47 are in quarantine. Their 25 provisional connected groups are an intake count. Zero independent families have been admitted to any role.

| Acceptance gate | Result |
|---|---|
| Governance infrastructure | Public intake, byte verification, duplicate screening, grouping, review queue, deterministic role allocation, enrollment accounting and offline replay implemented. Independent sign-off remains a human operation. |
| Legitimate bounded acquisition | Completed for the accessible batch. Both TGIF source identities were linked; one native-size source and both photo credits remain unresolved. |
| Independent fit and threshold cohorts | Blocked. Both roles have zero positive, negative and unique families. |
| Independent validation | Blocked. Zero families. |
| Final custody and enrollment | Unconfirmed. No independent custodian, signed commitment or provisioned final collection. Zero confirmed families. |

## Audit and acquisition

Stage 7 verified 66 digests and 41 candidate contracts. The 207-test baseline passed before new tests were added. The audit recorded 163,888,984,064 free bytes. Selection prioritized public source bytes, attributable licenses and checkable parent/edit relationships on CPU. No detector ran on intake media. Raw assets, EXIF and archive fragments are under ignored local data paths. The frozen Phase 5C protocol governs release. [Frozen protocol](PHASE_5C_EVALUATION_PROTOCOL.md) · [Source decisions and primary documentation](research/phase5c/stage1/v1/sources.json)

| Batch | New / reused items | Evidence and admission barrier |
|---|---:|---|
| raw.pixls.us | 4 / 0 | Canon EOS 7D, Olympus E-P3, Nikon D40X and Leica D-LUX RAW samples. Each matched the publisher SHA-256 and item-level CC0 declaration. Hash screening used embedded JPEG previews. Sample provenance, physical device, subject/scene and processing histories still require adjudication. These RAW files cannot supply native JPEG/PNG spatial enrollment. |
| CG-1050 v2 | 12 / 0 | Four original/copy-move/mask triplets, source IDs 16–19. Versioned publisher spreadsheet and ZIP member CRCs establish pairing. All four binary masks differ in size from their corresponding images. The first is 562 × 647 for a 3456 × 4608 image. Resizing would assume an unverified coordinate transform. |
| TGIF training and underlying photos | 3 / 28 | Reused 24 archived members and four distinct linked prompt masks. Acquired two COCO 640 × 480 JPEG renditions and one Flickr 1024 × 768 source JPEG. Eight edited derivatives belong to two sources. |

COCO ID **135561** links to Flickr photo 123820091 under CC BY-NC 2.0. The publisher-linked large JPEG returned HTTP 404. Its COCO rendition preserves an identifiable source but lacks the 1024 × 768 pixels used in the edit. ID **173008** links to Flickr photo 1157171906 under CC BY-SA 2.0. Its large JPEG matches the recorded full-frame crop geometry. For four associated edits, exact RGB comparison found 412–521 differing pixels outside the white prompt area. This establishes that treating the prompt as an exact change boundary would be incorrect for these comparisons. It does not identify the semantic edit boundary. Neither photo yielded a verified creator credit; exact TGIF archive originals are also unconfirmed. The 5.65 GB compressed original archive was outside the selected bounded transfer. [COCO records, URLs and digests](research/phase5c/stage1/v1/coco-lineage.json) · [Native geometry and pixel checks](research/phase5c/stage1/v1/mask-audit.json)

The discovery registry distinguishes source availability, photo rights, mask provenance and detector exposure. CAT-Net documents training on CASIA v2, IMD2020, TampCOCO and CompRAISE. TruFor also identifies overlapping source pools. A different encoding or published benchmark split cannot establish independence. FaceForensics++ needs separate access and subject/video linkage. GenImage has additional use terms. Neither track gained admitted families. The priority for new controls is prospectively sourced camera imagery with device and scene records. For tiny edits, obtain native paired bytes, operation history and a second blinded boundary review. [CAT-Net training documentation](https://github.com/mjkwon2021/CAT-Net) · [TruFor training documentation](https://github.com/grip-unina/TruFor/blob/main/TruFor_train_test/README.md)

## Governance and enrollment

SHA-256 identifies source bytes. The historical screen compared eligible image content to 235 distinct archived fingerprints and found zero matches by SHA or perceptual Hamming distance ≤6. There were 29 candidate pairs within this intake, all within already linked source IDs. Masks were excluded from perceptual scene matching. Four known COCO IDs overlap the broader TGIF source catalog and prior development. Item-level upstream membership remains unknown. Similarity screening cannot establish independence. The component graph connects documented sources, donors, derivatives, people and scenes. Missing identifiers and unreviewed images stay in quarantine. [Overlap ledger](research/phase5c/stage1/v1/overlap.json) · [Item rights](research/phase5c/stage1/v1/rights.json) · [Review queue](research/phase5c/stage1/v1/admission.json)

| Local integrity role | Positive admitted / required | Negative admitted / required | Unique admitted |
|---|---:|---:|---:|
| Fit | 0 / 120 | 0 / 120 | 0 |
| Threshold selection | 0 / 120 | 0 / 120 | 0 |
| Candidate validation | 0 / 171 | 0 / 153 | 0 |
| Final evaluation, confirmed by custodian | 0 / 171 | 0 / 153 | 0 |

For JPEG and PNG separately, all three edit-area strata (<1%, 1–5%, >5%) have zero admitted positive families. The frozen spatial planning scenarios require 88 or 349 positive families per format depending on the assumed paired variance. A tiny-edit claim needs its own precision plan and blinded reference review. Seed 2028 and the protocol targets are preserved. A family contributing both source and edit can count once in each class but only once in the unique count. Research-inspected components are ineligible for the blind final collection. [Counts and deficits](research/phase5c/stage1/v1/enrollment.json) · [Custodian handoff](research/phase5c/stage1/v1/CUSTODY.md)

## Verification and handoff

The complete Python suite passed **218 tests with 122 warnings** in 87.14 seconds, including the 207 baseline tests and 11 targeted governance tests. Dependency checking passed. The production configuration/model comparison against v0.4.0 and Git whitespace checks passed. This phase changed research code and documentation only. Frontend build and typecheck were outside the conditional verification requirement.

Use the verifier to recompute asset and transfer digests and independently regenerate governance outputs from the pinned local sources. Original-file SHA-256, member CRCs, publisher digest claims, family identity and custodian approval are distinct evidence. The unsigned local package seal supplies integrity; independent review and custody still require named people. [Reproduction commands](research/phase5c/stage1/v1/REPRODUCE.md) · [Versioned integrity manifest](research/phase5c/stage1/v1/integrity.json)
