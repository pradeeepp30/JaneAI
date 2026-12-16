# Independent enrollment audit

| Required cohort | Available evidence | Needed for admission |
|---|---|---|
| Authentic camera controls | Earlier probes, duplicate texture/photo screens and new TGIF training originals | Per-item attribution, source/camera identity, original processing history, duplicate and known training-overlap checks |
| Fully synthetic origin | Consumed synthetic probe and frozen worker | Licensed outputs with generator, weights/version, prompt/seed lineage and camera controls sampled for the same content strata |
| Traditional local edits | Historical CASIA, IMD and other probes; family metadata incomplete | Rights-cleared original, edited native bytes, donor linkage and reviewed masks; investigate the publisher's realistic tampering collection and review its rights before admission |
| Modern generative local edits | TGIF publisher training catalogs and bounded spliced SD2 sample | Aligned source crop, exact edited derivative, donor/context review, independent mask review and per-item license attribution |
| Facial integrity | Consumed historical faces grouped by recorded identity | Documented rights/consent scope, identity and source-video groups, face eligibility, manipulation ground truth and independent camera controls |
| Natural tiny edits | One historical JPEG edit below 1%; none on six primary PNG positives | Blinded human-verified changed regions, native masks, boundary adjudication and separately powered independent source families |

The new acquisition used only the publisher's training catalog and bounded prefixes of training archives. It produced 24 source, edit and mask member records from 17 source IDs, plus eight links from edited members to four exact publisher mask members. Dimensions matched on all eight links. The two edited source IDs were absent from the staged original subset. An inpainting request mask still needs pixel-reference review. No predictions were obtained on intake assets. The publisher distributes TGIF under CC BY-SA 4.0 and describes COCO source licensing; the project must resolve attribution for the particular originals before reuse. [Publisher documentation](https://github.com/IDLabMedia/tgif-dataset/tree/fc5c557bd1a2d49a5dabc3676a54cfc44798f4ea) · [Intake and overlap record](intake.json)

The original training catalog contains 2,440 rows but only 1,558 distinct source IDs. Four known IDs intersect earlier COCO-derived development families. No staged member produced a candidate match against 235 historical exact/perceptual image records under the bounded screen. That screen cannot establish absence from detector pretraining. A per-item admission dossier must connect source and donor, original photos and variants across datasets before allocating roles. Preserve the staged source, edit and mask names, digests, and publisher reference even for rejected cases. Fetch exact matching originals for the two edited families, verify native dimensions and crop transforms against publisher metadata, then obtain a second mask review. [Publisher training package](https://github.com/IDLabMedia/tgif-dataset) · [Traditional-edit source for rights review](https://pkorus.pl/downloads)

| Independent role | Admitted connected families | Gate |
|---|---:|---|
| Fit | 0 | Await independent labeled and rights-reviewed enrollment |
| Threshold selection | 0 | Await disjoint controls and positives |
| Candidate validation | 0 | Await disjoint representative families and frozen fit |
| Final evaluation | 0 provisioned | Separate custodian and numerical lock required |

No paid access, restricted agreement acceptance or final collection access occurred. Locally staged media remain under the ignored data directory.
