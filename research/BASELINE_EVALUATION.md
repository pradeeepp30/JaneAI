# Frozen development baseline

Primary experiment 4bd45bb1a59a71d9212e9d27ad75fd1cf0a2266a37e028c83d816befa364b434. The experiment record contains launch-time source hashes, model profiles and input digests. Later packaging or admission-check changes can produce a new ID.

| Original inputs | Requested | Correct / decided | Interpretation |
|---|---:|---:|---|
| B-Free / DDA on origin | 8 each | 8/8 each | Two generated and two photographic inputs per generator stratum. |
| Community Forensics on origin | 8 | 6/8 | Separate whole-frame forward pass. |
| Worker origin | 8 | 7/7 | One abstention. Seven correct per eight eligible. |
| Quick Scan final verdict | 8 | 0 decisions | Coverage 0/8. Conditional accuracy undefined. Worker recorded preliminary whole-image evidence. |
| Fitted integrity assessment | 16 | 8/16 | Two true positives, six true negatives, eight false negatives, zero false positives. |
| GenD PE and CLIP on face frames | 4 each | 3/4 each | Two real and two manipulated. Too few frames to rank checkpoints. |
| SigLIP v1 / ViT v2 / ashish-001 | 4 each | 0/4, 1/4, 1/4 | Each executed on detected regions. |
| Worker facial integrity | 4 | 0 decisions | Four inconclusive assessments. |

Across 423 archived feature rows the frozen combined-stack score reproduced the archived score within absolute tolerance 1e-12. The historical fixed 0.5 score cut yielded 84/90 correct on face frames, 110/114 on the synthesis probe and 31/32 on viral images. These scores omit subsequent review gates.

On the 90 face frames from 45 recorded source groups, the paired accuracy difference of combined versus GenD PE was +3.33 percentage points (exploratory family-bootstrap 95% interval −1.11 to +7.78). Combined versus GenD CLIP was +2.22 points (−3.33 to +7.78). Few discordant groups and unresolved training overlap limit interpretation. The historical calibrated face ensemble measured Brier 0.0571 and ten-bin ECE 0.0854 on these 90 frames.

## Localization and robustness

On archived AutoSplice positives (six), mean displayed-map IoU at 0.5 was 0.448 for CAT-Net, 0.206 for TruFor and 0.156 for their binary intersection. For six CASIA positives the corresponding means were 0.174, 0.345 and 0.176. For six IMD mirror positives they were 0.007, 0.025 and 0.013. Six CocoGlide positive maps gave TruFor 0.128 mean IoU. CAT-Net lacked compatible original JPEG data there. Each mean weights images equally. Archived binary masks use Phase 3's >127 convention. The separate strict evaluator supports explicit ignore values. The intersection calculation resizes threshold membership with nearest neighbor. Individual continuous responses use bilinear interpolation.

In 64 paired origin transformations, B-Free changed two hard decisions and DDA changed one. The origin assessment changed abstention status 12 times. In a separate two-image CASIA experiment with aligned geometry, the edited example's TruFor IoU fell from 0.914 on the original to 0 after halving dimensions. The edited region still occupied 5,002 mask pixels. The same example retained IoU 0.779 after JPEG quality 50. These are paired observations on one edit.

## Reproduction

Run from the repository root in the existing Python environment. Run heavyweight steps sequentially. Replace RUN with the experiment folder printed by the development worker.

```text
python -m scripts.scientific_leakage
python -m scripts.phase5_run
python -m scripts.scientific_followup RUN
python -m scripts.scientific_spatial
python -m scripts.scientific_archive
python -m scripts.summarize_scientific RUN
python -m scripts.scientific_figures RUN
```

The worker resumes completed sample/variant files when the experiment identity matches. Task and per-stratum options bound GPU work. The output admission budget defaults to 512 MiB. Runtime includes worker processing and excludes the web client. Figures use recorded observations. Margin-ranked selective curves are exploratory rankings. Their ordering requires independent validation before deployment.
