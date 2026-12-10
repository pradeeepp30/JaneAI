# Phase 5B.3 registration v1 — Region-Level Spatial Evidence Fusion

## Scope and scientific boundary

Development only. All Phase 5B.3 evaluations operate on previously consumed development cohorts (`data/hybrid_probe/manifest.csv`, `data/phase5b2-intake/`) and explicitly tagged derived compression variants. No independent calibration cohort, independent validation cohort, or sealed Phase 5C final-test set is accessed or claimed. Production configurations (`config/`), production model wrappers (`src/models/`), and existing Phase 5B.1 / 5B.2 artifacts remain frozen against `v0.4.0`.

## Research hypotheses (RQ1–RQ10)

1. **RQ1**: Bounded region-level component support preserves detector-specific evidence better than strict pixel intersection while suppressing isolated false alarms better than binary union.
2. **RQ2**: Region-level fusion improves per-image IoU and pixel recall at matched benign highlighted-area budgets (`<= 1%`, `<= 2%`, `<= 5%`).
3. **RQ3**: Genuine TruFor pixel reliability improves component selection over unweighted support (negative results retained if unweighted outperforms).
4. **RQ4**: Explicit region graph edges (pixel overlap, containment, bounded normalized proximity) represent complementary evidence without uncontrolled transitive merging.
5. **RQ5**: Combining RGB/DCT (`CAT-Net v2`), noiseprint (`TruFor`), semantic MoE (`FUSED So-Fake`), and SAM2 (`DetectiveSAM`) improves localization on small edited regions (`<1%` and `1–5%` area strata).
6. **RQ6**: JPEG quantization and subsampling suppress individual spatial streams asymmetrically; region-level complementarity degrades below JPEG quality 75.
7. **RQ7**: Missing-evidence-aware fusion handles non-JPEG inputs (`CAT-Net` unsupported) without replacing missing maps with zeros or fabricating multi-detector consensus.
8. **RQ8**: Transparent per-region evidence categories (`complementary_support`, `strong_single_stream`, `conflicting_or_weak`, `insufficient_evidence`) expose detector provenance and uncertainty without inventing probabilities.
9. **RQ9**: At matched benign false-alarm ceilings, at least one Pareto-efficient region fusion policy improves over the strongest eligible single detector on consumed development cohorts (subject to independent validation).
10. **RQ10**: CPU-only connected-component extraction and bounded region-graph construction add < 100 ms median postprocessing overhead on consumer hardware (`i5-12450H` / 16 GB RAM).

## Cohorts and size strata

- **Cohort 1 (`paired_jpeg`, n=30)**: 18 edited JPEGs (CASIA v2, IMD2020 mirror, AutoSplice) + 12 authentic JPEGs (CASIA v2, Benign JPEG + resize) with aligned ground-truth masks/controls.
- **Cohort 2 (`cross_format_gt`, n=42)**: Cohort 1 + 12 CocoGlide PNGs (6 edited + 6 authentic), testing missing-evidence handling when `CAT-Net` reports `unsupported_format`.
- **Cohort 3 (`availability_all`, n=48)**: Full `hybrid_probe` including 6 `GPT-Image-1` PNG edits without pixel ground truth (tracked for format eligibility and execution status only; excluded from IoU).
- **Cohort 4 (`compression_spatial`, n=24)**: 4 `hybrid_probe` JPEGs (2 edited with publisher masks: AutoSplice + CASIA; 2 authentic controls) evaluated across `original`, `Q95 (4:2:0)`, `Q85 (4:4:4)`, `Q85 (4:2:0)`, `Q75 (4:2:0)`, and `Q50 (4:2:0)`.
- **Cohort 5 (`software_splice_fixture`, n=4)**: CC0 `coffee`/`chelsea` + constructed 24 px (`0.36%` area) and 96 px (`5.76%` area) exact pixel-diff fixtures (explicitly labeled as controlled software development checks, not natural semantic edits).
- **Area strata (fraction of oriented image pixels)**: `tiny (<1%)`, `small (1% to <5%)`, `medium (5% to <15%)`, `large (>=15%)`.

## Predefined candidate grid

No threshold tuning on test outcomes. All continuous maps use `cv2.INTER_LINEAR` for display alignment, binary masks use `cv2.INTER_NEAREST`, baseline mask cutoff is fixed at `0.5`, and component extraction uses 8-connectivity (with 4-connectivity run separately as an ablation).
## Fixed ablations and analysis conventions

Before scoring the candidate grid, register two extra diagnostic arms on the TruFor/CAT-Net pair. Add a 16-pixel endpoint minimum to the symmetric 20% rule. In the proximity arm, retain the symmetric rule and also retain the two original masks of directly adjacent bounding boxes within 0.005 display diagonals when both endpoints have at least 16 pixels and mean response at least 0.60. Never paint the gap. Compare 4- with 8-connectivity at fixed symmetric support. Compare adding So-Fake alone, DetectiveSAM alone and all available specialists. The two FUSED checkpoints share an architecture and may provide correlated support.

Compression uses the first matching manifest entry in each of four strata, retains oriented dimensions, and fixes subsampling as recorded per condition. The original arm is counted once per matched comparison. References describe the parent edit coordinates. JPEG coding changes benign pixels throughout a derivative. Do not interpret the edit mask as a byte-difference mask. Measure fixed policies at each condition without fitting a quality router.

Use macro per-image metrics. At each mean benign-area ceiling rank only methods covering all controls and edits in that cohort. Show the unconstrained results too. Use paired differences by known source family only for uncertainty, retaining unknown families as descriptive rows. Treat all cohorts as previously consumed development material. The published fixture percentages in the planning notes are approximate and must be replaced by measured oriented mask fractions.
