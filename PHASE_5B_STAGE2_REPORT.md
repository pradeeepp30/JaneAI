# JANE AI Phase 5B.2 development report

## Scope and decision

**Development only.** This stage evaluates offline leave-one-family-out (LOOCV) fusion policies, an isolated 64-case GPU compression/subsampling/double-JPEG/scale sweep, component-level spatial support rules, selective routing simulation, and a bounded CC0 donor-connected splice fixture. All MagicBrush observations remain same-domain development evidence; no independent calibration or final Phase 5C validation cohort exists yet. Production configs (`config/`) and inference models (`src/models/`) remain frozen against `v0.4.0`.

![Phase 5B.2 development results](research/phase5b2/v1/stage2-results.png)

## Offline LOOCV policy evaluation (17 MagicBrush families)

Each candidate policy was fit inside a 17-fold leave-one-family-out loop, learning empirical ranks, scalers, logistic weights, and a family-level 95% benign cutoff from the other 16 families only. Reference: [CV metrics](research/phase5b2/v1/cv-metrics.json).

| Policy | 500 JPEG Recall (FPR) | 500 JPEG AUC | 1024 JPEG Recall (FPR) | 1024 JPEG AUC | 500 PNG Recall (FPR) | 1024 PNG Recall (FPR) |
|---|---:|---:|---:|---:|---:|---:|
| `two_plus_jpeg` | 0.765 (0.000) | 0.938 | 0.941 (0.059) | 0.969 | 0.882 (0.000) | 0.824 (0.000) |
| `two` | 0.412 (0.000) | 0.931 | 0.706 (0.000) | 0.983 | 0.941 (0.059) | 0.941 (0.000) |
| `four` | 0.412 (0.000) | 0.934 | 0.588 (0.000) | 0.962 | 0.882 (0.059) | 0.941 (0.000) |
| `mean_rank` | 0.412 (0.000) | 0.962 | 0.529 (0.000) | 0.993 | 0.941 (0.059) | 0.941 (0.000) |
| `trufor_fitted` | 0.529 (0.000) | 0.889 | 0.118 (0.000) | 0.938 | 0.588 (0.059) | 0.235 (0.000) |
| `sofake_fitted` | 0.118 (0.000) | 0.869 | 0.706 (0.059) | 0.941 | 1.000 (0.000) | 1.000 (0.000) |
| `frozen` | 0.176 (0.000) | 0.830 | 0.471 (0.059) | 0.879 | 1.000 (0.059) | 1.000 (0.000) |
| `fused_opensdi` | 0.706 (0.412) | 0.630 | 0.235 (0.353) | 0.545 | 0.529 (0.118) | 0.529 (0.118) |
| `fused_sofake` | 0.000 (0.000) | 0.938 | 0.118 (0.000) | 0.976 | 0.941 (0.000) | 0.824 (0.000) |
| `trufor` | 0.647 (0.000) | 0.903 | 0.235 (0.000) | 0.934 | 0.588 (0.059) | 0.294 (0.000) |
| `sota_top` | 0.000 (0.059) | 0.637 | 0.059 (0.118) | 0.602 | 0.059 (0.059) | 0.059 (0.118) |
| `nuisance` | 0.000 (0.000) | 0.633 | 0.000 (0.000) | 0.644 | 0.059 (0.059) | 0.059 (0.059) |

On the JPEG arms, adding the JPEG indicator and interaction term (`two_plus_jpeg`) lifted LOOCV recall from `0.176` (`frozen`) to `0.765` (13/17, FPR `0.000`) at 500 px and from `0.471` (`frozen`) to `0.941` (16/17, FPR `0.059`) at 1024 px, while `nuisance` alone scored `0.000` recall at `0.000` FPR (AUC `0.633` / `0.644`).

## Isolated GPU compression, subsampling, double-JPEG, and scale sweep

Four evenly spaced families (`coco:140513`, `coco:75065`, `coco:253975`, `coco:399759`; 4 edits + 4 sources = 8 images per condition, 64 total) were evaluated one GPU model at a time on `NVIDIA GeForce RTX 3050 Laptop GPU` (`torch 2.2.2+cu121`). CAT-Net abstained on the 8 PNG inputs (`unsupported`). Reference: [GPU summary](research/phase5b2/v1/gpu-summary.json).

- **Stage 1 parity (`500-85-2-0` vs `500_jpeg`)**: Maximum absolute score difference across all 8 overlapping inputs was **`0.0`** for `trufor`, `sota_top`, `fused_opensdi`, and `fused_sofake`.
- **`fused_sofake` native logits**: Forward hook recorded `torch.float16` `cls_logits`; edit-minus-source mean score separation dropped sharply below JPEG quality 85 (`+0.985` at Q95, `+0.451` at Q85 4:2:0, `+0.048` at Q75), whereas 4:4:4 subsampling at Q85 preserved `+0.706` separation.

| Condition | TruFor (edit/src) | FUSED So-Fake (edit/src) | FUSED OpenSDID (edit/src) | DetectiveSAM (edit/src) | CAT-Net top1 (edit/src) |
|---|---:|---:|---:|---:|---:|
| `500-None-0-0` | 0.745 / 0.228 (4/4) | 1.000 / 0.198 (4/4) | 0.562 / 0.005 (4/4) | 0.866 / 0.811 (3/4) | unsupported |
| `500-95-2-0` | 0.545 / 0.253 (4/4) | 0.996 / 0.011 (4/4) | 0.450 / 0.011 (4/4) | 0.836 / 0.829 (3/4) | 0.331 / 0.038 (4/4) |
| `500-85-0-0` | 0.755 / 0.385 (4/4) | 0.710 / 0.004 (4/4) | 0.000 / 0.000 (3/4) | 0.897 / 0.749 (4/4) | 0.286 / 0.201 (4/4) |
| `500-85-2-0` | 0.760 / 0.367 (4/4) | 0.461 / 0.010 (4/4) | 0.860 / 0.645 (2/4) | 0.868 / 0.761 (2/4) | 0.268 / 0.199 (3/4) |
| `500-75-2-0` | 0.776 / 0.459 (3/4) | 0.050 / 0.002 (4/4) | 0.161 / 0.011 (4/4) | 0.692 / 0.775 (2/4) | 0.581 / 0.532 (3/4) |
| `500-75-2-1` | 0.785 / 0.453 (4/4) | 0.055 / 0.002 (4/4) | 0.100 / 0.310 (2/4) | 0.809 / 0.788 (2/4) | 0.469 / 0.515 (2/4) |
| `500-50-2-0` | 0.565 / 0.542 (3/4) | 0.203 / 0.002 (4/4) | 0.016 / 0.002 (2/4) | 0.782 / 0.780 (1/4) | 0.340 / 0.544 (2/4) |
| `384-85-2-0` | 0.256 / 0.212 (2/4) | 0.758 / 0.013 (4/4) | 0.149 / 0.882 (0/4) | 0.805 / 0.813 (2/4) | 0.166 / 0.091 (3/4) |

### Hardware telemetry (64-case GPU sweep)

| Model | Completed / Total | Median latency | P95 latency | Peak GPU allocated | Peak GPU reserved | Max RSS |
|---|---:|---:|---:|---:|---:|---:|
| `trufor` | 64/64 | 0.209 s | 0.239 s | 0.70 GiB | 0.78 GiB | 1.22 GiB |
| `fused_sofake` | 64/64 | 0.921 s | 0.941 s | 1.91 GiB | 2.03 GiB | 2.13 GiB |
| `fused_opensdi` | 64/64 | 0.372 s | 0.519 s | 1.91 GiB | 2.14 GiB | 2.10 GiB |
| `sota_top` | 64/64 | 0.177 s | 0.245 s | 0.47 GiB | 0.55 GiB | 2.37 GiB |
| `catnet` | 56/64 | 0.709 s | 1.020 s | 0.62 GiB | 0.67 GiB | 1.06 GiB |

## Selective routing simulation

Simulated deferring uncertain single-model `trufor_fitted` decisions (where `|score - cutoff| <= margin`) to `two_plus_jpeg` (`trufor` + `fused_sofake`), using measured median GPU latencies (`0.209 s` for TruFor, `1.130 s` for TruFor + FUSED So-Fake, `1.680 s` for all 4 frozen specialists). Reference: [Routing simulation](research/phase5b2/v1/routing-simulation.json).

| Arm | Strategy | Recall | FPR | Escalation rate | Mean latency |
|---|---|---:|---:|---:|---:|
| `500_jpeg` | `trufor_fitted_only` | 0.529 | 0.000 | 0.00 | 0.21 s |
| `500_jpeg` | `two_plus_jpeg_always` | 0.765 | 0.000 | 1.00 | 1.13 s |
| `500_jpeg` | `frozen_four_always` | 0.176 | 0.000 | 1.00 | 1.68 s |
| `500_jpeg` | `escalate_margin_0.15` | 0.706 | 0.000 | 0.47 | 0.64 s |
| `500_jpeg` | `escalate_margin_0.35` | 0.706 | 0.000 | 0.50 | 0.67 s |
| `1024_jpeg` | `trufor_fitted_only` | 0.118 | 0.000 | 0.00 | 0.21 s |
| `1024_jpeg` | `two_plus_jpeg_always` | 0.941 | 0.059 | 1.00 | 1.13 s |
| `1024_jpeg` | `frozen_four_always` | 0.471 | 0.059 | 1.00 | 1.68 s |
| `1024_jpeg` | `escalate_margin_0.15` | 0.412 | 0.000 | 0.21 | 0.40 s |
| `1024_jpeg` | `escalate_margin_0.35` | 0.588 | 0.000 | 0.29 | 0.48 s |

## Component-level spatial support (30 paired common JPEGs)

Evaluated at native map cutoff `0.5` with 8-connected components in oriented display coordinates across 18 edited and 12 authentic paired JPEGs. Reference: [Component pixels](research/phase5b2/v1/component-pixels.json).

| Policy | Edited Mean IoU | Edited Dice | Pixel Recall | Precision | Control Highlighted Area | False Regions / Control |
|---|---:|---:|---:|---:|---:|---:|
| `union` | 0.282 | 0.340 | 0.354 | 0.438 | 10.13% | 3.42 |
| `supported_components` | 0.242 | 0.289 | 0.292 | 0.738 | 2.27% | 0.33 |
| `support_4_0` | 0.242 | 0.289 | 0.292 | 0.738 | 2.27% | 0.33 |
| `support_4_0.1` | 0.161 | 0.193 | 0.206 | 0.752 | 1.20% | 0.42 |
| `catnet` | 0.210 | 0.264 | 0.247 | 0.425 | 8.80% | 0.83 |
| `trufor` | 0.192 | 0.227 | 0.227 | 0.472 | 1.63% | 3.08 |
| `max_rank` | 0.206 | 0.288 | 0.322 | 0.451 | 8.93% | 10.08 |
| `mean_rank` | 0.124 | 0.180 | 0.145 | 0.555 | 1.85% | 3.50 |
| `intersection` | 0.115 | 0.145 | 0.120 | 0.787 | 0.31% | 0.50 |

## Software splice fixture intake

Staged CC0 `coffee` and `chelsea` photos and constructed 24 px and 96 px splices with exact pixel-change masks under `data/phase5b2-intake/`. Historical duplicate screen checked `1635` unique historical files plus Stage 1 controls and found `0` matches. Status: `development only; published demo photos, unknown pretrained membership; constructed pixel differences`. Reference: [Acquisition manifest](research/phase5b2/v1/acquisition.json).

## Next gate before validation

1. Lock one prespecified candidate (`two_plus_jpeg` or calibrated selective routing) before accessing any independent validation cohort.
2. Collect at least 97 independent positive families and 59 independent benign families with cleared rights and reviewed masks before claiming population-level accuracy or calibration.
