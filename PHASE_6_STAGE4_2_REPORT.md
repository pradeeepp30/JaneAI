# Phase 6.4.2 • Cross-platform local-edit parity

**Release gate failed. Keep native Windows as the scientific reference.** All ten paired local review decisions agreed (three flagged). Six fused scores exceeded 0.0001. No image passed the joint detector and fusion score gate. No production precision, kernel, threshold, checkpoint, deployment, UI or session changes.

## Paired development replay

[Inputs and differences](performance/phase642/comparison.json) index the [Windows](performance/phase642/native.json) and [Linux](performance/phase642/linux.json) scores, fusion, latency and resource samples in identical order. Ten distinct Phase 5B development source IDs, five 500 JPEGs and five 500 PNGs, five sources and five edits. Selection anchored the prior failure, two human-related instructions and a faucet edit, then prioritized proximity to 0.5 where four cached scores existed. No verified tiny-mask or face eligibility claim. Closest measured native margin was 0.1384. No near-boundary guarantee or independent accuracy inference.

80 genuine detector calls, sequential, identical hashed bytes and pinned four-stream review profile 51298b2258ec8ac6. Production apply_edit_review and review threshold checked. Comparison covers the local branch only. No new end-to-end Deep API, whole-image, facial, CAT-Net or overall verdict comparison. Reused Phase 6.4.1 for the complete control. Its local scores reproduced at 0.3500928794 and 0.3502642693. Largest fused delta occurred on coco:253975 (0.3430304 versus 0.3407555).

|Stream|Scores over limit / 10|Max absolute score delta|Mean map MAE|Max pixel delta|
|---|---:|---:|---:|---:|
|OpenSDID|6|0.00121838|0.00322120|0.0919910|
|So-Fake|3|0.00181174|0.00009895|0.0102267|
|TruFor|0|0.000000209|0.0000000188|0.00000119|
|DetectiveSAM|6|0.00269783|0.00023561|0.0077955|
|Local fusion|6|0.00227495|—|—|

Raw anomaly arrays compared at matching shapes before visualization. MAE averaged equally across images. No registered map equivalence claim. Near-saturation logit amplification remains relevant but other streams also independently exceed tolerance.

## Projection diagnosis

Torch 2.2.2+cu121, CUDA 12.1, cuBLAS API version 120103 on both, cuDNN 8801 versus 8902. Same RTX 3050 Laptop, autocast on, TF32 off for both backends, FP16 reduced precision reduction allowed. [Hook](performance/phase642/projection.json) captured encoder.blocks3.0.mlp.fc1 on the control. Zero differing FP32 input, FP16 weight or bias elements. Output differed at 211,178/1,310,720 positions, MAE 0.0001941713, maximum 0.0078125.

[Native replay](performance/phase642/native-dispatch.json) and [Linux replay](performance/phase642/linux-dispatch.json) used the same saved native operands outside the encoder. Both dispatched aten::linear and aten::addmm with stable repeats. Linux reproduced the discrepancy without a convolution or attention call. Disabling reduced precision reductions on both sides eliminated the cross-platform difference at this layer by **changing Windows**. Linux still differed from default Windows at 211,178 positions. Explicit FP16 with reductions disabled also matched across platforms. FP32 diagnostic rounded to half still differed at 827 positions. No policy promoted. This isolates a reduction-sensitive GEMM path, without establishing the exact accumulator or vendor algorithm. CUDA kernel names were unavailable from the profiler. Matching API versions do not prove identical binaries. Prior cuBLASLt and Flash alternatives remain rejected.

## Resource budget

[Timings](performance/phase642/summary.json) in seconds, Windows / container. One load per stream, first predict then median of nine different subsequent images. Transfers include synchronized model placement. Prediction includes preprocessing and output conversion. OpenSDID first call includes instrumentation. No end-to-end speedup estimate.

|Stream|Load|First predict|Warm predict|Median transfer|
|---|---:|---:|---:|---:|
|OpenSDID|17.54 / 56.39|1.99 / 16.37|0.780 / 0.370|8.538 / 1.241|
|So-Fake|104.33 / 44.23|1.53 / 3.69|0.761 / 0.379|6.215 / 0.917|
|TruFor|15.37 / 2.17|2.58 / 1.22|0.810 / 0.394|1.255 / 0.215|
|DetectiveSAM|17.07 / 2.35|3.17 / 1.19|0.922 / 0.236|0.633 / 0.226|

Phase 6.5 probes sampled after prediction. Peak allocated GPU memory 2,049,798,656 bytes on both. Linux sampled RSS reached 3,007,000,576 bytes. Cgroup peak reached its 6.5 GiB limit, 36,517 max events at last sample, 956,166,144 bytes swap then, zero OOM kills. Linux FUSED load read counters increased by 7.16 and 4.37 GB respectively. Checksum times were 6.69 and 14.44 s within those loads. Verification timing was instrumented only for FUSED. Other initialization includes construction, deserialization and casting. Host load and paging confound the comparison.

**Accepted for offline measurement only** — one loaded detector across ten images, offload per image and evict between streams. This uses two ConvNeXt constructions across ten pairs. No cross-tenant cache. Reject checksum bypass, retaining both heavy variants, or sharing a mutable backbone across variants with different memory formats. Container low-memory mode still reconstructs on each request. Previous 75.266 s repeat Deep remains the reference. No demonstrated production latency improvement. Next isolate DetectiveSAM and investigate bounded immutable backbone reuse on a host with measured headroom before another full API sweep.

## Reproduction

Use the existing offline venv and CUDA image with the verified read-only checkpoint volume. Run from the repository root in PowerShell, with all other GPU workers stopped. The harness prints a temporary directory containing development images, activations and arrays. Keep it private, use only the aggregate JSON for sharing and delete the temporary files after comparison.

    $env:OMP_NUM_THREADS='4'
    python -m scripts.phase642
    $d = Read-Host 'Temporary directory printed above'
    python -m scripts.compare642 $d
    python scripts/dispatch642.py "$d/native.npz"
    docker run --rm --network none --gpus 1 --read-only --tmpfs /tmp -v "${d}/native.npz:/work.npz:ro" -v "${PWD}/scripts/dispatch642.py:/app/d.py:ro" jane-api:cuda-local python d.py /work.npz
    python -m pytest -q (Get-ChildItem tests/test_phase6*.py).FullName tests/test_core_runtime.py

**PASSED** — Phase 6 and core runtime regressions using temporary case and vault paths, 45 passed with one Windows Flash Attention warning in 322.59 s. PowerShell initially passed a literal wildcard and collected no tests. The expanded command above succeeded. Git whitespace and v0.4.0 model/config comparisons passed. Full historical suite and frontend rebuild were not repeated. Temporary benchmark copies and activations were removed after comparison.
