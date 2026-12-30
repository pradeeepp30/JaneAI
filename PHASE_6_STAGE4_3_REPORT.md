# Phase 6.4.3 • Precision standardization

**FAIL — retain frozen Windows.** No release, threshold, weight, fusion, precision, service or UI change. No new approval requested. The 6.4.2 baseline remains 10 development families, six fused failures, maximum drift 0.00227495. This is a targeted screen, not ten new paired runs.

## Protocol

Selected archived index 7 (coco:122896, 500 PNG source) because all three nonzero-weight streams exceeded 0.0001. Matched input SHA-256 and decoded pixel hashes. Replayed real detectors sequentially offline, profile 51298b2258ec8ac6. The unchanged fusion skips zero-weight TruFor. No new TruFor or whole-image inference. The review score is a normalized margin. Trace instrumentation skips scripted modules and compares ordered leaf tensors, so first differences bound the location rather than proving an upstream library defect.

[Windows](performance/phase643/native.json) and [Linux](performance/phase643/linux.json) both reported PyTorch 2.2.2+cu121, CUDA runtime API 12010, driver API 13050 and cuBLAS 120103. cuDNN 8801 vs 8902 remains unmatched. Installed Linux packages were CUDA runtime 12.1.105, cuBLAS 12.1.3.1 and cuDNN 8.9.2.26. No compatible matching cuDNN pair was established offline. No binary replacements. TF32 off, FP16 autocast, CUBLAS_WORKSPACE_CONFIG=:4096:8. Default permitted reduced FP16 reductions. Standard disabled them. This flag restricts reduction choices without measuring internal accumulator precision. Strict deterministic additionally requested deterministic algorithms.

## First observed differences

* [DetectiveSAM](performance/phase643/boundaries.json) record 6, block 0 attention output entering proj. Matched QKV. [Isolated replay](performance/phase643/attention.json) reproduced both original hashes. Windows selected efficient SDPA, Linux Flash. 1,094/1,835,008 elements differed, MAE 8.224e-9, max 0.00048828125. Forcing efficient attention gave exact Windows agreement at this operation. Math also matched between platforms but changed Windows. Neither proves end-to-end parity.
* [So-Fake](performance/phase643/sofake-prefix.json) record 367. Linux loaded the pinned encoder strictly without constructing the unused downstream ConvNeXt. All 367 preceding records matched the full Windows trace including FP32 [1,1024,320] input to encoder.blocks3.0.mlp.fc1. FP16 [1,1024,1280] output differed. Same boundary as prior OpenSDID. Disabling reduced reductions did not change that Linux output. Isolated FP32 projections also had distinct hashes. Native FP32 vs AMP maximum absolute difference 0.003089. No vendor kernel or cuDNN causal claim.
* Strict determinism failed on both DetectiveSAM runs at cumsum_cuda_kernel. No warn-only fallback. Both Windows FUSED deterministic scores matched their reduction-disabled counterparts. Reject as a complete profile.

## Candidate screen

[Paired scores and raw anomaly map errors](performance/phase643/comparison.json). Windows control scores exactly reproduced the archived reference. Standard versus default Windows follows. Times are individual resident-model calls excluding load and transfer. No speedup inference.

|Stream|Default|Standard|Map MAE|Seconds default / standard|Standard peak allocated / sampled RSS, GB|
|---|---:|---:|---:|---:|---:|
|DetectiveSAM|0.68020254|0.67968041|0.00022687|0.330 / 0.168|0.530 / 2.191|
|So-Fake|0.24712338|0.24630664|0.00004348|0.272 / 0.273|2.074 / 2.035|
|OpenSDID|0.98862445|0.98842502|0.0000000383|0.915 / 0.743|2.074 / 0.806|
|Fusion|0.23678578|0.23637211|—|—|—|

All three raw reference deltas and fused delta 0.000413675 fail the unchanged 0.0001 gate. No local review flip. DetectiveSAM cross-platform raw drift improved from 0.000486672 to 0.000035465, map MAE from 0.00020887 to 0.00020255. This does not rescue reference failure.

## Sensitivity and limitations

[Cached single-stream substitutions and synthetic boundary probes](performance/phase643/sensitivity.json) use unchanged production mathematics. Across a 0.000002 input span, OpenSDID around 0.5 moved fusion by 7.83e-8 versus 0.002814 near 0.99999. Straddling the So-Fake specialist cutoff moved the margin by 0.02936 and flipped review. The synthetic stack boundary flipped even at 0.00008941 output drift. Require decision equality separately. Synthetic cases are arithmetic diagnostics only. No accuracy or localization quality claim. No configuration qualified for fresh families, end-to-end testing or promotion.

Linux standard results are partial. So-Fake raw drift fell from 0.000816733 to 0.000136003, still **FAIL**. Map MAE fell from 0.00003934 to 0.00001208. Linux standard DetectiveSAM and So-Fake calls took 0.958 and 0.345 s, peak allocated GPU 0.530 and 2.074 GB, sampled RSS 1.573 and 1.545 GB. These are individual timing samples under thermal pressure. The initial Linux full trace was stopped at 91 C. After cooldown the isolated encoder probe succeeded. A guarded retry interrupted loading and a compact run completed So-Fake before the 86 C cutoff during OpenSDID. No Linux standard OpenSDID or fused score. Archived Linux default fusion 0.23637847 is historical only. No missing scores substituted. Stop here because both reference and cross-platform gates already failed.

## Reproduction and checks

Use the offline venv, existing CUDA image and provisioned read-only checkpoint volume with other GPU work stopped. The scripts print a private scratch directory. The guard waits for cooling and terminates the diagnostic on high temperature. Use only the scratch directory generated for this run. Commands from the repository root in PowerShell follow.

    python -m scripts.phase643
    $d = Read-Host 'Scratch directory printed above'
    python -m scripts.compare643 $d
    python -m scripts.replay643 $d
    python -m scripts.runprefix643 $d
    python -m pytest -q tests/test_phase643.py tests/test_phase642.py tests/test_phase641.py tests/test_phase65.py
    git diff --check
    git diff --quiet v0.4.0 -- config src/models

If interrupted after Linux DetectiveSAM, comparison supports partial records. The encoder diagnostic requires the native So-Fake trace. After that diagnostic the compact Linux resume command below skips completed detectors and omits expensive FUSED hooks and deterministic repeats. Re-run comparison after any completed work. No further GPU runs are required for this rejection. Remove temporary image, maps and activations after use.

    python -c "from scripts.phase643 import linux,Path;linux(Path(r'$d'))"

PASSED — nine targeted tests, whitespace and production model/config comparisons. Full historical suite and browser tests not run. No Phase 5C access, new dependencies, public deployment or production changes. Future work requires a thermally stable host and a candidate that preserves native outputs before expanded evaluation.
