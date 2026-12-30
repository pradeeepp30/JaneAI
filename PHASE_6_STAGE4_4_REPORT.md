# Phase 6.4.4 • Numerical runtime audit and thermal stabilization

**FAIL — numerical release. BLOCKED — GPU work until the owner confirms cooling is resolved.** Keep native Windows as the frozen scientific reference. No new inference, driver probe, GPU workloads, private cases or Phase 5C data. No dependency, model, policy, UI or production changes. Cooling itself has not been verified.

## Runtime inventory — PASS within CPU-only scope

[Windows](performance/phase644/native.json), [Linux CUDA wheel](performance/phase644/cuda.json) and [Linux CPU control](performance/phase644/cpu.json) record import-time module mappings, on-disk SHA-256, build settings, package metadata and image IDs where applicable. Each was a separate isolated Python process. Containers ran with runc, no device passthrough, network or model mounts. CUDA was masked and PyTorch reported no initialized CUDA context. File hashes identify current disk files backing mapped paths, not memory contents or retroactive proof of the binaries loaded in earlier jobs.

|Property|Windows|Linux CUDA image|
|---|---|---|
|Python / compiler|3.12.1 / MSVC 192930151|3.12.12 / GCC 9.3|
|Torch / source|2.2.2+cu121, 39901f2295|same|
|Archived runtime / driver API / cuBLAS|12010 / 13050 / 120103|same|
|Archived cuDNN|8801|8902|
|Import mappings|cuBLAS, Lt, runtime, cuDNN and split DLLs|cuBLAS, Lt, runtime, cuDNN entry library. Split libraries present but unmapped at snapshot|

Same API integers and Git revision do not guarantee identical binaries, kernel catalogs or accumulation order. The installed Linux wheel requires CUDA runtime 12.1.105, cuBLAS 12.1.3.1 and cuDNN 8.9.2.26. No supported drop-in cuDNN 8.8.1 substitution established. Exact historical Lt API/build, GEMM algorithm IDs, live inference module paths and GPU instruction-level accumulator type are unavailable. No inference of Lt dispatch from a loaded library.

Both imports permitted Flash, efficient and math SDPA and FP16 reduced reductions. Autocast was off before inference, CUDA autocast dtype FP16, matmul TF32 off and cuDNN TF32 on. The archived detectors used AMP with both TF32 flags off. The 6.4.3 workspace was :4096:8. Both isolated CUDA builds accepted no-Flash and efficient-only flag contexts and restored the defaults. Kernel execution under these new probes was NOT RUN. The CPU image imported 2.2.2+cpu and cannot validate CUDA dispatch.

## CPU replay — PASS reconstruction, FAIL parity

[Audit and input hashes](performance/phase644/audit.json). Phase 6.4.1 matched control, two Deep runs per setting against the same archived Windows control. Detector states and recorded decisions matched in all six. Unscored CAT-Net retained map-only semantics, both GenD streams were inapplicable. Used the completed retry archive for Lt disabled. Excluded the interrupted poll.

|Archived Linux setting|Local fused absolute drift|So-Fake absolute drift|Gate|
|---|---:|---:|---|
|Default|0.000171390|0.000025563|FAIL fusion|
|Lt disabled|0.000033546|0.000153728|FAIL raw|
|Lt and Flash disabled|0.000016605|0.000153728|FAIL raw|

Recomputed all 20 local fusion values across ten Phase 6.4.2 families within 1e-12 of the archive. All ten review decisions agreed, six fused deltas exceeded 0.0001, maximum 0.002274954, zero pairs passed all score checks. Full job eligibility for this local-only series is unavailable. The archived index and hashes were used without opening images. Largest one-stream substitutions moved fusion by 0.00195919 for OpenSDID, 0.00047627 for So-Fake, 0.00030063 for DetectiveSAM and zero for TruFor. These are nonlinear counterfactuals on stored scores.

Replayed all four 6.4.3 synthetic arithmetic probes. A 0.000002 OpenSDID span moved the margin by 0.0000000783 at midpoint and 0.002814 near saturation. Crossing the So-Fake specialist cutoff moved it by 0.02936. Crossing the stack boundary flipped review despite 0.00008941 margin drift. Require identical decisions even inside tolerance. No accuracy claims.

## Ranked findings and remedies

1. **FUSED GEMM dispatch — strongest unresolved blocker.** [OpenSDID](performance/phase642/projection.json) matched input, weight and bias, then differed at 211,178/1,310,720 outputs of encoder.blocks3.0.mlp.fc1. Standalone addmm reproduces the difference. Disabling reduced reductions aligned platforms by moving Windows. [So-Fake](performance/phase643/sofake-prefix.json) matched 367 records up to the same projection. Linux output was unchanged by disabling reductions there. Isolated FP32 hashes also differed. Kernel selection or reduction order is plausible, exact vendor cause unresolved. Prioritize BLAS dispatch identification in a verified isolated build. Reject global precision changes and blind library replacement.
2. **DetectiveSAM SDPA — confirmed first local cause.** [Trace](performance/phase643/attention.json) shows identical QKV and efficient Windows versus Flash Linux dispatch. 1,094 elements differed. Efficient-only matched the Windows operation exactly. This is the best scoped attention candidate, with no proof of whole-detector parity. Math changed Windows. Do not generalize this remedy to FUSED.
3. **Fusion sensitivity — confirmed amplifier.** Preserve the mathematics. The [standard candidate](performance/phase643/comparison.json) moved Windows fusion by 0.000413675. Linux standard So-Fake missed at 0.000136003. Linux standard OpenSDID and fusion remain unavailable. Strict deterministic DetectiveSAM failed on CUDA cumsum. Reject these profiles.
4. **cuDNN mismatch and thermal pressure — secondary hypotheses.** Neither establishes the cause of the isolated addmm mismatch. Heat threatens repeatability of timings and completion. The previous 91 °C interruption and subsequent guard stops stand. No new thermal measurement or supported replacement build was established.

## Fallback proposal — NOT IMPLEMENTED

Keep loopback-only Next, authentication, tenant authorization, persistent queue, audit, case DB and vault authority in container services. A single isolated Windows worker pulls one short-lived lease over a host-loopback-only mutually authenticated broker. No public listener or shared vault mount. Bind lease, opaque tenant scope, input digest, profile and worker revision to a one-use nonce and deadline. Stream only authorized bytes into bounded transient memory. Use pinned read-only offline models and the unchanged Windows inference path. Disable the concurrent container GPU worker. The broker checks sizes, digests, lease ownership and output schema before atomically committing once in the owning tenant. Discard stale or duplicate responses. Propagate cancellation, shutdown and timeouts, fail interrupted work visibly, and require explicit retry. Keep aggregate health admin-only and logs sanitized. Block rollout pending transport, tenant isolation, malicious payload, replay, crash, parity and resource tests. No silent fallback between scientific runtimes.

## Reproduction and next gate

Run from checkout with the existing venv and local images. No GPU flags or dependency installation needed.

    python -m scripts.inventory644
    python -m scripts.audit644
    python -m pytest -q --noconftest --disable-plugin-autoload tests/test_phase644.py tests/test_phase643.py tests/test_phase642.py
    git diff --check
    git diff --quiet v0.4.0 -- config src/models

PASS — three import inventories, CPU replay, seven lightweight tests, whitespace and model/config baseline. NOT RUN — complete regression suite, frontend build, new matched inference and deployment. [Phase 6.4.5 staged plan](performance/phase644/PHASE_6_4_5_PLAN.md) preserves the existing guard and proposes stricter admission. The new temperature policy runs only on supplied samples in tests. It has no connection to hardware or production. No candidate is approved.
