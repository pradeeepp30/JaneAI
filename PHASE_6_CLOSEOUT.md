# JANE AI Phase 6 closeout

**Engineering milestone closed. Scientific release withheld.** Native Windows remains the frozen scientific reference. Container numerical parity is **FAIL**. The absolute limit is **0.0001 per detector and fused score**, with identical decisions and execution eligibility [6.4.4](PHASE_6_STAGE4_4_REPORT.md). A matching verdict cannot offset a failed score. Reference status does not certify accuracy, security or deployment readiness.

This is a documentation-only snapshot. PASS and FAIL below preserve the outcome and scope of each cited historical check. BLOCKED means a prerequisite is missing. NOT RUN means no result is claimed. No current runtime result is inferred from static inspection.

## Engineering ledger

|Area|Status|Evidence and qualification|
|---|---|---|
|Ingress, privacy, proxy, case package safeguards and detector adapter smoke|PASS|[6.1](PHASE_6_STAGE1_REPORT.md) reports five genuine adapter executions and cache replays on one development JPEG. No accuracy inference.|
|Dependency and multi-user release clearance|BLOCKED|[6.1](PHASE_6_STAGE1_REPORT.md), [6.3](PHASE_6_STAGE3_REPORT.md). Outstanding dependency migrations, local trust boundary and no independent immutable audit. No updated vulnerability assessment.|
|Native lifecycle, cache, cancellation, serial execution and bounded parity comparison|PASS|[6.2](PHASE_6_STAGE2_REPORT.md). Native before/after comparison only.|
|Local sessions, roles, tenant migration, isolation, scheduling and recovery tests|PASS|[6.3](PHASE_6_STAGE3_REPORT.md). Shared host and worker remain trusted.|
|Packaging, authenticated proxy, persistence, exports, CPU Quick/Deep and CUDA Quick control|PASS|[6.4](PHASE_6_STAGE4_REPORT.md). Initial relay, fingerprint and CPU memory failures are documented there separately from corrected reruns.|
|Offline provisioning repair and required files|PASS|[6.4.1](PHASE_6_STAGE4_1_REPORT.md). File verification does not establish execution for every optional model.|
|CUDA Deep defaults and alternate settings|FAIL|[6.4.1](PHASE_6_STAGE4_1_REPORT.md), [replay](performance/phase644/audit.json). Default fused drift 0.000171390. Disabling Lt alone or with Flash left So-Fake drift 0.000153728.|
|Expanded local parity|FAIL|[6.4.2](PHASE_6_STAGE4_2_REPORT.md), [pairs](performance/phase642/comparison.json). Ten families agreed on review, six fused scores exceeded tolerance, none passed all scores. Maximum fused drift 0.00227495. This was a local branch comparison.|
|Precision standardization|FAIL|[6.4.3](PHASE_6_STAGE4_3_REPORT.md). Windows candidate moved fusion by 0.000413675. Linux standardized fusion was **NOT RUN** to completion after thermal stops.|
|Passive library inventory and arithmetic reconstruction|PASS|[6.4.4](PHASE_6_STAGE4_4_REPORT.md). Import mappings and CPU replay only. No compatible replacement established.|
|Monitoring, admin authorization, cancellation, restart, evidence integrity and post-restart Quick scan|PASS|[6.5](PHASE_6_STAGE5_REPORT.md) reports 281 Python tests passed, frontend build and typing passed, interrupted batch recovery observed after 21.125 s [measurement](performance/phase65/recovery.json). OOM and pressure checks included injection.|
|Physical exhaustion, prolonged overload, complete latest native UI-to-worker run and fresh dependency rebuild during closeout|NOT RUN|[6.5 limitations](PHASE_6_STAGE5_REPORT.md). No application, tests or probes run for this document.|
|Hardware experiments and scientific promotion|BLOCKED|Cooling requires explicit owner confirmation. Numerical failure independently blocks promotion. Independent evaluation remains subject to the [frozen protocol](PHASE_5C_EVALUATION_PROTOCOL.md).|

## Causal assessment

**Confirmed**

* Missing mounted snapshots explained historical container model unavailability. The particular private job was not inspected [6.4.1](PHASE_6_STAGE4_1_REPORT.md).
* DetectiveSAM dispatched efficient attention on Windows and Flash on Linux at the first observed mismatch. Identical QKV replay reproduced it. Efficient-only matched the Windows operation [attention](performance/phase643/attention.json).
* OpenSDID diverged at encoder.blocks3.0.mlp.fc1 with equal operands. Standalone linear replay reproduced it and showed reduction sensitivity [projection](performance/phase642/projection.json). So-Fake diverged at the same projection [prefix](performance/phase643/sofake-prefix.json). Near-saturation logit fusion can amplify differences [sensitivity](performance/phase643/sensitivity.json).

**Unresolved** — exact GEMM algorithm, accumulator order and historical loaded binary identities, remaining downstream drift after attention alignment, whole-application map equivalence and generalization to unseen inputs. A thermal interruption leaves missing evidence.

**Untested hypotheses** — a vendor-supported matched build could reproduce the frozen path, cuDNN variation could affect other operators, and bounded immutable backbone reuse might lower repeated loading cost. Thermal pressure confounds timing. It has not been shown to cause the arithmetic differences [6.4.4](PHASE_6_STAGE4_4_REPORT.md).

**Rejected or withheld** — global Lt/Flash switches failed raw-score gates. Disabling reduced reductions changed Windows. FP32 probes did not establish parity. Strict determinism failed at CUDA cumsum. Efficient-only attention is an isolated diagnostic. No arbitrary library swap, threshold change, recalibration or per-image dispatch selection. Larger persistent caches and verification bypass were withheld under memory and integrity constraints [6.4.2](PHASE_6_STAGE4_2_REPORT.md), [6.4.3](PHASE_6_STAGE4_3_REPORT.md), [6.4.4](PHASE_6_STAGE4_4_REPORT.md).

## Native Windows execution audit — static evidence only

**PASS for architectural independence. NOT RUN for present workstation readiness.** The complete Next/FastAPI application has a direct native path. No required Compose relay, external identity provider, network database, broker, object store or monitoring daemon was found. No architectural change is needed to remove Docker from this path. This does not import accounts or evidence from Docker volumes.

|Path and symbols|Native behavior|
|---|---|
|[scripts/dev.mjs](scripts/dev.mjs) — launch, stop, production branch|Selects DETECTOR_PYTHON or .venv/Scripts/python.exe. Starts Uvicorn deploy.observed:app on loopback port 8000 without proxy headers or access logs, waits for /health, then starts installed Next dev or start on loopback. Production requires frontend/.next/BUILD_ID. Needs local Node, frontend packages, Python and requirements-api.txt. Sets OMP_NUM_THREADS and MKL_NUM_THREADS defaults. Windows stop uses forced taskkill, so graceful drain is not guaranteed.|
|[Next proxy](frontend/src/app/api/%5B...path%5D/route.ts) — forward, service, cases; [ingress](src/api/ingress.py) — UploadGuard|Allowlisted API paths forward to DETECTOR_API_URL, default http://127.0.0.1:8000, restricted to loopback. Browser, upload and request guards remain in path. No Docker DNS required.|
|[identity](src/api/identity.py) — create, authenticate, lookup, logout, revoke, SessionGuard, permitted, current, owner|Local operator provisioning and cookie sessions. Roles restrict requests. Tenant context selects storage, usernames scope volatile jobs. Model download writes require a legacy admin. See [migration and account procedure](PHASE_6_STAGE3_REPORT.md). The separate Streamlit entry is not this authenticated path.|
|[server](src/api/server.py) — lifespan, create_job, get_job, my_jobs, process_queued_upload, check_cancel; [runtime](src/api/runtime.py) — BoundedWorker.submit, dispatch, shutdown, expired|In-process bounded serialized queue, owner checks and cooperative cancellation. JANE_MAX_JOBS, JANE_JOB_TIMEOUT_SECONDS, JANE_RETENTION_SECONDS and JANE_TEMP_IMAGE_MIB control bounds. No durable replay for volatile uploads. Keep one API process.|
|[case_batches](src/api/case_batches.py) — submit, run_batch, cancel, recover_all, recover, shutdown|Persisted batch reconciliation runs at startup. Interrupted work fails for inspection and deliberate retry. JANE_BATCH_MAX_IMAGES and JANE_BATCH_MAX_MIB constrain submissions.|
|[identity](src/api/identity.py) — legacy, database, case_path; [cases](src/api/cases.py) — database_path, database; [schema](src/api/case_schema.py) — migrate|JANE_CASE_DB defaults to data/jane-cases.sqlite3. Sibling .accounts SQLite file holds users/sessions. Legacy uses the base DB. Other tenants use the .tenants/tenant-<tenant>/cases.sqlite3 subtree. Transactions run schema migration. Local writable storage and protected Windows ACLs are prerequisites.|
|[cases](src/api/cases.py) — digest_event, insert, append, verify_records, verified_case; [packages](src/api/case_package.py) — export, verify, restore|Local linked event digests and package verification support tamper detection. This is not an externally anchored audit trail.|
|[vault](src/api/evidence_vault.py) — root, put, read_verified, store_evidence, store_run, verify|Content-addressed local files alongside each tenant DB with .vault suffix. JANE_VAULT_DIR overrides legacy only. JANE_VAULT_MIB bounds storage. Back up account store, DBs and vaults together. Container state requires separately approved migration.|
|[checkpoints](src/models/checkpoints.py) — manifest, cached_file, prepare, verify, inventory; [registry](src/models/registry.py) — load_app_config; [device](src/utils/device.py)|config/models.yaml and config/checkpoint_manifest.json, local checkpoints and Hugging Face cache. Provision approved complete revisions first. HF_HUB_CACHE, HF_HUB_OFFLINE and TRANSFORMERS_OFFLINE govern cache/offline operation. JANE_DEVICE, JANE_MODEL_CACHE_MIB and JANE_GPU_BUDGET_MIB affect device and memory. Native launcher does not invoke [container preflight](deploy/preflight.py) check. Missing assets can leave tasks unavailable.|
|[observed](deploy/observed.py) — lifespan, RequestLog, Admission, ready, metrics, availability, monitor; [telemetry](deploy/telemetry.py) — sample, gpu, pressure, snapshot|Use the observed entry point for admin /system/health and /system/metrics, request IDs and replay guard. /health is liveness. Internal /ready reflects worker readiness. File presence is separate. Optional NVIDIA utility and Linux cgroup counters can be unavailable. Process counters and submission keys reset. Native restart supervision and log rotation need operator arrangements.|

Native startup can initialize GPU handling and monitoring can probe drivers. Neither is authorized now. No checks of actual secrets, accounts, installed models, ports, data or permissions were made.

## Reopening and fallback

Require a new explicit work authorization and owner cooling confirmation, validated fail-closed supervision, stable idle headroom, immutable native software and model provenance, authorized development inputs and a supported candidate. Follow the existing [conditional plan](performance/phase644/PHASE_6_4_5_PLAN.md) only after reopening. Stop on thermal, integrity, eligibility, score or decision failure. Require matched end-to-end evidence, independent scientific gates and explicit owner approval. Nothing is scheduled.

**Hybrid fallback — proposal only.** Keep frontend, authentication, tenant authorization, storage and job coordination containerized. Add a mutually authenticated host-only lease broker and a single isolated native Windows worker. Disable container inference. Bind short-lived leases to tenant, input and profile, enforce cancellation and idempotent result commit, and deny direct worker access to vaults. Requires transport, replay, crash, isolation and parity validation [6.4.4](PHASE_6_STAGE4_4_REPORT.md). No fallback or deployment was implemented.
