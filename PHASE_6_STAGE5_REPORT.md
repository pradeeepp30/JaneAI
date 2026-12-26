# Phase 6.5 • Monitoring and failure recovery

**Local verification passed. Scientific container release remains blocked.** Native Windows remains the scientific reference. Phase 6.4.1 measured default GPU Deep Scan drift of 0.000171390 against the unchanged 0.0001 limit despite a matching verdict. This phase did not repeat Deep Scan or change the decision policy.

## Changes

* [Operational adapter](deploy/observed.py) and [bounded telemetry](deploy/telemetry.py) wrap the existing serialized worker outside the frozen scientific source. The native development launcher and container preflight select that adapter. No additional monitoring service or inference worker.
* Separate liveness, worker readiness and model file availability. Admin-only JSON health and metrics supply the [Settings panel](frontend/src/components/system-health.tsx). Resource samples include disk, OS, process, GPU and cgroup pressure. Counters cover classifier reuse, eviction, fallback, latency and failures. Latest detector loading and execution times depend on available run instrumentation.
* Random server-generated correlation IDs, structured event summaries, sanitized application logging and bounded local Docker logs (5 MB × 3 per container). No payload logging in the adapter. Third-party runtime output still needs review before sharing.
* Scoped submission keys reject repeated transport submissions. Keep existing cancellation, cooperative deadlines, eligible CPU fallback, queue fairness and startup batch reconciliation. A residual CUDA OOM fails the job and requests cache cleanup. A stalled analysis closes admission after the timeout plus 60 seconds. No automatic evidence replay. Compose allows 90 seconds to stop the backend and requests up to three retries on process failure.

## Verification

Run from the repository root with the project virtual environment and pre-provisioned local images and offline volumes per [deployment guide](deploy/README.md). Stop competing GPU workloads. Use disposable JANE_CASE_DB and JANE_VAULT_DIR paths for pytest. The smoke script creates an isolated Compose project on loopback port 3165 and removes its own temporary state.

| Result | Command | Evidence |
|---|---|---|
| PASSED | `python -m pytest -q` | 281 passed, 122 warnings in 175.55 s. Includes missing/corrupt model checks, access control, session revocation, idle-safe polling, injected OOM, stalled readiness, pressure, cancellation and worker continuity. |
| PASSED | `python -m scripts.smoke_phase65` | Genuine GPU recovery test through Next and FastAPI. [Measurements](performance/phase65/recovery.json). |
| PASSED | `python -m scripts.smoke_phase65 --panel-only` | React/JSDOM against real authenticated proxy sessions. Admin expanded the panel and saw readiness, disk and attribution inventory. Investigator had no panel. |
| PASSED | `npm --prefix frontend run build`, `npm --prefix frontend run typecheck`, `docker compose build frontend` | Production frontend compilation and independent typing. |
| PASSED | `docker compose config -q`, `python -m pip check`, `git diff --check`, `git diff --quiet v0.4.0 -- config src/models` | Compose, installed Python dependencies, whitespace and production model/config source. |
| FAILED, carried forward | [Phase 6.4.1 parity comparison](PHASE_6_STAGE4_1_REPORT.md) | GPU Deep drift exceeds tolerance. No relaxation. |
| NOT RUN | Fresh backend dependency rebuild, physical GPU exhaustion, sustained overload, interactive browser and second Deep run | Reused existing CPU/CUDA image dependencies with updated operational layers. Pressure and OOM tests used controlled injection. |

### One interrupted batch and one post-recovery scan

The test killed the backend process during a persisted batch. The authenticated readiness poll succeeded after **21.125 s**, including polling delay. One interrupted item was marked failed. Original evidence bytes matched after restart, the saved session worked, and another tenant remained denied. Reusing a batch key returned 409. Anonymous, investigator and admin health requests returned 401, 403 and 200. A queued job cancelled successfully. The correlation ID was found in logs. Tested private canaries were absent from backend logs and the unrelated administrator snapshot.

Two genuine Quick Scan models completed on the authorized development JPEG in **6.907 s** of worker time with two cache misses, zero hits and zero fallbacks. The verdict matched native **Uncertain** and maximum absolute model drift was **4.35 × 10⁻⁸**. One observation cannot estimate reliability or warm performance. The crash run preceded final polling and instrumentation refinements. The panel test and targeted checks covered the follow-up changes.

## Boundaries and Phase 6.6

Use the [incident guide](deploy/OPERATIONS.md) for recovery, counters and safe retry. Telemetry and submission reservations reset on restart. A new client key can submit new work. In-memory uploads are ephemeral. A hung kernel may require operator intervention because an unhealthy probe alone does not restart Docker. Sampling may miss short peaks. File presence does not verify inference. Administrative aggregate timings can reveal activity volume.

Before wider use, resolve Deep parity against Windows, exercise sustained fault and storage pressure on disposable state, and evaluate durable request reconciliation if cross-restart retries become necessary. Retain local-only networking, offline read-only model mounts and one GPU worker. No model, threshold, precision, fusion or Phase 5C changes. No public deployment.
