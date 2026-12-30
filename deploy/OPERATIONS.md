# Local operations • Phase 6.5

Use the offline setup and backups in [README](README.md). Keep one backend and one serialized worker. Use the GPU commands below from the repository root, omitting the second file for CPU. Rebuild changed images before applying an update. Do not run a parallel native GPU worker.

    docker compose -f compose.yaml -f compose.gpu.yaml config -q
    docker compose -f compose.yaml -f compose.gpu.yaml up -d --wait
    docker compose -f compose.yaml -f compose.gpu.yaml ps -a
    docker compose -f compose.yaml -f compose.gpu.yaml exec -T backend python -c "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:8000/ready',timeout=3).read())"
    docker compose -f compose.yaml -f compose.gpu.yaml logs --tail 60 backend

For local development use `node scripts/dev.mjs`. Direct ASGI launches must use `python -m uvicorn deploy.observed:app --host 127.0.0.1 --port 8000 --no-access-log --no-proxy-headers`. Starting the sealed server module directly bypasses the operational adapter.

## Interpret the signals

* Check proxy liveness at `http://127.0.0.1:3000/api/health`. Internal GET /ready returns 503 during failed reconciliation, shutdown or an analysis exceeding its configured timeout by 60 seconds. A responding process can still have a stalled device.
* Open Settings → System Health as administrator. GET /api/system/health and /api/system/metrics serve the same protected JSON. Polling while expanded every 15 seconds does not renew an idle session. The snapshot covers the entire process. Keep administrative access restricted.
* File inventory is separate from execution. Inspect missing required pins with the provisioning guide before restarting. Keep existing volumes read-only. Optional attribution failures cannot establish authenticity. Compare latest detector status and timing with file presence.
* Samples arrive about every 10 seconds. Check sample time before interpreting peaks. CPU and RAM reflect the visible OS or VM. Check cgroup memory.current against memory.max and changes in oom_kill, high and nr_throttled for container pressure. GPU 0 readings include other processes. Unavailable sensors remain unknown. Sampling can miss spikes.
* Failure fraction counts failed, timed-out and partially failed runs over recorded runs. Cancellation is recorded separately. Cold means no reported classifier hit, warm means at least one. Each window keeps 64 elapsed samples. The latest 20 operational events and counters reset on restart. Inspect local logs before restarting. Use returned X-Request-ID to match logged mutations and errors. Never send cookies, evidence, job records or unreviewed logs to support.

## Incident procedure

1. Pause submissions. Cancel queued work and wait for active calls to return where possible. Timeouts are cooperative. At RAM above 90% or disk space below the larger of 5% and 1 GiB, check other workloads and state volume capacity. Back up before storage maintenance. Never prune evidence or databases as cache.
2. For CUDA OOM allow existing eligible CPU fallback to finish. Check failures and other GPU workloads before retrying. Avoid automatic resubmission. Preserve precision, device configuration and worker count.
3. Docker marks failed probes unhealthy. Only process failures trigger the configured on-failure:3 policy. For persistent hangs or exhausted retries inspect logs and mounts first. After draining, run `docker compose -f compose.yaml -f compose.gpu.yaml restart backend`, then repeat the checks above. Backend shutdown has a 90-second grace period. Never remove the state volume during recovery.
4. Confirm persisted evidence and batch status under the owning account. Interrupted persisted items should be failed. Retry only confirmed unfinished work manually. In-memory jobs are lost on restart. If reconciliation fails, keep submissions stopped and use the documented offline restore procedure on a copy.
5. For transport retries reuse the same Idempotency-Key on job, batch and batch retry POSTs. Use 16–80 ASCII letters, digits, underscores or hyphens. A 409 means check the original submission first. Keys are reserved before body validation, scoped to tenant and user, retained for at least 30 minutes or the longer configured timeout, and capped at 2,048 live reservations per process. On 429 back off. New clicks, missing keys, expired keys and process restarts cannot guarantee deduplication.
