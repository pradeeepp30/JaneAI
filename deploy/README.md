# JANE local containers

Run from the checkout root on a Linux x86-64 Docker engine (Docker Desktop Linux containers on WSL2 or local Linux). Use Compose v2. Use a trusted local engine with no remote context. Keep the Windows application stopped during migration. Do not run native and container workers on the same GPU simultaneously.

## Prepare

Build the CPU image first. Run python -m deploy.provision from the checkout using an existing prefilled Hub cache (default ~/.cache/huggingface/hub) and ./checkpoints. Set JANE_HUB and JANE_CHECKPOINTS in the calling shell to override these provisioning sources. Python does not read .env. No downloads are performed. The utility mounts only listed repository directories and checkpoint subfolders on a network-disabled helper. It materializes 37 pinned files (~11.54 GB including optional models) in external volumes jane641_hub and jane641_checkpoints. Both profiles share those volumes read-only. Do not redistribute model volumes. OpenFake base and head pins come from the existing revision-specific cache blob names. Verify licensing before provisioning. Run provisioning with the stack stopped, never on a remote Docker context. Existing files are checked, not overwritten. For corrupt files, stage a fresh verified volume pair and switch both volume names together after review. Optional missing files are reported. Startup rejects missing required pins. A full checksum pass adds cold startup time. No credentials, state or evidence belong in either volume.

Keep the default Docker project name jane across profile changes. Change JANE_PORT only for a local port conflict. Keep the host binding. Docker image builds need internet for base images, Debian, npm, PyTorch and PyPI. Runtime inference and Next share an internal network namespace. Only the unprivileged relay joins the entry network. It forwards bytes to frontend:3000 only. The API binds shared loopback on 8000, preserving the original peer, origin and Host guards. No backend port or Docker socket is published. This is a local trust boundary, not protection against Docker administrators.

CPU
```
docker compose config -q
docker compose build frontend backend
python -m deploy.provision
docker compose up -d --wait --pull never --no-build
docker compose ps
```
CUDA 12.1 (requires actual NVIDIA container runtime support and matching driver)
```
docker compose down
docker compose -f compose.yaml -f compose.gpu.yaml config -q
docker compose -f compose.yaml -f compose.gpu.yaml build backend
docker compose -f compose.yaml -f compose.gpu.yaml up -d --wait --pull never --no-build
```
Build frontend once before either profile. Use the same two -f flags for GPU operations. Never run both profiles at once. One uvicorn process owns the existing bounded serialized worker. The container fails startup if the requested device is unavailable. Leave JANE_GPU_BUDGET_MIB at zero for the native allocator policy. Container memory limits cannot increase Docker VM memory. Leave room for Windows, the Docker VM, filesystem caching and frontend. If killed, inspect docker compose ps -a and docker inspect for OOMKilled, stop other workloads, reduce JANE_MODEL_CACHE_MIB or increase VM resources safely and retry. Never interpret incomplete runs as negative findings.

Visit http://127.0.0.1:3000 and use existing first-account setup on a new installation. For operator provisioning, use the interactive command below. Use a distinct tenant for each isolation boundary. Reserve legacy for authorized access to imported local cases.
```
docker compose exec backend python -m src.api.identity create operator --tenant lab --role admin
docker compose logs --tail 30 backend
docker compose down
```
Use down without -v. In-flight jobs are transient. Drain them first. Keep backups encrypted and restrict access. The state volume contains credentials, sessions, tenant databases, audit trails and original evidence. The model mounts are separate.

## Offline migration, backup and rollback

Stop all writers first. Do not operate on live stores. For a native migration, make a private, dedicated staging copy of jane-cases.sqlite3, jane-cases.sqlite3.accounts, jane-cases.vault/ and jane-cases.sqlite3.tenants/ as present, including every tenant vault. Include any separately configured legacy vault under jane-cases.vault. Stop if journal/WAL files remain, links exist or files are missing. Resolve on an authorized offline copy. Never copy the whole data directory. Use Python 3.12 on the staging copy only.

```
python -m deploy.store backup /private/staged /private/snapshot
python -m deploy.store restore /private/snapshot /private/verification-copy
```
For container backup use an existing verified volume (inspect first) and a new empty directory writable by UID 10001. Substitute absolute paths and actual volume name. The commands use the checked-out utility to allow recovery without starting the API. Keep the same release image and script for rollback.

```
docker compose down
docker volume inspect jane_state
docker run --rm --pull never --network none --read-only -v jane_state:/state:ro -v /private/snapshot:/snapshot -v /absolute/checkout/deploy/store.py:/store.py:ro jane-api:cpu-local python /store.py backup /state /snapshot
```
For restore or migration use an unused project name and a fresh volume. Never overwrite the source. Named volume initialization copies /state ownership from the API image. Backup manifests check integrity, not authenticity. Verify a separately trusted digest of manifest.json before restore. Restoration revokes sessions. Check counts, sign-in, audit heads, original hashes and tenant denial before switching. Do not expose two workers concurrently.

```
docker volume create janerecovery_state
docker run --rm --pull never --network none --read-only -v janerecovery_state:/state -v /private/snapshot:/snapshot:ro -v /absolute/checkout/deploy/store.py:/store.py:ro jane-api:cpu-local python /store.py restore /snapshot /state
docker compose -p janerecovery up -d --wait --pull never --no-build
```
For rollback stop janerecovery without deleting its volume. Re-select the previous image tags by recorded immutable image IDs and start the untouched original project. Do not downgrade a migrated data store in place. Reconcile any writes since cutover before rollback. For a failed restore discard only the incomplete new copy after review. Repeat with a fresh name.

## Reproducing the checks

Use the existing host environment at the repo root and a local Docker context. Set OMP_NUM_THREADS and MKL_NUM_THREADS to 4 and JANE_MODEL_CACHE_MIB to 1536 in the host shell. Set JANE_HUB to the approved prefilled Hub parent. Run the following one at a time. The smoke checks provision isolated tenants and remove the random test project including its own scratch volume. They never use the normal jane project. Port 3164 must be available. The tests require the original authorized Phase 5B development controls. Do not substitute held-out material.

```
python -m scripts.recovery_phase64
python -m scripts.smoke_phase64 native
python -m scripts.smoke_phase64 native-cuda
python -m scripts.smoke_phase64 cpu
python -m scripts.smoke_phase64 cuda --ui
python -m scripts.compare_phase64
```

Use --ui-only to repeat just the UI and access checks. Native runs are required only if the reference is missing or has changed. The comparison exits nonzero on a verdict, review, execution status or score mismatch over 0.0001. Map hashes are reported separately. Compare with the matched hardware reference. Do not substitute cross-device results.

The image build applies deploy/portable.json only to its own copy of three files. Before and after digests pin normalized source, and a changed checkout fails closed. Review the actual differences before refreshing pins. The profile checker retains Windows file ordering on Linux, the local error handler imports its redaction helper and the low-memory setting limits simultaneous retention. JANE_LOW_MEMORY=1 preserves Quick reuse but evicts whole-image weights before local analysis and disables caching of heavy specialist instances. Do not raise limits to hide failed jobs. On native hosts no image transformations are applied. Do not run the image build utility on the checkout.
See [Operations](OPERATIONS.md) for the monitored entry point, health checks, interrupted work and recovery.

