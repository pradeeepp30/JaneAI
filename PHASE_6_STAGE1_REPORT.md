# JANE AI Phase 6.1 | Security and privacy hardening

**Restrict use to local analysis on a trusted single-user workstation. Public and multi-user release remain blocked.** This pass follows ARCHITECTURE.md, PHASE_5D_FINAL_REPORT.md and research/phase5d5/README.md. The five adapters are development checks. No detector was promoted, no policy was fitted and no Phase 5C cohort was used. Warm Industrial components and styles are unchanged.

## Controls and residual exposure

| Boundary | Changes and verification | Remaining exposure |
|---|---|---|
| Browser and proxy | Retained endpoint and query allowlists, loopback upstream, no credentials forwarded and redirect refusal. Added strict path segments, Host and same-origin checks including scheme and Fetch Metadata, size prechecks and client cancellation propagation. Added CSP restrictions for embedding, forms, base URLs, plugins and image/media sources, plus same-origin resource policy. | Partial CSP lacks nonce-based script enforcement. Development servers and other local processes are trusted. A browser origin check cannot authenticate a local client. |
| FastAPI | Direct clients must be loopback. Reject ambiguous headers, mismatched origins including other local ports, cross-site requests and unexpected multipart routes. Launcher ignores forwarded headers and disables Uvicorn access logs. Direct responses have no-store and nosniff headers. Validation errors omit submitted values. | CLI clients without Origin remain possible. Keep both listeners on loopback. The launcher settings must be retained in custom start commands. |
| Ingress | Ordinary mutation bodies capped at 256 KiB including streamed requests. Archives capped at 48 MiB. Two heavy requests at a time per process. Model lists limited to 64 unique bounded names, options to 65,536 characters. Existing signature, MIME, suffix, pixel, byte and decode checks retained. Directional controls sanitized from display names. | Request limits do not isolate native decoders or bound every intermediate allocation. Default job envelope follows configured image/video sizes plus 64 KiB. Concurrency admission does not impose a sustained rate limit. |
| Vault | New file and directory modes request 0600 and 0700 where supported. Reject symlink DB paths, linked/reparse vault roots and nonregular or multiply linked asset files. Existing content-addressed writes, hash checks and per-case lookups retained. SQLite secure_delete enabled. | Windows ACLs, trusted parent directories, disk encryption and backups remain operator responsibilities. Filesystem races and malicious local administrators are outside this boundary. |
| Import and export | Reject duplicate keys, nonfinite JSON and malformed envelopes. Validate title, updates, asset metadata, image bytes and numeric NPY v1 shape/type/length without loading pickle. Verify history, relationships and audit projections in memory before writing assets. Export still checks receipts, byte digests and size. | Hash chains detect inconsistencies. They cannot authenticate an author who can recompute the entire package. Exports are plaintext and may include originals, GPS, annotations and identities. Do not share without review. Embedded historical result structures lack a comprehensive versioned schema. |
| Retention and logs | Release raw source, arrays and crops on cancellation or failure without results. Retain completed/partial evidence for the configured TTL (default 1,800 s, 30 s sweep). Suppress raw storage and validation diagnostics. Redact URL credentials, query strings, common secrets, local paths and line breaks. | Case records persist intentionally. Deletion leaves a tombstone and unreferenced bytes until explicit orphan maintenance. Neither SQLite deletion nor file unlink guarantees physical erasure. Browser state, OS paging, third-party logs and crash dumps require separate policy. |

Keep backups and review retention or legal holds before running the existing orphan collector. No user vault cleanup was performed.

## Genuine serial verification

One consumed development JPEG from the Phase 5B.1 controls, SHA-256 0242fc03863a2f21ff7d156ef1757951f71c03f94edb5aa043f92ff8281567b5. Original bytes went to CAT-Net. Each adapter used a fresh temporary cache and returned a nonempty finite raster. All five replayed exactly, including the cached record. Adapter runtime covers the timed prediction section with CUDA synchronization. Loading is outside this timer for the four explicit load calls and inside the CAT-Net helper where applicable. Allocation is peak PyTorch allocation in that window. RSS is a post-call process sample. These single-image runs provide execution evidence only.

| Adapter | Raw score | Map | Seconds | GPU MiB | RSS MiB |
|---|---:|---:|---:|---:|---:|
| TruFor | 0.533826 | 500 x 500 | 9.762 | 719.6 | 1204.3 |
| DetectiveSAM newer editor | 0.976489 | 512 x 512 | 6.399 | 482.7 | 1696.8 |
| FUSED OpenSDID | 0.999849 | 512 x 512 | 2.079 | 1953.6 | 3743.2 |
| FUSED So-Fake | 0.026887 | 512 x 512 | 1.501 | 1953.6 | 3564.6 |
| CAT-Net | map only | 500 x 500 | 2.414 | 626.6 | 2428.5 |

[Measurements and advisory IDs](security/phase61/measurements.json) include adapter-reported revision and checkpoint pins. No independent weight recertification. The table shows the final post-update run. A separate pre-update run is retained for comparison. Runtime varied considerably between passes. No speed or accuracy conclusion follows from these checks.

## Dependency review

Windows, Python 3.12.1, Node 22.19.0, Next 16.4.6. Public PyPI release metadata for installed distributions flagged 11 of 119 before and 4 of 122 after, with zero unresolved lookups. CUDA wheel versions use the public base release. Advisory aliases overlap. The scan checks package versions, not application reachability. npm audit reported zero across 138 dependencies. pip check passed.

Updated FastAPI to 0.168.4, Starlette to 1.11.2 and python-multipart to 0.0.37, including the [multipart header fix](https://github.com/advisories/GHSA-pp6c-gr5w-3c5g). Also updated Hydra Core to 1.3.8, PyArrow to 23.0.1, Streamlit to 1.54.0 and pytest to 9.0.3. Optional gdown was updated locally to 5.2.2. It was absent from the application pins.

**Open release blockers** include [Pillow 10.2.0](https://github.com/advisories/GHSA-44wm-f244-xhp3) and [Torch 2.2.2+cu121](https://github.com/advisories/GHSA-3749-ghw9-m3mg). facenet-pytorch 2.6.0 requires Pillow below 10.3 and Torch below 2.3. Prioritize moving untrusted image decoding into a restricted, patched process and validating a compatible face stack. [Transformers 4.51.3](https://github.com/advisories/GHSA-phhr-52qp-3mj4) needs a coordinated model-loader migration. [Accelerate 1.6.0](https://github.com/advisories/GHSA-4j2p-28q2-5m79) had no fixed release listed in the scan. Use only trusted pinned models. Require artifact verification, deny arbitrary model paths and separate model provisioning from inference before shared use. No claims of vulnerability-free operation.

## Multi-user threat model and gates

Protected assets include originals, biometrics, GPS, case relationships, derived maps, logs, model integrity and compute capacity. Trust transitions run from browser to proxy to API, decoder and worker, then database, vault and export recipient. Threats include malicious sites, untrusted contributors, another local user, a compromised dependency and an unauthorized insider.

1. Require authenticated sessions with TLS, CSRF controls, explicit investigator roles and tenant-bound authorization on every job, map, case, search, batch, export and deletion. Disable cross-case linkage by default. Require negative two-tenant tests and revoked-session tests.
2. Use isolated worker accounts, read-only verified weights, denied outbound network by default, bounded scratch storage, per-tenant quotas, request deadlines and resource-limited decoding. Verify cancellation, capacity recovery and denial behavior under controlled load.
3. Encrypt vault, database and backups with managed keys. Require signed manifests, actor-bound append-only audit records, explicit export consent and auditable GPS minimization. Test restore, expiry, legal holds, deletion propagation and redacted telemetry.
4. Gate release on resolution or documented risk acceptance for all remaining advisories, a locked dependency inventory, independent assessment and disaster-recovery testing. No public service was launched.

## Regression and reproduction

The initial run had 253 passes and one failure. The frozen Phase 5B worker includes all src Python bytes. Security edits correctly invalidated its historical cache. The CPU-only regression now checks that rejection, then reconstructs the 129 pinned files under temporary storage using verified bytes from Git revision 660f26243ee457c0c41a7e7967bac7a09499cefd as needed. It checks untouched resume and corruption rejection there. The actual benchmark and historical records remain unchanged. Keep the revision available locally.

**Final Python regression run passed all 256 tests in 111.66 seconds with 122 warnings.** This includes 14 new security checks covering streamed limits, browser boundaries, validation privacy, malformed archives, hard links, diagnostic filtering, array validation and pre-promotion checks. The warnings include dependency deprecations.
Next production build, independent typecheck, pip check, git diff --check and config/src/models comparison with v0.4.0 passed. The loopback proxy harness used disposable case storage. It verified same-origin policy, denial and cache headers, case lifecycle, original bytes, annotations, real batch inference, audit, PDF and package verification. The existing JSDOM upload test also passed with a real result and Grad-CAM. No public endpoint or live user cases were used.

Run from the repository root in the existing CUDA environment with local checkpoints, development controls, results/ui-smoke.png and frontend dependencies present. Preserve the CUDA wheels when installing the updated requirement pins. Run GPU checks sequentially.

~~~powershell
.venv/Scripts/python -m pip install -r requirements-api.txt
.venv/Scripts/python -m pip check
.venv/Scripts/python -m scripts.audit_phase61
npm.cmd --prefix frontend audit
npm.cmd --prefix frontend run build
npm.cmd --prefix frontend run typecheck
.venv/Scripts/python -m scripts.verify_phase61
.venv/Scripts/python -m pytest -q
.venv/Scripts/python -m scripts.check_phase61_proxy results/ui-smoke.png
git diff --exit-code v0.4.0 -- config src/models
git diff --check
~~~

The advisory script queries public PyPI by package name and version. Use a dedicated environment containing public distributions only. The local scripts write measurement files under results/phase61. The proxy smoke PNG is a local fixture (SHA-256 79a8c7190d6ecdedeb11ef42add22344dff7749eaa96bdb9667b429e7657e9e5). Supply an authorized development PNG if unavailable. Reruns may change timing and advisory counts.
