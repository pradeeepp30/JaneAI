# Phase 6.3 | Local accounts, isolation and job management

**Local development only.** The supported application is the single-process FastAPI service behind the loopback Next.js proxy. No account is created automatically. There is no public registration or default password. No real case database needs to be rewritten for this upgrade.

## First run and migration

1. Stop the old launcher and finish active jobs. Back up the SQLite database including any journal/WAL files, the entire associated vault and the current environment settings together. Keep these outside Git with access restricted to the trusted OS operator. Use the same absolute JANE_CASE_DB and JANE_VAULT_DIR values during provisioning and startup if customized.
2. Determine who is entitled to the entire pre-upgrade case collection. The reserved tenant **legacy** maps to the unchanged original database and vault. Assign this tenant only after confirming access. For mixed ownership, leave legacy unassigned until the operator reviews and separates cases. Do not infer authorization from investigator text, a filename or an imported audit record.
3. From the repository root provision local accounts interactively. The following are examples. Skip the first command if legacy access has not been authorized.

~~~powershell
.venv/Scripts/python -m src.api.identity create operator --tenant legacy --role admin
.venv/Scripts/python -m src.api.identity create analyst --tenant lab01 --role investigator
.venv/Scripts/python -m src.api.identity create reviewer --tenant lab01 --role viewer
node scripts/dev.mjs
~~~

Open http://127.0.0.1:3000 and sign in. Use 2-40 lowercase characters for account and tenant names, beginning with a letter and continuing with letters, digits, hyphens or underscores. Choose a unique 15-256 character password at the hidden prompt. Usernames are globally unique. Use separate browser profiles for simultaneous accounts.

4. Verify a prior case and its vault receipts with the authorized legacy operator. Verify a new tenant starts empty. The existing case schema migration remains responsible for old event-only databases. The identity store has SQLite user_version 1 and lives beside the case database as <database>.accounts. Other tenants use <database>.tenants/tenant-<tenant>/cases.sqlite3 and cases.vault. The old JANE_VAULT_DIR override applies only to legacy. Back up these directories as a unit. Protect all parent paths against OS-level modification.
5. Manage sessions from the trusted OS account. Revoke terminates existing sessions. Disable invalidates the verifier and sessions. Password reset installs a new verifier and revokes sessions, including re-enabling a previously disabled login.

~~~powershell
.venv/Scripts/python -m src.api.identity revoke analyst
.venv/Scripts/python -m src.api.identity disable analyst
.venv/Scripts/python -m src.api.identity password analyst
~~~

For rollback stop the service, preserve new stores separately and restore the coherent pre-upgrade backup offline. An older application does not enforce these access boundaries. Never serve it as a shared workaround. Never delete the account store to reset passwords.

## Authorization architecture

Phase 6.1 ingress checks run before session resolution. Anonymous GET /health returns minimal liveness. Login and logout accept POST. Other HTTP routes including documentation require a live server-side session. The proxy forwards only the named session cookie, only returns Set-Cookie from login/logout and scopes the browser cookie to /api. The API also supports direct loopback clients with a cookie jar. Existing host, origin, Fetch Metadata, stream limits and no-store protections remain in place.

Passwords use random 16-byte salts and PBKDF2-HMAC-SHA256 with 600,000 iterations. Tokens carry 32 random bytes and only their SHA-256 digests enter the session database. Cookies are HttpOnly and SameSite Strict. Idle expiry is 30 minutes with up to 30 seconds of touch granularity. Health and session refresh do not renew activity. Absolute expiry is eight hours. A new login invalidates that account's previous session. There are two nonblocking login slots and a shared rolling limit of ten failed attempts per minute. The latter may temporarily lock out other users. See [OWASP password storage](https://cheatsheetseries.owasp.org/cheatsheets/Password_Storage_Cheat_Sheet.html) and [session management](https://cheatsheetseries.owasp.org/cheatsheets/Session_Management_Cheat_Sheet.html).

| Scope | Viewer | Investigator | Admin |
|---|---|---|---|
| Tenant case listings, histories, metadata, stored runs, derived artifacts and batch progress | Read | Read | Read |
| Create, update, annotate, import, compare and submit or cancel tenant batches | Denied | Allowed | Allowed |
| Original, similarity search, case PDF and portable export | Denied | Allowed | Allowed |
| Delete case or evidence with existing confirmation | Denied | Denied | Allowed |
| Live analysis, maps, job PDF, explanations and cancellation | Denied | Own jobs | Own jobs |
| Install shared model downloads | Denied | Denied | Legacy admin only |

Cases are deliberately shared within one tenant. Roles apply to endpoint capabilities. A viewer can still see sensitive information in saved results and previews. Give no tenant access to people who cannot read that data. This is not a redaction system. New API events record the authenticated actor independently of editable investigator labels. Imported historical actor names remain untrusted.

An immutable server identity travels through ContextVar, FastAPI thread dispatch and an explicit copy_context for every scheduled task. Case queries, duplicate searches, originals, relationships, annotations, reports and package imports resolve the tenant's own database and vault. Users cannot supply a tenant override in requests. Jobs require owner equality before lookup or deletion. Job listings, duplicate signals and latency history are account-filtered. Settings shows account, role, tenant and retained jobs with a confirmed clearing action. Session refresh, focus checks, API 401 handling and cross-tab notification remove stale workspaces. Signing out revokes access. Work already accepted can finish and remains subject to retention.

## Scheduling and recovery

The serialized worker serves FIFO queues in round-robin account order at task boundaries. Default global queue capacity is ten including running work, with four outstanding tasks per user. The global retained-job maximum defaults to eight with four per account. Temporary image bytes retain the Phase 6.1 shared cap. One active evidence batch per account, up to four records per batch and the existing byte limit. A batch is one nonpreemptive task. Long batches can still delay other accounts. No inference parallelism or result sharing was introduced.

Job cancellation releases queued bytes, with cooperative checks in the Phase 6.2 worker. A cancelled queue entry can occupy capacity until dispatched. JANE_JOB_TIMEOUT_SECONDS defaults to 900 for interactive jobs from admission and per batch item from execution. A timeout cannot preempt a hung native kernel. Failed tasks release capacity and subsequent work can proceed. Unexpected upload-worker exceptions leave a sanitized terminal failure and drop media. Startup walks existing tenant stores and marks interrupted persisted batch items failed for explicit retry. Memory-only jobs disappear on process exit. This is not automatic process supervision or a durable distributed queue.

## Verification

Final full regression run passed 269 tests with 122 warnings in 281.88 seconds. An earlier 267-test run passed before adding two checks. A targeted rerun exposed a missing ID in the queued-job test fixture, corrected before the final run. Next.js production build, independent TypeScript check, pip check, git diff --check and comparison of config and src/models with v0.4.0 passed. The research tree was unchanged. The proxy smoke ran before the final Settings job-list addition was rebuilt. The job listing was verified through the API.

The authenticated built-proxy harness used disposable data, a random password, a real cookie and loopback ports. It checked anonymous denial, login/session, header policies, case creation, original bytes, annotations, genuine batch inference, integrity, PDF, package verification, automatic upload, settings, history, Grad-CAM and logout with rejected cookie replay. The upload component ran in JSDOM. No manual browser or accessibility certification is claimed.

The isolation suite uses disposable SQLite stores and live loopback requests. It checks legacy visibility, simultaneous writes in two tenants, cross-tenant search, original, export and annotation denial, same-tenant private jobs, map routes, role limits, revoked/expired sessions, shared throttling, duplicate scoping, retained quotas, cancellation, failure recovery and fair dispatch. Synthetic scheduling failures and a queued job fixture exercise error paths without fabricated model outputs. Existing integration tests use authenticated clients.

~~~powershell
.venv/Scripts/python -m pytest -q tests/test_phase63.py tests/test_phase61_security.py
.venv/Scripts/python -m pytest -q
npm.cmd --prefix frontend run build
npm.cmd --prefix frontend run typecheck
.venv/Scripts/python -m scripts.check_phase61_proxy results/ui-smoke.png
.venv/Scripts/python -m pip check
git diff --exit-code v0.4.0 -- config src/models
git diff --check
~~~

Use a local authorized development PNG if the smoke fixture is unavailable. Run GPU checks sequentially. The Phase 6.2 benchmark also provisions an isolated temporary account.

## Remaining release blockers

Keep both services on loopback with one worker. The local HTTP cookie has no Secure flag. Cookies are host-scoped across ports. Untrusted software on the same machine, a malicious local administrator, compromised frontend code and direct filesystem access are outside this boundary. The separate Streamlit and offline scripts remain trusted operator tools and must not be exposed. Only the FastAPI/Next path enforces these accounts. The application has no MFA, central identity provider, external immutable audit, encryption at rest, resource sandbox, fully independent tenant processes or long-running load certification. A revoked session cannot recall an already delivered export. Some forbidden controls may remain visible and return a permission error.

Before network deployment require TLS and Secure cookies, an independent authorization and CSRF review, role-aware UX review, tenant backup and deletion policy, credential lifecycle controls, process isolation and operational monitoring. The Phase 6.1 dependency findings remain open. facenet-pytorch restricts Pillow 10.2.0 and Torch 2.2.2 upgrades. Transformers 4.51.3 and Accelerate 1.6.0 require loader and checkpoint compatibility review. pip check only tests declared dependency compatibility. No detector promotion, Phase 5C access or public deployment occurred.
