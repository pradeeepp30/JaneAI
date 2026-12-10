# JANE AI Phase 4 implementation record

## Investigation workflow

The existing Investigation Cases workspace now supports case metadata, workflow status, priority, local investigator identity, tags, search, filtering, archive and restore. It can save original still images directly or attach a retained completed still-image analysis. Saved runs have their own identifiers and retain the settings, observed detector statuses, response semantics, model revisions, available checkpoint pins, evidence findings and run timings. Record an optional build revision through JANE_BUILD_REVISION when launching a packaged build.

The evidence viewer uses the stored original and positions rectangular investigator annotations in oriented coordinates. Notes may be scoped to the case, evidence or analysis run. Analysis and annotation histories are append-oriented. Source and destination images can be explicitly labeled by the investigator. Hash similarity identifies candidates for review. It cannot establish the source of an image. Local identity is a descriptive field entered by the user.

Forensic Investigation batches can use the existing deep pipeline, experimental tiled inspection, and a saved reference image for optional comparison. Each comparison runs independently of detector responses. The same worker owns regular jobs and batch inference. A batch occupies one worker slot and processes one saved image at a time. Keep standard jobs separate when worker responsiveness is important. Queue and completion status are actual observations. A restart marks unfinished items failed with an interruption reason. Failed items can be retried as a new batch while previous runs and completed outputs remain available.

## Storage architecture and migration

The database remains local SQLite. Set JANE_CASE_DB to override the database path. JANE_VAULT_DIR overrides the adjacent content-addressed vault directory. Use a local filesystem that supports hard links for atomic, exclusive publication of immutable digest-named files. Keep the database and its vault paired. A startup migration uses SQLite user_version and preserves the existing case_events rows and original hash format. Legacy records contain snapshots only when the previous system lacked retained originals. Migration does not try to reconstruct those originals.

- investigations holds case metadata and an independently stored local event count and head.
- case_events holds the existing sequence plus event version, local actor and associated identifiers in new payloads.
- evidence references investigations and assets. runs references evidence. artifacts references runs and assets. Foreign keys cascade on confirmed deletion.
- assets records digests, sizes and creation times. Original and derived bytes use separate references even when their content digest is shared.
- batches and batch_items track the requested profile, pending and completed state and saved run references.
- case_deletions preserves a local tombstone with the final recorded head, event count and deletion timestamp.

SQLite writes and audit receipts use a single transaction. Asset bytes are flushed and atomically published before database commit. Interrupted transactions can leave unreferenced files. Verification reports missing or mismatched assets and preserves the observation in the audit record. It never repairs evidence in place. Archive and restore change workflow state without removing the original. Confirmed deletion removes associations. Content-addressed files may remain until explicit orphan maintenance. A shared asset survives maintenance while any live evidence or artifact references it.

The default vault quota is 2,048 MiB (JANE_VAULT_MIB). Each evidence upload request is capped at 24 images and about 48 MiB, with a 24 MiB per-file limit on this route. The batch limits default to 24 images and 96 MiB (JANE_BATCH_MAX_IMAGES and JANE_BATCH_MAX_MIB). The ordinary job queue retains its existing limit and idle expiry. JANE_TEMP_IMAGE_MIB defaults to 256 MiB for retained ordinary-job original image bytes. Preview, decoded image and model memory are outside this counter. The vault enforces a file-byte budget. SQLite metadata, filesystem metadata, and exported copies are outside that quota.

To verify or recover, first export a healthy case or stop the service and back up the database and vault directory together. Use the application integrity check after restoring the pair. Inspect the digest and storage state before deciding how to handle missing or corrupt evidence. Run python -m src.api.evidence_vault --collect-orphans explicitly to remove unreferenced vault files. Keep this maintenance and the application on the same local database. Use one server process for each database/vault pair.

## Audit and exports

Each event includes a sequence number, timestamp, canonical UTF-8 JSON payload, previous digest and SHA-256 digest. UTC epoch timestamps are converted to UTC in the PDF. Original metadata declarations preserve their source representation. New records include version, event ID, local actor, and related evidence and run IDs when relevant. Audit verification checks the sequence, previous links, current digests and the stored count and head. The evidence, run and artifact indexes are checked against their audit receipts. The portable JSON package includes a manifest digest and content digests. It can be verified without importing anything. A package export verifies originals and derived assets before release and is limited to 48 MiB. Use the separately available batch-summary download to preserve the batch queue projection outside the local database.

The PDF is an investigator-facing report with the case identity, saved asset digests, analysis settings, observed detector and provenance results, findings, maps and notes where present. Case PDF generation checks stored asset digests before rendering. Event-history JSON preserves the audit records. Portable packages restore audited evidence and run artifacts. Old event-only archives still reopen. A newer event-history export that refers to saved assets needs its portable package to restore those files.

This is an application-level tamper-evident history. With control of the complete local database and filesystem, an attacker can rewrite history and its digests. Restoring a coherent older copy of the database and vault can also appear valid. The recorded investigator name and clock are local claims. A digest match confirms consistency against the recorded bytes. Results carry no independently authenticated chain-of-custody certification or authenticity ruling.

## Preserved scientific boundaries

Phase 4 adds investigation infrastructure around the existing detector calls. The Phase 3 benchmark files, classifier calibration and localization semantics remain the source of the previous research findings. CAT-Net requires a compatible original JPEG. TruFor missed all six GPT-Image-1 edits in the small development probe. Localization agreement and tiled inference remain experimental. Phase 5 still owns detector research, held-out evaluation and threshold calibration. The platform remains single-user and local, with the existing model license and provenance trust limitations.


## Verification record

- The full offline Python suite passed with 132 tests and 122 warnings in 94.53 seconds. It covered legacy migration, shared-file retention, missing and modified bytes, audit tampering and truncation, package round-trip, scoped artifact retrieval, queued batch cancellation, and genuine B-Free and DDA inference through a local FastAPI server. The test command was python -m pytest -q in the project environment with HF_HUB_OFFLINE=1.
- The Next.js production build and independent TypeScript check passed. The loopback proxy smoke test created and edited a case, retrieved byte-identical original evidence, saved an annotation, completed a batch with both real Quick Scan models, verified the stored records, retrieved the PDF and verified the portable package. The existing upload smoke test also exercised live Deep Scan and Grad-CAM.
- A PDF generated from the saved integration-test investigation rendered as two pages with the original preview caption and image together. The sample shows genuine detector output on a generated test fixture.
- pip check and git diff --check passed. No new runtime dependency was required.

The tests used a temporary case database and vault. Host crashes during a file write, multi-process ownership and native pointer gestures across different browsers were outside this verification. The portable package has a fixed 48 MiB transfer limit. The workflow is ready for continued local research with those boundaries. Population-level accuracy, independent audit anchoring and public deployment remain separate work.
