# JANE AI Dataset Lab • Phase 5E.1

Local development metadata only. No image reads, model calls, services, dataset imports, admission, partition allocation or network access. The [evaluation proposal](EVALUATION_PLAN.md) and [frozen protocol](PHASE_5C_EVALUATION_PROTOCOL.md) remain separate. Never enter protected data, credentials or identifying reviewer details.

## PowerShell from the checkout root

Use the existing Python 3.12 environment with SQLite JSON support. No installation is required. These commands use a new private synthetic workspace per invocation. Keep the displayed directory to resume. Use an access-controlled, non-synced local directory outside any checkout. The default without --home is .jane-dataset-lab under the user's home directory.

~~~powershell
$py = '.\.venv\Scripts\python.exe'
$lab = Join-Path $env:LOCALAPPDATA ("JaneDatasetLab\synthetic-" + [guid]::NewGuid())
$lab
& $py -E -S -B -m dataset_lab --home $lab init
& $py -E -S -B -m dataset_lab --home $lab dataset demo --name 'Synthetic metadata' --actor operator
$fixture = @{
  dataset_id = 'demo'
  category = 'authentic'
  sha256 = ('a' * 64)
  phash = ('b' * 16)
  width = 640
  height = 480
  encoding = 'PNG'
  licence = 'unknown'
  consent = 'unknown'
  source_reference = 'synthetic-fixture'
}
$fixture | ConvertTo-Json -Compress | & $py -E -S -B -m dataset_lab --home $lab asset example --actor operator
& $py -E -S -B -m dataset_lab --home $lab inspect example
& $py -E -S -B -m dataset_lab --home $lab review example --actor operator --state 'Pending Review' --reason 'Synthetic workflow exercise'
& $py -E -S -B -m dataset_lab --home $lab validate
& $py -E -S -B -m dataset_lab --home $lab summary --dataset demo
& $py -E -S -B -m dataset_lab --home $lab summary
& $py -E -S -B -m dataset_lab --home $lab export
& $py -I -S -B dataset_lab/tests/test_lab.py -v
~~~

Asset input is a single compact JSON object on stdin. The example hashes and geometry are synthetic. Use UTF-8 for non-ASCII metadata. Commands return JSON and validation errors exit nonzero. No real asset intake is authorized.

## Metadata contract

- Dataset and asset IDs share one namespace. IDs and actor pseudonyms use lowercase letters or digits initially, then those characters or underscore, period, colon or hyphen, maximum 96 characters. Dataset creation takes a name. The only role is development.
- Required asset fields are dataset_id, category, sha256 (original bytes, 64 lowercase hex), width and height (positive integers), encoding (uppercase native format code). Optional phash is a supplied 64-bit perceptual hash represented by 16 lowercase hex characters.
- Category codes are authentic (including benign exports), fully_generated, conventional_local and generative_local. These are declared ground truth awaiting verification. regions is a list of descriptions. Supply camera, source_reference, editor and editor_version, generator and generator_version where known. Tool names and versions must come in pairs.
- source_id is the original asset, parent_id the immediate derivative parent, donor_ids a list of donor assets. Register ancestors first. Links must resolve within the same lab. Earlier-only references prevent cycles. scene_ids and subject_ids are lists of stable pseudonymous IDs. Do not use a shared unknown identifier.
- licence and attribution are text. consent accepts unknown, granted, denied or not_required. training_overlap accepts unknown, known or screened. Missing fields signify missing evidence. Never infer clearance. mask_kind is none, prompt, proposed or reviewed. Non-none masks require mask_sha256 and mask_provenance. The lab records assertions without verifying pixels, rights or reviewer independence. Prompt masks are never promoted.
- Exact repeated SHA-256 values remain separate IDs in a shared connected family. Declared lineage, donors, subjects and scenes join components transitively across development datasets using the existing pure [families function](research/phase5c/stage1/governance.py). No protected files, enrollment or allocation functions are used. Family IDs hash sorted component membership and may change until frozen. Per-dataset summaries use global family IDs. Perceptual similarity alone does not merge records.
- Each dataset and asset starts Quarantined with eligibility not_admitted. Quarantined can enter Pending Review or Rejected. Pending Review can enter Reviewed, return to Quarantined or be Rejected. Reviewed can become Frozen, return to Quarantined or be Rejected. Frozen and Rejected are terminal. Every transition requires a reason and actor. Local edits require a source link before Reviewed. States record administrative workflow only. Even Frozen is scientifically ineligible.
- Only Quarantined datasets take new members. A frozen dataset requires every member Frozen or Rejected. Rejected and frozen datasets block member transitions. A new asset cannot extend a family containing a frozen asset or a member of a frozen dataset. Metadata is immutable after creation. Correct errors before freezing by rejecting the bad entry and creating a fresh ID. No history rewriting.

## Storage and trust boundary

[Lab](dataset_lab/store.py) uses dataset-lab.sqlite3 under the chosen directory. Use init explicitly for creation and upgrades. Back up the entire closed directory before migration. Schema v1 stores canonical JSON events, sequence, predecessor and SHA-256 digest with ordered-insert and update/delete guards. Schema v2 adds a transactional head checkpoint initialized from the verified v1 journal. SQLite application_id distinguishes this format. Unknown schemas fail closed. No downgrade or automatic import.

BEGIN IMMEDIATE serializes writers. Each write verifies and replays the journal, checks the proposed event and commits the event and head together. Validation checks SQLite integrity, schema, chain, head, field and transition rules. Inspection derives state, UTC creation/modification timestamps and review history. For a trusted local operator the journal is queryable via SQLite in read-only mode in sequence order. A privileged editor could replace the journal and head together. No external trust anchor, signatures, encryption or account authentication is provided.

Manifest v1 exports all development records, review histories, family IDs, summary, schema version and journal head to manifest-v1-<head>.json in the private directory. Identical heads cannot overwrite prior exports. The head identifies the journal, not a signed manifest. Keep snapshots and databases outside Git. No supported synchronization with the production vault or evaluation partitions. Replay is designed for small local collections.
