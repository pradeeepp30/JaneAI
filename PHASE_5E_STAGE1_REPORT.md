# Phase 5E.1 • Dataset Lab foundation

**PASS for the isolated metadata workflow. Scientific admission is disabled.** No Phase 5C data or production services were accessed. Native Windows and the existing scientific protocol remain unchanged.

- [Storage and migration](dataset_lab/store.py) implements a dedicated SQLite journal with schema identity, v1 to v2 migration, append guards, transactions, integrity checks and versioned private exports.
- [Governance](dataset_lab/rules.py) implements the four declared categories, development-only role, five workflow states, lineage and frozen-family protection. It reuses only the metadata grouping routine from the existing governance source.
- [CLI](dataset_lab/__main__.py) and [PowerShell guide](DATASET_LAB.md) cover initialization, synthetic entry, review, inspection, validation, summaries and export.

## Verification

PASS — 12 synthetic tests run with the following command from the checkout root.

~~~powershell
.\.venv\Scripts\python.exe -I -S -B dataset_lab/tests/test_lab.py -v
~~~

[Tests](dataset_lab/tests/test_lab.py) cover invalid inputs, duplicate IDs, exact duplicates, source/donor/derivative and scene/subject grouping, forbidden roles, review history, mask semantics, frozen records, migration, schema tampering, chain and head consistency, overwrite protection and a separate CLI process. The initial migration test constructed the current schema too early. The corrected fixture builds a v1 journal and verifies its digest survives upgrade. Temporary directories are removed by the tests.

NOT RUN — production regression suite, application startup, GPU or driver checks, inference, real image ingestion, dataset evaluation and protected partition operations. None are required for this metadata-only scope.

## Limits

No automatic admission, asset hashing from files, near-duplicate adjudication, licence verification, authenticated independent review or custodian handoff. Supplied hashes, labels and pseudonyms are assertions. Journal protection is local and cannot prevent a privileged rewrite. Metadata revisions, large-collection performance and independent validation remain outside this milestone. The [Phase 6 closeout](PHASE_6_CLOSEOUT.md), [evaluation proposal](EVALUATION_PLAN.md) and [frozen protocol](PHASE_5C_EVALUATION_PROTOCOL.md) retain their existing gates.
