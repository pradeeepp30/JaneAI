# Reproduce the public intake

From the repository root in PowerShell, use the existing Python environment. The Stage 7 staged files, matching historical inputs and this phase's transfer cache are local prerequisites for offline replay. A fresh acquisition requires publisher availability. The cached catalog, per-file digests and transfer manifest pin the observed versions. A changed upstream file fails digest verification against the seal.

```powershell
.venv/Scripts/python -m research.phase5b7.verify
.venv/Scripts/python -m research.phase5c.stage1.acquire restore
.venv/Scripts/python -m research.phase5c.stage1.acquire cameras
.venv/Scripts/python -m research.phase5c.stage1.archives metadata
.venv/Scripts/python -m research.phase5c.stage1.traditional
.venv/Scripts/python -m research.phase5c.stage1.inventory
.venv/Scripts/python -m research.phase5c.stage1.verify
.venv/Scripts/python -m pytest -q
.venv/Scripts/python -m pip check
git diff --exit-code v0.4.0 -- config src/models
git diff --check
```

The camera command selects the first four distinct makes meeting item-level CC0, size and publisher digest requirements in the cached catalog. CG-1050 selects original IDs 16–19 with the spreadsheet's first copy-move member. Metadata lookup is restricted to COCO IDs 135561 and 173008 from the TGIF training intake. COCO's public val2017 identifies the publisher split, independent of JANE's roles.

The ZIP reader checks requested byte ranges and member CRCs. The CG archive SHA in each member record is the publisher's checksum of the entire archive; the bounded download establishes local member hashes and CRCs. Successful range transfers are reusable. Failed transfers restart at the granularity of one object or range. The read-only verifier checks cached transfer contents, camera metadata, all 47 asset digests, the Stage 7 seal reference and regenerated governance outputs. The transfer log also preserves the unsuccessful initial lookup's public COCO train annotation prefix. The restore command retrieves this recorded diagnostic evidence alongside the analysis inputs. Earlier Stage 7 media remain in place.

The seal is an unsigned local integrity record. Use ordinary verification on replay. Maintainers creating a new version can use the verifier's explicit sealing option after review. Never overwrite an earlier version to reconcile a changed upstream source.
