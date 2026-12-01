# JANE AI progress

## Phase 1 status

**Completed.** This phase recorded the code and local runtime baseline. The six Phase 1 documents are the only project changes made for this audit.

| Deliverable | Summary |
|---|---|
| [Project audit](PROJECT_AUDIT.md) | Capability and gap inventory, edited-photo failure mechanisms, performance and release risks. |
| [Architecture](ARCHITECTURE.md) | Runtime boundaries, frontend reuse, preprocessing, scoring and explainability. |
| [Implementation plan](IMPLEMENTATION_PLAN.md) | Phased tasks, dependencies, gates and regressions. |
| [Model registry](MODEL_REGISTRY.md) | Sources, revisions, local state, labels, cache behavior and licensing. |
| [Testing strategy](TESTING_STRATEGY.md) | Reproducible checks, independent data protocol, score parity and performance plan. |

## Verified in Phase 1

- 93 Python tests passed, including genuine model checks and native JPEG CAT-Net map geometry.
- TypeScript, Python dependency consistency and the npm production advisory scan passed within the installed environment.
- The running frontend and its health, model and benchmark endpoints responded. The upload smoke submitted one job and rendered results and a genuine explanation through the running service.
- The API selects the RTX 3050 on this workstation and reports 4 GiB VRAM. Historical profiling files remain separate from current checks.
- Active combined and local-review profiles are present. Runtime multi-stream and five-class hybrid profiles, optional stacking and fine-tuned ViT/Swin/DeiT directories were absent. No validated standalone SRM or ExifTool integration was found.

## Release gaps and next checkpoint

| Item | Evidence needed |
|---|---|
| Global score baseline | Pin reference media, artifact fingerprints and numeric fixtures before changes to Torch, preprocessing, thresholds or inference scheduling. |
| Edited-photo detection | Verified source groups for traditional, AI, mixed and benign edits, plus independent held-out testing. Retain the current uncertainty path until an eligible candidate passes. |
| Shared or commercial deployment | Review model and data rights, patch and requalify checkpoint loaders, and establish private service and case boundaries. Loopback use is the current design. |
| Remaining verification | Fresh Python 3.10–3.11 installs, visual browser/accessibility QA, full video and disconnected-cache regression, signed trusted C2PA fixtures, inference RSS and GPU cold/warm profiling, and independent detector accuracy were outside this audit run. |

Phases 2–10 are planned. The current Forensic Case File design is the UI baseline; future phase work depends on the gates in [Implementation plan](IMPLEMENTATION_PLAN.md).
