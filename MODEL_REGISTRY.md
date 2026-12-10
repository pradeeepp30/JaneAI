# JANE AI model registry audit

`config/models.yaml` is the global registry. Localizers use separate adapters, installers and JSON profiles. “Enabled” describes defaults, “cached” describes a particular on-disk artifact, and neither establishes accuracy. `GET /models` and file inventory were checked during the audit. Included labels are model semantics, never UI verdicts.

## Global and face checkpoints

| Detector | Source and revision | Local audit state | Routing and labels |
|---|---|---|---|
| B-Free DINOv2-B/14 | `checkpoints/bfree/BFREE_dino2reg4`. Official release and converted safetensors. See `config/model_configs/bfree.json`. | Installed, enabled, loaded reported. Reported tensor file 346,123,148 bytes. | Whole-image synthesis; up to five native views. Released binary logit maps to LABEL_0 real, LABEL_1 fake. |
| DDA DINOv2-L/14 | `Junwei-Xi/Dual-Data-Alignment@4390d9023899196b437480bb6a441915ef5d816c`. `DDA_ckpt.pth`. | Enabled and loaded reported. UI `cached=false` tests the wrong artifact name. | Whole image, native center 336 px view; reviewed DINOv2/LoRA adapter; LABEL_0 real, LABEL_1 fake. |
| GenD PE-L/14 | `yermandy/GenD_PE_L@4fd5a38cf071af2640d314110826ed5cd25cab88` | Enabled, cached, 1,264,456,640-byte tensor reported. | Face crops in combined mode, release 224 px transform. LABEL_0 real, LABEL_1 fake. |
| GenD CLIP-L/14 | `yermandy/GenD_CLIP_L_14@891ce014a0308386c4d7d25b3dcf436a22db5504` | Enabled, cached, 1,215,928,160-byte tensor reported. | Face crops in combined mode; release-supported binary label order 0 real, 1 fake. |
| Community Forensics ViT-S/16 | `OwensLab/commfor-model-384@6076002bf0d9dd37537f965ee2f06f826c333b61` | Cached, disabled by default, outside combined fit. | Synthetic image research detector (384 px). Binary head 0 real, 1 fake. |
| Deep-Fake-Detector-v2 (ViT) | `prithivMLmods/Deep-Fake-Detector-v2-Model@3a99ae26f52c7ac7c3a53103b6cf3a8b617f7093` | Cached, disabled by default, outside combined fit. | YAML maps `Deepfake` / `Realism` and aliases. |
| Deepfake-ViT (ashish-001) | `ashish-001/deepfake-detection-using-ViT`, no pinned revision in YAML | Cached, disabled by default. | Published order reversed from common fallback: LABEL_0 fake, LABEL_1 real. |
| Deep-Fake-Detector-v1 (SigLIP) | `prithivMLmods/Deep-Fake-Detector-Model`, no pinned revision in YAML | Cached, disabled by default. | YAML maps Fake/Real and configured aliases. |
| Fine-tuned ViT, Swin and DeiT | `checkpoints/vit`, `checkpoints/swin`, `checkpoints/deit` | Directories absent. Auto-enable supported for a valid local checkpoint, but combined fit must explicitly include it. | `scripts/train.py` produces HF classifier checkpoints. Mapping comes from local config and registry aliases. |

Label resolution is in `src/utils/labels.py` and `src/models/wrapper.py`. Named adapters use local metadata or official release order where the underlying model lacks labels. Clip-to-face and image-level decisions have separate semantics. Avoid changing labels or preprocessing in a registry refactor without a fingerprint change and regression evaluation.

## Manipulation localization, provenance and attribution

| Integration | Release and measured status | Output / constraints |
|---|---|---|
| TruFor | GRIP-UNINA revision `ae54475df6f41a491d7615100feb19263dec13f7`, active safetensors in `checkpoints/trufor`. Installed and scheduled. | Image score, anomaly pixels and model reliability. Global localizer path defaults to 1,024 px; optional tiled preview. Standalone and advanced profiles differ. |
| CAT-Net v2 | Official architecture/config revision `5eb85900b0e72423c95a8d41bc835b86c8671f8a`. Weight mirror `jtz18/CAT-NET@2ced5df408b6e74ee83aa7f95c0792045fae4efc`. Installed. Native CPU rotation test passed. | Native coefficients and RGB raster for grayscale/RGB JPEG, block-aligned 512 px tiles/384 stride, maximum 36 windows. Produces a localization map, no validated product verdict on its own. Authors' archive byte parity with the mirror is unverified. |
| DetectiveSAM | Official code revision `2ca86f12f6bab76ed693ddf105f7baa23f10b991`, weights `Gertlek/DetectiveSAM@a90e147e985ef8f532d3b38d9319e494275201a9`; Meta SAM2 pinned separately. Both releases present. | Newer-editor variant scheduled by installed policy. Top mask response statistics; no image classification head. Older variant is development-only. |
| FUSED OpenSDID and So-Fake | Code revision `e8580ebad33decf0787a96133af4fafee640e024`, weights `aonuzhdin/FUSED@b7dfe0cb2d2f8fc8fd9e6ebea5f7185cfa8e1af7`. Pinned ConvNeXt-XXL semantic weights. Installed and scheduled. | Image classifier and tamper localization maps. So-Fake also has an independent review cutoff. No validated universal editor attribution. |
| MVSS-Net | Official architecture commit `cc2aed77a823723015f95e4a6a3e344f3ddb7ccc`, CASIA weights, localized installer. Files present, opt-in. | Official-protocol maximum map score and separate optional evidence. File presence is not a fresh inference check. |
| OpenFake attribution | `bendavidsteel/openfake-swinv2-base@90837e19c45b9a49af435d35071114ba1448c239`; companion attribution head at `000944122ba497638fc88eea671dbe998fe635da`. | Local CPU prototype similarities gated by synthesis/local evidence. “Possible match” or explicit unknown/unavailable. Does not confirm editor. Outside the generic model manager. |
| C2PA, metadata and SRM | C2PA SDK installed; Pillow metadata is separate. No validated standalone SRM checkpoint. | Embedded original-byte verification is offline. High-pass and ELA are heuristics; their availability does not imply an SRM model. |

## Hugging Face and artifact lifecycle

- `ModelWrapper.load` uses Transformers `AutoConfig`, `AutoImageProcessor` and `AutoModelForImageClassification` with remote code disabled. DDA, B-Free and the GenD/Community research adapters instantiate local architecture code and fetch the exact declared files. FUSED and DetectiveSAM installers fetch local release artifacts. Runtime forwards analyze pixels locally.
- `src/api/investigations.py:queue_download` accepts only pinned nonlocal registry entries. `download_model` uses local cache first and downloads an allowlist of tensor/config files when online. `HF_HUB_OFFLINE=1` is the documented mode. Credentials remain server side. The generic manager does not represent DDA's PyTorch file, separate dependencies or localizer identities; readiness requires a per-model artifact manifest. File-count progress is implemented, not guaranteed byte-level progress.
- Installed global profiles include `config/combined.json`, face calibration and input-scope profiles. Installed local profiles include `config/local_edits.json` and `config/advanced_edits.json`. Stacking pickle, a production multimodal profile, and the older taxonomy profile were absent. Development fits under `results/` do not activate a deployment artifact.
- Checkpoint, code revision, expected filename, digest, source, input scope, label map, device/precision protocol, individual code/weight license and known dependencies should travel together in a future manifest. A registry entry or a successful download is not license clearance or a calibration claim.

## Deployment eligibility

The local [third-party notices](THIRD_PARTY_NOTICES.md) record B-Free/TruFor informational and nonprofit terms, DDA Apache-2.0 adapter terms, separate GenD / Community Forensics notices, DetectiveSAM MIT code with separate weight terms, FUSED's missing root license at the reviewed revision, no root license for the pinned MVSS-Net source, and CAT-Net Apache-2.0 code / CC BY 4.0 weight terms. Treat model source, checkpoint, backbone, training and benchmark datasets as separate rights checks. Confirm terms for each intended use before distributing or serving a commercial build.

## Core infrastructure update

The tables above describe the Phase 0 audit. The current classifier catalog uses config/checkpoint_manifest.json. Both previously unpinned classifiers now carry the exact installed revision in config/models.yaml. DDA cache checks include its official PTH file and GenD CLIP checks its secondary processor configuration. A cache-presence check inspects required files and sizes. Download preparation and cold model loading check their content digests. Local personal slots require safetensors, including complete shard indexes for sharded weights.

See [the Phase 1 report](PHASE_1_REPORT.md) for current installation and test results.

## Phase 3 spatial model registry

The localization_registry member of GET /models lists official architecture revisions, supported inputs and outputs, license summaries and expected tensor digests. files_present means required files exist. The loader performs integrity and strict model checks before inference. Both detectors executed on CPU and CUDA locally. TruFor exposes an image response, local anomaly response and reliability. CAT-Net exposes a local JPEG response. The classification registry, its personal checkpoint slots and calibration profiles retain their existing roles.

| Detector | Architecture revision | Local safetensors SHA-256 |
|---|---|---|
| TruFor | ae54475df6f41a491d7615100feb19263dec13f7 | 7bcbcd31fc896f60cac56654cdf1d739a3aefb72b29fd583939d9cc6b0d92b4e |
| CAT-Net v2 | 5eb85900b0e72423c95a8d41bc835b86c8671f8a | 9e537fcffda40eebd366ceabbec680523d456a817753d1953dab703633a6da71 |

Hardware observations and cold-load boundaries are recorded in PHASE_3_REPORT.md. No model weights are included in source control.

## Phase 5A evaluation inventory

Eight installed classifiers executed in the development study. B-Free, DDA and Community Forensics received whole images for origin evaluation. The five face classifiers received detected face inputs. Deep Scan additionally ran its frozen editing stack. CAT-Net evaluation requires original compatible JPEG coefficients. The three personal checkpoint slots still have no supplied trained weights. The experiment records identify checkpoint revisions and score semantics; the checkpoint manifest is included in the configuration hash. See research/BASELINE_EVALUATION.md for task-specific measurements.
