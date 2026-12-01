Local research architecture from AntonNuzhdin/FUSED, revision
e8580ebad33decf0787a96133af4fafee640e024 (FUSED preprint, August 2026).
SparseViT backbone retains its original authorship notice. No root LICENSE was
provided at that revision; this local integration does not establish rights for
broader redistribution. See the official repository and resolve those rights
before publishing a bundle. Checkpoints remain gitignored local downloads.

The public JANE AI repository omits the vendored FUSED implementation. A
checkout of that repository reports FUSED unavailable unless the reviewed local
implementation is installed separately. The checkpoint installer fetches
weights only.

Changes: package imports use src.models._fused, the frozen semantic constructor
sets pretrained=False and the wrapper strictly loads a pinned checksum-verified
timm safetensors instead; the unused SparseViT training loader is weights-only.
Native forward equations are unchanged. Native task loading ignores extra old
tensors: the wrapper permits only the four observed obsolete fields and requires
every live task tensor. Semantic weights load strictly, excluding only the unused
classification head as in native num_classes=0 loading.

Inference stores conv/linear weights in FP16 for the 4 GB GPU, keeps normalization
in float32, and uses CUDA autocast. So-Fake uses channels-last storage, OpenSDID
contiguous. These are explicitly evaluated local protocols, not a reproduction
claim for the paper's reported accuracy. Image input is native 512x512 bilinear
resize and ImageNet normalization; label meanings are documented in
config/model_configs/fused.json and mapped via config/models.yaml.
