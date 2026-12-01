SAM2 image architecture vendored from facebookresearch/sam2 at
2b90b9f5ceec907a1c18123530e92e794ad901a4. Meta Platforms, Inc. and affiliates;
Apache-2.0, retained in third_party/SAM2_LICENSE.txt.

Changes: package-relative namespace src.models._sam2, empty package initializers
(no global Hydra mutation), weights_only=True for the unused optional Hiera loader,
and a small image-only builder reading the committed YAML with the official
default decoder stability settings. No CUDA extension, video predictor, remote
model code, or compilation is used. Pure PyTorch image inference runs on the
project's existing torch 2.2.2; the upstream bundle recommends torch >=2.5.1.
Strict checkpoint loading and native-module output parity are verified separately.
