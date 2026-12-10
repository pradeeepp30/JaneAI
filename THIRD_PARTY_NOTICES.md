# GenD

The GenD CLIP and PE adapters follow the model structure from
[yermandy/GenD](https://github.com/yermandy/GenD), by the authors of
*Deepfake Detection that Generalizes Across Benchmarks* (WACV 2026).

MIT License

Copyright (c) 2025 Andy

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

# Community Forensics

The Community Forensics adapter and evaluation transforms follow
[JeongsooP/Community-Forensics](https://github.com/JeongsooP/Community-Forensics).

MIT License

Copyright (c) 2025 Jeongsoo Park

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

# Dual Data Alignment (DDA)

The local DINOv2/LoRA adapter follows
[roy-ch/Dual-Data-Alignment](https://github.com/roy-ch/Dual-Data-Alignment),
Ruoxin Chen and collaborators, NeurIPS 2025. Apache-2.0 terms are retained in
`third_party/DDA_LICENSE.txt`. Only revision-pinned tensor weights are loaded.

# B-Free

The native-resolution five-view adapter follows
[grip-unina/B-Free](https://github.com/grip-unina/B-Free), Fabrizio Guillaro,
Giada Zingarini, Ben Usman, Avneesh Sud, Davide Cozzolino and Luisa Verdoliva,
CVPR 2025. Copyright (c) 2025 Image Processing Research Group of University
Federico II of Naples (GRIP-UNINA). All rights reserved.

Use, reproduction and modification are restricted to informational and nonprofit
purposes. The full required notice and terms are in `third_party/BFree_LICENSE.txt`.
This model is included for the local research/project evaluation requested here.
It is not a permissive commercial model.

# TruFor

The pinned local-manipulation inference architecture in `src/models/_trufor/`
comes from [grip-unina/TruFor](https://github.com/grip-unina/TruFor), revision
`ae54475df6f41a491d7615100feb19263dec13f7`, CVPR 2023, Fabrizio Guillaro,
Davide Cozzolino, Avneesh Sud, Nicholas Dufour and Luisa Verdoliva.
Copyright (c) 2023 GRIP-UNINA. All rights reserved. Use, reproduction and
modification are restricted to informational and nonprofit purposes. Full
TruFor and CMX notices are retained in `third_party/TruFor_LICENSE.txt` and
`third_party/TruFor_CMX_LICENSE.txt`. Local packaging changes are documented in
`src/models/_trufor/README.md`. This is a local research integration.

The official CocoGlide evaluation images derive from MS COCO/Flickr and GLIDE;
their source licenses and annotations are retained in the downloaded dataset's
README.txt and licenses.json. Neither dataset nor weights are committed.

# Advanced local-edit research candidates

DetectiveSAM model/adapters/perturbations follow Gert Lek and collaborators'
[official release](https://github.com/Gertlek/DetectiveSAM), commit
`2ca86f12f6bab76ed693ddf105f7baa23f10b991`. The MIT code notice is retained in
`third_party/DetectiveSAM_LICENSE.txt`. Its Hugging Face weight card marks terms
`other` and asks that release terms be finalized before broader redistribution.
Weights are local downloads only. The underlying Meta SAM2 image architecture is
pinned at `2b90b9f5ceec907a1c18123530e92e794ad901a4`, Apache-2.0 terms retained in
`third_party/SAM2_LICENSE.txt`. Local packaging/precision/cache changes are
documented in the two vendored package READMEs.

FUSED follows Anton Nuzhdin, Marcel Worring and Ivona Najdenkoska's
[official implementation](https://github.com/AntonNuzhdin/FUSED), commit
`e8580ebad33decf0787a96133af4fafee640e024`. This revision provides no root LICENSE;
this local research integration does not establish broader redistribution rights.
The SparseViT component retains its authorship notice. ConvNeXt-XXL semantic
weights are separately pinned from timm/OpenCLIP. See `src/models/_fused/README.md`
and the original repositories before distributing or commercially packaging any
of these components. Checkpoints are never committed or bundled.

The GPT-Image-1 output probe comes from the publisher's public audit subset of
`UCSC-VLAA/GPT-Image-Edit-1.5M`, pinned revision
`42152d8f391c69f05f83f55e8c4f6e1daa5299e0`. Its current annotation/documentation
terms are CC BY-NC-SA 4.0, with upstream images and provider terms reserved.
Dataset LICENSE and provenance documentation are retained with the downloaded
assets. Audit inputs are not automatically treated as authentic images.
# Optional MVSS-Net

The adapter loads the [official MVSS-Net](https://github.com/dong03/MVSS-Net)
architecture at commit `cc2aed77a823723015f95e4a6a3e344f3ddb7ccc` and the authors'
original CASIA checkpoint. The installer pins both SHA-256 digests. The upstream
repository supplies no root license at that revision. The files are downloaded
locally and excluded from distribution. Confirm reuse terms before redistribution.

# Optional CAT-Net v2

The adapter uses the [official CAT-Net network and configuration](https://github.com/mjkwon2021/CAT-Net/tree/5eb85900b0e72423c95a8d41bc835b86c8671f8a).
The authors list Apache 2.0 for CAT-Net code and CC BY 4.0 for the weights,
with separate notices for third-party components. The authors' Drive archive
could not be downloaded directly in this environment. The installer uses a
[checksum-pinned third-party copy](https://huggingface.co/jtz18/CAT-NET/tree/2ced5df408b6e74ee83aa7f95c0792045fae4efc),
loads its state strictly into the official architecture, and verifies the
converted tensor digest. Direct byte parity with the authors' archive remains
unverified. Checkpoints are local downloads. jpeglib reads the original JPEG
coefficients without transcoding.


## Phase 3 research attribution

The spatial adapters, coordinate records, connected-region summaries, alignment checks, evidence API and experiments are JANE AI integration work. The learned methods and trained weights retain the authorship and restrictions listed above. The release references for the numerical checks are the [TruFor inference script](https://github.com/grip-unina/TruFor/blob/ae54475df6f41a491d7615100feb19263dec13f7/test_docker/src/trufor_test.py) and the [CAT-Net inference script](https://github.com/mjkwon2021/CAT-Net/blob/5eb85900b0e72423c95a8d41bc835b86c8671f8a/tools/infer.py). Research integration does not grant commercial deployment or dataset redistribution rights.

## Phase 5A research data

CompEval lists CC BY-NC-SA 4.0. The GPT-Image-Edit publisher specifies component-based usage rights and noncommercial research. See research/DATASET_REGISTRY.md for the source links, selected release and dataset-specific restrictions. CASIA, IMD and AutoSplice viewer samples have unresolved upstream rights and family relationships. This evaluation reused local research media and exports aggregate measurements separately from source images.
