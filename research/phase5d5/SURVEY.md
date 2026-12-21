# Detector review and integration decisions

The unit of interest is a local change within a potentially genuine photo. A synthesis classifier has a different endpoint. Code permissions and model/data rights are separate. "Unclear" means commercial permission has not been established. No row grants production clearance. W means a checkpoint release/reference was found, not that its external download was independently tested. Cost for the five selected heads is the measured RTX 3050 forward median / largest CUDA allocation on the archived 64-input stress run, excluding load. Other costs describe architecture, with no comparable local timing. A dash in the JPEG column means no comparable recompression result verified here, never a robustness guarantee.

## Shortlist

|Head and sources|Rights and weights|Input and returned evidence|Cost seconds / GB|JPEG and decision|
|---|---|---|---|---|
|[TruFor](https://arxiv.org/abs/2212.10957) [code](https://github.com/grip-unina/TruFor)|Research/noncommercial, local|Oriented RGB, long edge at most 1024, score, anomaly and reliability|0.209 / 0.755|Retain anchor. Response on the portrait moved from .111 to .235 after Q50.|
|[FUSED So-Fake](https://arxiv.org/abs/2608.28302) [code](https://github.com/AntonNuzhdin/FUSED) [weights](https://huggingface.co/aonuzhdin/FUSED)|Local, commercial rights unresolved|RGB 512, classifier and map|0.921 / 2.048|Retain complementary anchor. Portrait .827 to .001 at Q50.|
|[FUSED OpenSDID](https://arxiv.org/abs/2608.28302) [code](https://github.com/AntonNuzhdin/FUSED)|Local, same unresolved terms|RGB 512, classifier and map|0.372 / 2.048|Correlated alternate training domain. Recorded JPEG inputs. Ablation only.|
|[Detective SAM](https://proceedings.iclr.cc/paper_files/paper/2026/hash/262dd62fd1bbb30d6a6b4d578f5e65ff-Abstract-Conference.html) [code](https://github.com/Gertlek/DetectiveSAM)|MIT wrapper, separate SAM2 and weight terms, local|RGB 512, mask. Derived top-1% mean for fusion|0.177 / 0.506|AI-edit-specific spatial comparator with JPEG observations. Ablation only.|
|[CAT-Net](https://openaccess.thecvf.com/content/WACV2021/html/Kwon_CAT-Net_Compression_Artifact_Tracing_Network_for_Detection_and_Localization_of_WACV_2021_paper.html) [code](https://github.com/mjkwon2021/CAT-Net)|Archived audit lists Apache-2.0 code and CC BY 4.0 weights, verify mirror and attribution before use|Original compatible JPEG coefficients and RGB, map only|0.709 / 0.666|Useful compression trace, 56 eligible JPEGs, eight unsupported PNGs. Keep spatial only.|

## Alternatives screened

|Method and sources|License / release|Input, output and cost driver|JPEG evidence and disposition|
|---|---|---|---|
|[MVSS-Net](https://ieeexplore.ieee.org/document/9789576/) [code](https://github.com/dong03/MVSS-Net)|Unclear, W|RGB, multi-view CNN, score and mask|Postprocessing experiments in paper. Historical training overlap limits independence.|
|[PSCC-Net](https://arxiv.org/abs/2103.10596) [code](https://github.com/proteus1991/PSCC-Net)|MIT code, W|Resized RGB, multiscale correlations, both|Compression studied, modern edit transfer unverified.|
|[SparseViT](https://arxiv.org/abs/2412.14598) [code](https://github.com/scu-zjz/SparseViT)|CC BY 4.0 repository, W|RGB patches, sparse transformer, mask|—. Related initialization in FUSED limits novelty of evidence.|
|[HiFi-Net](https://arxiv.org/abs/2303.17111) [code](https://github.com/CHELSEA234/HiFi_IFDL)|MIT code, W|RGB hierarchy, class outputs and mask|—. Broader forgery taxonomy, separate calibration needed.|
|[ObjectFormer](https://arxiv.org/abs/2203.14681) [code](https://github.com/wdrink/Objectformer)|Unclear, limited W|RGB and frequency features, transformer, both|JPEG perturbations evaluated. Released training domains differ.|
|[UnivFD](https://arxiv.org/abs/2302.10174) [code](https://github.com/Yuheng-Li/UniversalFakeDetect)|MIT code, W plus CLIP|RGB CLIP ViT-L/14, global score|—. Origin only.|
|[C2P-CLIP](https://arxiv.org/abs/2408.09647) [code](https://github.com/chuangchuangtan/C2P-CLIP-DeepfakeDetection)|Unclear, W|RGB CLIP, global score|—. Origin only.|
|[NPR](https://arxiv.org/abs/2312.10461) [code](https://github.com/chuangchuangtan/NPR-DeepfakeDetection)|Unclear, W|Neighbor residual CNN, global score|Compression and blur tests do not certify local edits.|
|[AIDE](https://arxiv.org/abs/2406.19435) [code](https://github.com/shilinyan99/AIDE)|MIT code, W|Patch frequency and semantic branches, global score|—. Extra backbone cost and global endpoint.|
|[SAFE](https://arxiv.org/abs/2408.06741) [code](https://github.com/Ouxiang-Li/SAFE)|Apache-2.0 code, checkpoint directory; weight terms unconfirmed|RGB transforms and frequency features, global score|—. Needs separate local evidence.|
|[Effort](https://proceedings.mlr.press/v267/yan25b.html) [code](https://github.com/YZY-stack/Effort-AIGI-Detection)|Commercial terms and current download unconfirmed|Vision encoder with orthogonal adaptation, score|—. Origin only.|
|[Community Forensics](https://arxiv.org/abs/2411.04125) [code](https://github.com/JeongsooP/Community-Forensics)|MIT code, local W|RGB 384 ViT-S, global score|—. Preserve independent origin task.|
|[FakeShield](https://arxiv.org/abs/2410.02761) [code](https://github.com/zhipeixu/FakeShield)|Apache-2.0 code, W, downstream terms|Image plus instructions, VLM and mask decoder, text decision and mask|—. Large dependencies, no verified 4 GB runtime.|
|[SIDA](https://arxiv.org/abs/2412.04292) [code](https://github.com/hzlsaber/SIDA)|Unclear, W references|Multimodal prompt, class, explanation and mask|—. Same memory constraint.|

## Selection and statistical tools

[SegFormer paper](https://arxiv.org/abs/2105.15203) and [repository](https://github.com/NVlabs/SegFormer) have separate NVIDIA research terms. [ADE semantic head](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512) and [ATR human parser](https://huggingface.co/mattmdjaga/segformer_b0_clothes) are proposal sources only. Commercial training-data and checkpoint permissions require separate review. [SAM 2 paper](https://arxiv.org/abs/2408.00714) and [repository](https://github.com/facebookresearch/sam2) use the existing Apache-2.0 model. [SCHP](https://arxiv.org/abs/1910.09777) [repository](https://github.com/PeikeLi/Self-Correction-Human-Parsing) was considered as a larger alternative. [LightGBM paper](https://papers.nips.cc/paper/6907-lightgbm-a-highly-efficient-gradient-boosting-decision-tree) and [MIT code](https://github.com/microsoft/LightGBM) supply CPU boosting. Logistic regression, predictive stacking, calibration and metric primitives use [scikit-learn](https://jmlr.org/papers/v12/pedregosa11a.html) [BSD code](https://github.com/scikit-learn/scikit-learn).
