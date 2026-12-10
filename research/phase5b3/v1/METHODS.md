# Interpreting the spatial experiments

## Prior art

| Publication | Relation to this experiment |
| --- | --- |
| P. Korus and J. Huang, *Multi-Scale Fusion for Improved Localization of Malicious Tampering in Digital Images*, IEEE Transactions on Image Processing, 2016, DOI 10.1109/TIP.2016.2518870. [Authors' paper and implementation](https://pkorus.pl/publications/2016-tip-multiscale-jpeg) | Earlier work fuses spatial responses from multiple JPEG analysis windows with spatial regularization. Here the graph stores direct component correspondences across detector identities. Scale and spatial dependence already have published precedents. |
| H. Mareen, L. De Neve, P. Lambert and G. Van Wallendael, *Harmonizing Image Forgery Detection & Localization: Fusion of Complementary Approaches*, Journal of Imaging 10(1), 2024, DOI 10.3390/jimaging10010004. [Paper](https://www.mdpi.com/2313-433X/10/1/4) | The authors explicitly study complementary forgery methods. Their rationale predates this detector combination. The present comparison measures component selection under control-area ceilings. |
| F. Guillaro, D. Cozzolino, A. Sud, N. Dufour and L. Verdoliva, *TruFor: Leveraging all-round clues for trustworthy image forgery detection and localization*, CVPR 2023, arXiv:2212.10957. [Paper](https://arxiv.org/abs/2212.10957) | TruFor combines RGB with a learned noise fingerprint and emits pixel reliability. The experiment consumes that learned output and measures its effect on direct component overlap. Reliability has no interpretation as an independently calibrated probability of tampering. |
| M.-J. Kwon, S.-H. Nam, I.-J. Yu, H.-K. Lee and C. Kim, *Learning JPEG Compression Artifacts for Image Manipulation Detection and Localization*, IJCV 2022, DOI 10.1007/s11263-022-01617-5. [Paper](https://arxiv.org/abs/2108.12947) | CAT-Net exploits spatially organized DCT coefficients. Matched quality and subsampling arms probe this dependence while holding the original edit footprint fixed. A PNG provides no native JPEG coefficients. |

These precedents cover spatial fusion, complementary traces and learned reliability. The search establishes prior art for the broad approach. It cannot establish priority for any particular component rule. The contribution evaluated here is an implementation and a measured development comparison.

## Evidence and graph contract

A record binds source digest, detector identity, checkpoint digest, revision, encoded and oriented geometry, response meaning, native map and execution status. Completed maps must have finite values in range. Retain the learned TruFor reliability as a separate native array. Other detectors can lack this field. Show an unavailable method explicitly when its prerequisites fail.

Coordinates use half-open boxes in oriented display pixels. Bilinear interpolation restores continuous fields before thresholding at 0.5. Binary masks use nearest-neighbor alignment. Published masks in this comparison already match the oriented grid. CAT-Net restores orientation within the wrapper. Applying another EXIF transform to its map would rotate it twice.

At most 256 components per detector enter the graph, ordered by pixel area and then component identifier. Each node has detector and source, area, centroid, bounding box, response quantiles, mean and maximum, contour perimeter, compactness, border contact and available reliability statistics. Edges join distinct detectors. Directional support divides exact intersection pixels by each endpoint area. Symmetric support divides by the smaller area, so a completely contained small component can support a considerably larger one. Bounding-box distance is a coarse proximity measure. Each candidate retains endpoint pixels directly, without traversing graph paths. Morphological filling can add pixels inside an unsupported hole. Inspect the refinement separately when interpreting boundaries.

Use the viewer to inspect a source, a learned reliability field, individual masks, direct edge attributes, selected endpoint IDs and disagreement. The detector-inventory file describes the semantics and constraints of each model. A descriptive region category never establishes that the image is authentic or manipulated.

## Reproduction

From the repository root in the established virtual environment, run these commands in order. Model acquisition needs the locally staged checkpoints and development data. A repeated collection verifies cached records and map files. The core experiments load one GPU model at a time. Summary tables and the viewer operate on cached evidence.

    python -m scripts.phase5b3_maps
    python -m scripts.phase5b3_evaluate
    python -m scripts.phase5b3_summary
    python -m scripts.phase5b3_verify
    python -m pytest -q
    python -m streamlit run scripts/phase5b3_viewer.py

Standalone baselines retain their native continuous scores. Rank pooling is within each input. Binary policies have undefined pixel ranking metrics. File-based research results and the viewer are independent of upload analysis.
