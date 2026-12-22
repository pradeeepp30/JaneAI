# Localization at multiple input scales

## Inputs, references and operating points

The manifest identifies each source, derivative, control, mask and development partition. The six source/edit PNG families have aligned reference masks. The seven matched JPEG observations include four re-encodes of two parents and one additional large image. Retain each parent in a single partition. Lossy variants use the parent's annotated footprint. No claim about synthesized pixels outside that footprint follows from JPEG byte differences.

The coffee/chelsea fixtures share a donor-connected family. The additional grayscale source is Lav Varshney's CC0 camera photograph. The brick donor was obtained from CC0Textures and geometrically transformed by the distributor. The pinned v0.22.0 source URLs and byte digests are in acquisition.json. A brick patch at fixed coordinates is a constructed splice with an exact changed-pixel mask. These public sample images could have appeared during pretraining. Reuse permissions and source provenance are documented by the distributor. [scikit-image data documentation](https://scikit-image.org/docs/0.25.x/api/skimage.data.html)

## Geometry and inference

A request is identified by source digest, model and checkpoint, scale, oriented source box, encoded dimensions, orientation, display geometry, wrapper precision and experiment signature. The signature binds versions, code, hardware, protocol and cases. Atomic map writes precede atomic record writes. Cached records and map bytes are rechecked on resume. A different request signature produces a different native map name. Run another specification under a fresh version directory. To cancel between crops, create an empty results/phase5b4/CANCEL file. Remove that marker before resuming. Python errors, CUDA allocation failures and unsupported formats retain distinct records; no automatic resolution substitution occurs.

RGB crop boxes are half-open. Decode and orient once, crop without padding, execute the released model, then bilinearly restore the native response into the exact source box. TruFor preserves source pixels up to its long-side bound. The 384 comparison explicitly resamples the full field of view. The two FUSED models and DetectiveSAM normally consume 512-square representations. A FUSED crop sees a smaller source field of view upsampled to the same network grid. The separately identified native probe requests original dimensions for one unmasked input above the TruFor default long-side limit, capped at one megapixel; it contributes only resource and response measurements.

CAT-Net decodes original quantized luminance DCT coefficients and the quantization table with the existing production code. Its comparison uses one full padded window and the archived production mosaic of block-aligned windows. The wrapper crops off padding and applies the original display orientation. Window records contain native logit dimensions independently of the restored output dimensions. Unsupported PNGs retain an explicit status. No individual JPEG crops are recompressed.

The main tapered mosaic uses a separable Hann window floored at 0.05 and divides by the sum of valid weights at each pixel. Uniform blending and per-pixel maximum use the same measured tile responses. Zero coverage yields NaN. Region counts use 8-connectivity. The seam diagnostic marks four pixels on either side of internal tile edges. Differences at these bands can reflect both loss of crop context and processing by the model. The focused hybrid uses the highest mean full-frame-response tile, with fixed raster order for ties, and retains the coarse observation outside it. Its recorded fine coverage is distinct from final hybrid coverage. The raster control uses the same one-request budget.

## Cross-scale decisions

The simple policies average or maximize global and local evidence or intersect their binary masks. Scale support keeps a fine component with at least four coarse-positive pixels and 15% directional support. Fine rescue adds a component to the global mask if it occupies at most 5% of the source, has at least four pixels, peak at least .85 and mean at least .65, and less than 80% of its area in the seam band. The reliability arm requires mean measured TruFor reliability of .55 where available. The second-detector arm also requires four positive pixels in the other model's global map. The source coordinate box, model, scale, responses, seam fraction, coarse overlap, other-detector overlap and decision are available in the geometry records. Individual contributing crops are resolved through their recorded boxes and IDs. There is no transitive merging. Repeated scales from one model are correlated.

Use per-image metrics on full coverage. Undefined precision and ranking metrics remain empty. Binary policy masks have no continuous ranking. The inherited ranking evaluator subsamples very large grids. The 1%, 2% and 5% budgets use the mean highlighted fraction on the identical six control PNGs. The family bootstrap is descriptive and resamples each matched source once per draw. Small numbers of families, reuse during development and multiple comparisons limit inference. The end-to-end spot check measures local byte verification, decode, coarse and selected tile forwards, restoration and fusion in a single call sequence. Separate tile times in aggregate CSVs exclude model loading and the original coarse forward. Cached baseline rows with zero additional tile seconds still require baseline inference in a live system.

## Research context

- Paweł Korus and Jiwu Huang, *Multi-Scale Fusion for Improved Localization of Malicious Tampering in Digital Images*, IEEE Transactions on Image Processing, 2016, DOI 10.1109/TIP.2016.2518870. They evaluated multiple window scales for JPEG tampering maps, including spatially regularized fusion. Their work establishes precedent for trading fine localization against reliable evidence in larger windows. [Authors' publication](https://pkorus.pl/publications/2016-tip-multiscale-jpeg)
- Paweł Korus and Jiwu Huang, *Multi-scale Analysis Strategies in PRNU-based Tampering Localization*, IEEE Transactions on Information Forensics and Security, 2017, DOI 10.1109/TIFS.2016.2636089. Content-dependent fusion and adaptive scales address local reliability for sensor-pattern evidence. That prior art limits any claim for novelty of focused windows or cross-scale support here. [Authors' publication](https://pkorus.pl/publications/2017-tifs-multiscale-prnu)
- Olaf Ronneberger, Philipp Fischer and Thomas Brox, *U-Net: Convolutional Networks for Biomedical Image Segmentation*, MICCAI 2015, arXiv:1505.04597. Overlap-tile segmentation preserves usable context in dense prediction. Its cell-segmentation results cannot establish that a forensic detector tolerates artificial crop boundaries. [Paper](https://arxiv.org/abs/1505.04597)
- Fatih Cagatay Akyon, Sinan Onur Altinuc and Alptekin Temizel, *Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection*, ICIP 2022, arXiv:2202.06934. Slicing increased effective object scale in aerial detection benchmarks. The present experiment evaluates pixel overlap and false regions on forensic inputs. [Paper](https://arxiv.org/abs/2202.06934)
- Myung-Joon Kwon, Seung-Hun Nam, In-Jae Yu, Heung-Kyu Lee and Changick Kim, *Learning JPEG Compression Artifacts for Image Manipulation Detection and Localization*, IJCV 2022, DOI 10.1007/s11263-022-01617-5. CAT-Net uses spatially organized DCT coefficients. Re-encoding a crop changes the evidence on which this detector depends. [Paper](https://arxiv.org/abs/2108.12947)

## Reproduction

Run from the repository root with the established environment, local checkpoints and prior archives. Execute each GPU command after its predecessor exits. The optional viewer uses Streamlit and reads local artifacts.

    python -m scripts.phase5b3_verify
    python -m scripts.phase5b4_inputs
    python -m scripts.phase5b4_run
    python -m scripts.phase5b4_timing
    python -m scripts.phase5b4_native
    python -m scripts.phase5b4_score
    python -m scripts.phase5b4_summary
    python -m scripts.phase5b4_verify
    python -m pytest -q
    python -m streamlit run scripts/phase5b4_viewer.py

The delivered manifest verifies the recorded run. Timing measurements vary across new runs. Preserve the delivered archive and use a separate checkout/output version for a fresh measurement and seal. The input step retrieves the two pinned public sample files. Source media, model weights and binary maps stay in local data and results directories.

