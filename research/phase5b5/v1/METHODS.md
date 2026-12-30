# Reproducing the calibration study

## What a forecast means

A forecast is conditional on the task, sampling design, input representation, pipeline and checkpoint. The study's paired integrity data contain equal numbers of edited and control images by design. Population prevalence is unknown. A prior-odds correction would require an external prevalence and stable class-conditional score distributions. Neither was established.

The two origin detectors score synthetic generation. The GenD branches score face manipulation. The combined historical stack uses pinned model fingerprints and a face-presence feature as specified by its frozen configuration; it is evaluated only on consumed observations with its original split designation. Local TruFor emits a sigmoid integrity score and a separate learned pixel reliability field. FUSED emits a classification softmax and a spatial response. DetectiveSAM's top-pixel statistic is a pooling rule. CAT-Net produces a JPEG-specific spatial response. The fitted integrity margin and empirical rank are descriptive unless a separate probabilistic link is evaluated. The coefficients, revisions, checkpoint digests, spatial semantics, and production references are in detector-inventory.json. Missing models, unknown domains and failed execution have no negative evidentiary value. A verified C2PA signature is evidence about a signed assertion. It does not estimate an image-edit probability.

## Statistical implementation

The four fit roles rotate over the 17 known source families. Each has eight observations (two labels × four representation arms). The JPEG-aware stack uses standardized TruFor and FUSED So-Fake scalar scores, a JPEG indicator and its interactions with each detector, followed by logistic regression with C=1. The identity arm retains this link unchanged. Platt uses a nonnegative slope, a free intercept and a .005 squared-slope penalty in mean negative log likelihood. Beta uses log(x) and −log(1−x) with nonnegative coefficients, 1e−8 clipping and the same penalty on coefficients. Isotonic uses monotonic least squares with constant extension beyond the fit range. Those more flexible methods are evaluated on facial development scores only. All slopes refer to scores increasing with the positive label.

Temperature rescales the saved difference between positive and negative raw logits using a positive inverse temperature bounded from .01 to 100. Evaluate on four separate, previously consumed compression-study families with leave-one-family-out fitting. No inverse sigmoid is used to fabricate logits. The face/origin diagnostics have their own grouped four-fold refits. A hash-based origin group can ensure byte identity but cannot certify distinct source or donor identity. The combined facial baseline is a different, 90-image comparison set.

Brier and clipped log loss summarize probabilistic forecasts. Five fixed equal-width bins include the right endpoint in the final bin. Adaptive bins use unique within-evaluation forecast quantiles, without affecting fitting. Inspect counts because ECE and maximum bin error are unstable on small sets. The slope/intercept diagnostic regresses labels on clipped forecast log odds with a weak ridge regularizer. AUROC and AP measure discrimination. Predictions from separate folds may shift relative order even when each individual transformation is monotone.

For exploratory threshold selection, take the highest benign response and lowest positive response among the selection families. Keep the lower cutoff at or below .5 and the upper cutoff at or above .5. Equality and intermediate evidence abstain. The reported confidence margin is twice the absolute distance from .5; entropy uses natural logarithms. Between-detector score dispersion is descriptive because native scales differ. Unsupported format, score absence, profile identity mismatch and task incompatibility are separate reasons to suppress a calibrated decision. For the local research API, supply the trusted expected profile ID, observed arm, image format and independently resolved context. Matching strings alone cannot establish real-world domain membership.

Split-conformal analysis uses each family's worst true-label nonconformity. The finite-sample ceiling rank can exceed the number of available families. Here it does, so both labels remain possible. Group exchangeability, fixed preprocessing and disjoint groups would still be required for a future guarantee. Confidence bounds in the exploratory tables describe counts. Cross-fold dependence and development selection prevent interpreting them as certified operational limits.

The family bootstrap resamples the 17 paired family-average Brier differences, seed 2028, 2,000 draws. It conditions on the fitted fold predictions and omits model-refitting uncertainty. A matched PNG family held out for evaluation contributes no observations to the choice among three spatial cutoffs. A fold with no threshold meeting the per-control ceiling has no forecast. JPEG families with unresolved ancestry are descriptive only.

## Literature and acquisition sources

- John C. Platt, *Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods* (1999, Advances in Large Margin Classifiers chapter). A sigmoid links a classifier score to class frequency. Sparse or shifted data can yield an unsuitable link. [Author manuscript](https://home.cs.colorado.edu/~mozer/Teaching/syllabi/6622/papers/Platt1999.pdf)
- Chuan Guo, Geoff Pleiss, Yu Sun and Kilian Q. Weinberger, *On Calibration of Modern Neural Networks*, ICML 2017, PMLR 70. Temperature scaling acts on logits. Its low parameter count does not remove dataset-shift risk. [Proceedings](https://proceedings.mlr.press/v70/guo17a.html)
- Meelis Kull, Telmo Silva Filho and Peter Flach, *Beta calibration: a well-founded and easily implemented improvement on logistic calibration for binary classifiers*, AISTATS 2017, PMLR 54. The asymmetric link acts on bounded scores. The experiment constrains signs for monotonicity. [Proceedings](https://proceedings.mlr.press/v54/kull17a.html)
- Yonatan Geifman and Ran El-Yaniv, *Selective Classification for Deep Neural Networks*, NeurIPS 2017, arXiv:1705.08500. Abstention trades coverage for conditional error. Development risk at a chosen confidence cutoff needs independent replication. [Paper](https://arxiv.org/abs/1705.08500)
- Anastasios N. Angelopoulos and Stephen Bates, *A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification*, arXiv:2107.07511, 2021. Finite-sample rank corrections and exchangeability constrain prediction-set coverage. [Preprint](https://arxiv.org/abs/2107.07511)
- Xin Tong, Yang Feng and Jingyi Jessica Li, *Neyman–Pearson classification algorithms and NP receiver operating characteristics*, Science Advances 2018, DOI 10.1126/sciadv.aao1659. Type-I error control requires a suitable independent negative sample and an order-statistic procedure. [Publication](https://doi.org/10.1126/sciadv.aao1659)

The two new CC0 textures have publisher-documented transformations and no representative paired positive class. Quarantine them. GenImage provides a useful route to generator diversity, but training overlap and underlying source rights require review before admitting families. RAISE is a possible source of camera negatives; camera negatives alone cannot establish edit sensitivity. Acquire matched originals, donor IDs, controlled postprocessing and independent edit-mask review before allocating families to fit or validation. [Publisher provenance of the textures](https://github.com/scikit-image/scikit-image/blob/v0.22.0/skimage/data/_fetchers.py) · [GenImage](https://github.com/GenImage-Dataset/GenImage) · [RAISE](https://raise.dibet.univpm.it/raise/)

## Commands

Use the existing virtual environment from the repository root. Each experiment uses CPU and locally staged research inputs. The intake runner downloads two small version-pinned public PNGs on first use. Verify a delivered run before regenerating it. For a new run use a separate checkout or version directory; creation times change profile IDs while numerical fitting is deterministic.

    python -m scripts.phase5b4_verify
    python -m scripts.phase5b5_verify
    python -m scripts.phase5b5_intake
    python -m scripts.phase5b5_study
    python -m scripts.phase5b5_evidence
    python -m scripts.phase5b5_report
    python -m scripts.phase5b5_verify --seal
    python -m scripts.phase5b5_verify
    python -m pytest -q
    python -m streamlit run scripts/phase5b5_viewer.py

