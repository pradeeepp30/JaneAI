# Methods and reproduction

## Evidence boundaries

All matched image decisions concern local image integrity. TruFor supplies its global detection-head score, FUSED So-Fake and OpenSDID their native image scores, and DetectiveSAM a mask-derived statistic. The production local baseline calls the frozen specialist-union implementation with all four observed inputs. Its normalized review strength has its own operating cutoff. Whole-image origin (DDA) and facial manipulation (GenD) are separate questions. The optional task-evidence adapter can retain a native observation from a compatible provider without attaching a local-edit decision. Facial routing requires a valid face. Provenance accepts a structured verification result, including an absent credential; it supplies no manipulation decision. These three tasks have no matched cross-specialist routing benchmark in this study. The task and release inventory is archived in [Stage 5](../../phase5b5/v1/detector-inventory.json).

The four-role family splits and profiles are read from the verified Stage 5 archive. No Stage 6 fit uses evaluation labels. The evaluator joins truth only after routes finish. The evidence provider exposes a single selected head per call. Full-frame mask area can trigger spatial escalation. Only selected saved map outcomes enter its evaluation. JPEG strict retention uses previously computed original-byte coefficient evidence. PNG fine coverage for the focused arm comes from its selected crop geometry; whole-frame coarse coverage is always reported separately. Source-group metadata is incomplete on the historical JPEG spatial probe. No family confidence interval is assigned there.

The 500px historical cost prior is a median per head from 56 completed compression observations. Adding these estimates is a dispatch heuristic. Sizes and model residency differ across studies. The direct benchmark uses a serial process and one model pool per policy; construction is charged on first use. Cold means cold model state, with uncontrolled OS file caching and already initialized Python dependencies. Single-threaded dispatch avoids concurrent GPU inference. GPU times synchronize CUDA. The predict interval includes each adapter’s preprocessing, forward and output postprocessing; internal components are not individually instrumented. Decode and route/fusion overhead are separate. Peak allocation and reservation are process CUDA counters, and host RSS is sampled at route completion. The 12 executions describe one source family. A P95 of two warm measurements does not characterize a service tail.

All positive and negative denominators include abstentions. FNR counts issued negatives among positives; recall shortfall also includes positive abstentions. Balanced accuracy averages correctly decided class fractions across the complete sample. Selective risk divides errors by issued decisions. AUROC uses only rows with a numerical score and records its denominator; adaptive routes can mix different development score scales. Counts of newly incorrect decisions compare matched images and include changes from abstention or a previously correct decision. Family bootstrap differences use 5,000 paired resamples of 17 families. The Pareto calculation maximizes recall and coverage and minimizes false-positive rate, risk and detector count. It describes this sample. Individual spatial floors and ceilings should be read alongside cohort means.

## Literature

- Sequential evaluation can reserve expensive stages for cases retained by earlier classifiers. Here specialist outputs have different semantics and costs, and evidence can remain inconclusive. [Viola and Jones, Rapid Object Detection Using a Boosted Cascade of Simple Features](https://doi.org/10.1109/CVPR.2001.990517)
- Intermediate prediction supports early exit. Our initial detector is an independently loaded model, so reuse and loading differ from an internal exit. [Teerapittayanon et al., BranchyNet](https://arxiv.org/abs/1709.01686)
- Budgeted model selection formalizes prediction cost and accuracy trade-offs. Our deterministic budget uses historical forward measurements and is evaluated against matched sequential execution. [Bolukbasi et al., Adaptive Neural Networks for Efficient Inference](https://proceedings.mlr.press/v70/bolukbasi17a.html)
- Selective classification evaluates the error among accepted cases together with coverage. Applying a reject option after a previously fitted detector does not confer selective-risk guarantees. [Geifman and El-Yaniv, SelectiveNet](https://proceedings.mlr.press/v97/geifman19a.html)
- TruFor combines RGB and a noise-sensitive fingerprint and provides complementary image and map outputs. Our cascade compares separately released detectors and distinguishes their native score semantics. [Guillaro et al., TruFor](https://grip-unina.github.io/TruFor/)

## Reproduction

Run from the repository root in the existing Python environment. Verify the delivered archive first. The genuine benchmark requires the audited local checkpoints, development source images and an idle compatible CUDA device. Repeating it produces new physical timings. Preserve the delivered version when creating another run.

    python -m scripts.phase5b5_verify
    python -m research.phase5b6.verify
    python -m research.phase5b6.study
    python -m research.phase5b6.spatial
    python -m research.phase5b6.intake
    python -m research.phase5b6.genuine
    python -m research.phase5b6.evaluate
    python -m research.phase5b6.verify --seal
    python -m pytest -q
    python -m streamlit run research/phase5b6/viewer.py
    npm --prefix frontend run build
    npm --prefix frontend run typecheck
    python -m pip check
    git diff --check
The production worker comparison is reproduced with python -m research.phase5b6.workers. It reads 68 exact matching historical assessments and preserves their separate origin, integrity, facial, spatial and provenance findings.
