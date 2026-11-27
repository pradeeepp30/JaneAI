<img src="assets/icon.svg" width="64" height="64" alt="">

# Ensemble ViT Deepfake Detector with Explainable AI

A locally runnable web application and training pipeline for detecting deepfakes in face images and short videos using an ensemble of Vision Transformer (ViT, Swin, DeiT) models with Explainable AI overlays (**Grad-CAM**, **Attention Rollout**, and **SHAP**).

---

## Features

- **Zero-training out-of-the-box inference**: Loads pretrained Hugging Face ViT deepfake detectors (`prithivMLmods/Deep-Fake-Detector-v2-Model` and `ashish-001/deepfake-detection-using-ViT`) with lazy loading, device auto-detection (`cuda` / `mps` / `cpu`), and batched `predict_proba`.
- **Dynamic label mapping**: Never hardcodes class meanings. Reads each model's `config.id2label` and resolves it against `config/models.yaml` (`fake_labels` / `real_labels`). Includes a **Label Calibration Check** panel in the UI.
- **Auto-upgrading local checkpoints**: Fine-tuned checkpoints saved to `checkpoints/vit`, `checkpoints/swin`, and `checkpoints/deit` are automatically detected and enabled on startup.
- **Ensemble fusion**: Supports **Weighted Vote**, **Soft Vote**, and **Stacking** (`checkpoints/meta.pkl`, hidden in UI unless present), plus model disagreement (`std`).
- **Face & video preprocessing**: MTCNN multi-face detection with margin padding (plus a fallback toggle when no face is found) and uniform video frame sampling with per-frame timeline charts and `mean` / `top-k mean` aggregation.
- **Explainable AI**: Architecture-aware Grad-CAM (ViT, DeiT including distilled CLS+dist tokens, Swin, SigLIP), Attention Rollout (ViT/DeiT), and on-demand SHAP partition explanations.
- **Privacy-first**: All media is processed locally in memory or short-lived temporary files that are deleted immediately. Reports can be exported as JSON/CSV in memory.

---

## Project Structure

```text
.
├── app.py                      # Streamlit web UI entry point
├── config/models.yaml          # Model registry, label maps, fusion weights, thresholds
├── .streamlit/config.toml      # Streamlit theme and upload configuration
├── src/
│   ├── models/                 # registry.py, wrapper.py, fusion.py
│   ├── data/                   # faces.py (MTCNN), video.py (frame sampling)
│   ├── xai/                    # gradcam.py, rollout.py, shap_explainer.py
│   ├── ui/                     # components.py, styles.py, charts.py
│   └── utils/                  # labels.py, device.py, report.py
├── scripts/
│   ├── extract_faces.py        # Video-level split face crop extractor
│   ├── train.py                # Fine-tune ViT / Swin / DeiT with HF Trainer
│   ├── fit_stacking.py         # Fit LogisticRegression meta-classifier -> meta.pkl
│   └── evaluate.py             # Evaluate models + ensemble -> results/ CSV & PNGs
├── tests/                      # pytest unit and smoke tests
├── checkpoints/                # Fine-tuned checkpoints & meta.pkl (gitignored)
├── results/                    # Evaluation metrics & plots (gitignored)
└── data/                       # Extracted datasets (gitignored)
```

---

## Setup & Installation

Python **3.10–3.12** is supported (tested in a fresh `.venv` on Python 3.12.1).

```bash
# 1. Create and activate a fresh virtual environment
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate

# 2. Install pinned, mutually compatible dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

> **Optional NVIDIA GPU acceleration (CUDA 12.1):**
> If you have an NVIDIA GPU and want CUDA-enabled PyTorch wheels instead of default CPU PyTorch:
> ```bash
> pip install torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cu121
> ```

---

## Run the Web App

```bash
streamlit run app.py
```

On first run, the default Hugging Face models will download to your local Hugging Face cache (`~/.cache/huggingface`). No API keys or secrets are required.

---

## Configuring Models (`config/models.yaml`)

Each entry under `models:` specifies:

- `name`: Display name in the UI and reports.
- `source`: Hugging Face repo ID or local checkpoint directory (e.g., `checkpoints/vit`).
- `architecture`: `vit`, `swin`, `deit`, or `siglip` (used by Grad-CAM / Rollout target-layer selection).
- `enabled`: Default toggle state (`auto_enable_if_exists: true` automatically activates local checkpoints when `config.json` and model weights exist).
- `weight`: Weight used in `weighted_vote` fusion.
- `fake_labels` / `real_labels`: Case-insensitive label names matched against each model's `config.id2label`.

Use the **Models & Calibration** tab in the UI to upload one known-real and one known-fake image and verify every model's label mapping before reporting results.

---

## Training & Evaluation Pipeline

### 1. Extract Faces (Split by Video)

Place raw videos in `data/raw/real/` and `data/raw/fake/`, then extract MTCNN crops so frames from the same video never cross train/val/test splits:

```bash
python scripts/extract_faces.py --input-dir data/raw --output-dir data/processed --frames-per-video 12
```

### 2. Fine-Tune ViT, Swin, and DeiT

Fine-tunes `google/vit-base-patch16-224-in21k`, `microsoft/swin-tiny-patch4-window7-224`, and `facebook/deit-base-distilled-patch16-224` with horizontal flip, random JPEG compression, Gaussian blur, color jitter, FP16 on CUDA, early stopping on validation ROC-AUC, TensorBoard logs, and label map `{0: "real", 1: "fake"}`:

```bash
python scripts/train.py --arch all --data-dir data/processed --output-dir checkpoints --epochs 5 --batch-size 16
```

View TensorBoard logs:
```bash
tensorboard --logdir checkpoints/vit/logs
```

Once saved under `checkpoints/vit`, `checkpoints/swin`, and `checkpoints/deit`, relaunching `streamlit run app.py` automatically detects and enables all three models in the ensemble.

### 3. Fit Stacking Meta-Classifier (Optional)

```bash
python scripts/fit_stacking.py --val-dir data/processed/val --output checkpoints/meta.pkl
```

When `checkpoints/meta.pkl` exists, **Stacking (meta.pkl)** automatically appears in the sidebar's Fusion method selector.

### 4. Evaluate (In-Domain & Cross-Dataset)

```bash
# In-domain test set
python scripts/evaluate.py --test-dir data/processed/test --dataset-name in_domain

# Cross-dataset benchmark (e.g., trained on FF++, tested on Celeb-DF)
python scripts/evaluate.py --test-dir data/celebdf/test --dataset-name celeb_df --cross-dataset
```

Outputs saved to `results/`:
- `metrics_<dataset>.csv` (accuracy, precision, recall, F1, ROC-AUC per model and ensemble)
- `roc_<dataset>.png`
- `confusion_matrix_<dataset>.png`

### Running Training on Free Colab / Kaggle T4

1. Upload your `data/processed/` face crops (or raw videos) to Google Drive or Kaggle Datasets.
2. In a T4 GPU notebook cell:
   ```bash
   !git clone <your-repo-url> dfd && cd dfd
   !pip install -r requirements.txt
   !python scripts/train.py --arch all --data-dir /content/data/processed --output-dir checkpoints --epochs 5 --batch-size 16
   !python scripts/fit_stacking.py --val-dir /content/data/processed/val --output checkpoints/meta.pkl
   !python scripts/evaluate.py --test-dir /content/data/processed/test --dataset-name val_test
   ```
3. Download `checkpoints/` and `results/` back to your local project root.

---

## Running Tests

```bash
pytest -v
```

---

## Limitations & Ethics

- **Generalisation**: Pretrained checkpoints may not generalise well beyond the datasets and manipulation methods they were trained on.
- **No temporal modeling**: Videos are analysed frame-by-frame; temporal inconsistencies, lip-sync, and audio tracks are not modelled.
- **Probabilistic output, not proof**: A high `P(Fake)` score or an explanation heatmap shows model focus and statistical likelihood, **not** forensic proof of manipulation.
- **High-stakes use**: Do not rely on this tool alone for legal, journalistic, or high-stakes verification decisions.
