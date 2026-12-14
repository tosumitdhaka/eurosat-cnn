<div align="center">

# eurosat-cnn

**End-to-end Sentinel-2 land-use classification: PyTorch CNNs, 13-band ablations, Grad-CAM, and ONNX FastAPI.**

[![Python 3.12+](https://img.shields.io/badge/Python-3.12+-2563EB?style=flat&logo=python&logoColor=white)](Dockerfile)
[![PyTorch 2.11](https://img.shields.io/badge/PyTorch-2.11-EE4C2C?style=flat&logo=pytorch&logoColor=white)](#reproducing-training)
[![ONNX Runtime CPU](https://img.shields.io/badge/ONNX_Runtime-CPU-16A34A?style=flat&logo=onnx&logoColor=white)](#quick-start-cpu-inference-api)
[![FastAPI + Docker](https://img.shields.io/badge/FastAPI-Docker-0EA5E9?style=flat&logo=fastapi&logoColor=white)](#quick-start-cpu-inference-api)<br/>
[![EuroSAT 27k](https://img.shields.io/badge/Dataset-EuroSAT_27k-E8792A?style=flat)](#rgb-benchmark-results)
[![Sentinel-2 RGB + 13-Band](https://img.shields.io/badge/Sentinel--2-RGB_%2B_13--Band-6366F1?style=flat)](#13-band-multispectral--ndvi-ablation)
[![GitHub Stars](https://img.shields.io/github/stars/tosumitdhaka/eurosat-cnn?style=flat&logo=github&color=F59E0B)](https://github.com/tosumitdhaka/eurosat-cnn/stargazers)

**98.94%** RGB accuracy (4,007/4,050) · **99.26%** 13-band mean · **11.3 ms** CPU ONNX · **42.65 MB** bundled model

[Pipeline](#pipeline--architecture) · [RGB Results](#rgb-benchmark-results) · [13-Band Study](#13-band-multispectral--ndvi-ablation) · [Visuals](#error-analysis--visual-diagnostics) · [Quick Start](#quick-start-cpu-inference-api) · [Reproduce](#reproducing-training)

<sub>Part of the <a href="https://www.trishul-dev.com">Trishul Ecosystem</a></sub>

</div>

`eurosat-cnn` is a disciplined, reproducible satellite land-use classification project built on the 27,000-image [EuroSAT](https://github.com/phelber/EuroSAT) Sentinel-2 benchmark (10 classes, 64×64 tiles). It compares a custom CNN trained from scratch against frozen and fine-tuned ResNet-18 models, applies validation-only error analysis to cut `AnnualCrop ↔ PermanentCrop` confusions, evaluates 13-band multispectral + NDVI GeoTIFF inputs, exports a parity-checked ONNX model (`models/eurosat_resnet18.onnx`), and serves CPU predictions through a containerized FastAPI service.

> [!NOTE]
> **Need custom computer vision, geospatial ML pipelines, or production ONNX/FastAPI deployment?** Fixed-scope engineering sprints and 48-hour fixes: [trishul-dev.com/hire](https://www.trishul-dev.com/hire)

---

## Pipeline & Architecture

```mermaid
flowchart LR
  A["EuroSAT Sentinel-2<br/>(27,000 tiles · 10 classes)"] --> B["Stratified 70/15/15 Split<br/>(18,900 / 4,050 / 4,050)"]
  B --> C["PyTorch Training<br/>(Baseline CNN · ResNet-18 · 13-Band)"]
  C --> D["Validation Error Analysis<br/>(224 px + 2x Crop-Pair Weight)"]
  D --> E["Single-Shot Test Ledger<br/>(reports/metrics/test_ledger.json)"]
  D --> F["ONNX Export & Parity Check<br/>(42.65 MB · max diff 7e-7)"]
  F --> G["FastAPI + Docker Service<br/>(CPU ONNX · 11.3 ms median)"]
```

- **Strict validation hygiene**: Every hyperparameter, best checkpoint, and error-analysis fix is selected strictly on the 4,050-image validation split. `src/evaluate.py` enforces single-shot test scoring via [`reports/metrics/test_ledger.json`](reports/metrics/test_ledger.json) and refuses duplicate evaluations under the same run name.
- **Full artifact trail**: Executed walkthrough notebook ([`notebooks/eurosat_cnn.ipynb`](notebooks/eurosat_cnn.ipynb)), saved JSON metrics ([`reports/metrics/`](reports/metrics/)), training logs ([`logs/`](logs/)), diagnostic figures ([`reports/figures/`](reports/figures/)), and engineering rationale ([`docs/INTERVIEW_NOTES.md`](docs/INTERVIEW_NOTES.md)).

---

## RGB Benchmark Results

Stratified image-level split (seed `42`, custom split in [`src/data.py`](src/data.py) — not a geographic holdout): **18,900 train / 4,050 validation / 4,050 test**. Trained once per configuration with `bfloat16` autocast on an NVIDIA RTX 5070 Laptop GPU (8 GB), Intel Core Ultra 9 275HX, 31.4 GB RAM, PyTorch `2.11.0+cu128`.

| Model | Trainable Params | Input | Val Acc | Test Acc | Test Macro-F1 | Crop-Pair Errors | Train Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Baseline CNN (from scratch)](reports/metrics/baseline_test.json) | 1,175,786 | 64 px | 98.20% | 98.17% (3,976/4,050) | 0.9814 | 16 | 89.3 s |
| [ResNet-18 (frozen backbone)](reports/metrics/frozen_test.json) | 5,130 | 128 px | 92.00% | 92.86% (3,761/4,050) | 0.9255 | 26 | 52.5 s |
| [ResNet-18 (fine-tuned)](reports/metrics/finetune_test.json) | 11,181,642 | 128 px | 98.62% | 98.77% (4,000/4,050) | 0.9873 | 16 | 92.5 s |
| [ResNet-18 (`fix_size224_pairw2`, deployed)](reports/metrics/fix_size224_pairw2_test.json) | 11,181,642 | 224 px | **98.84%** | **98.94%** (4,007/4,050) | **0.9891** | **11** | 217.9 s |

### Per-Class Test Performance (Deployed RGB Model — `fix_size224_pairw2`)

Exact per-class scores from [`reports/metrics/fix_size224_pairw2_test.json`](reports/metrics/fix_size224_pairw2_test.json) on the 4,050-tile held-out test set:

| Land-Use Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| `SeaLake` | **1.0000** | 0.9978 | **0.9989** | 450 |
| `Forest` | 0.9978 | 0.9956 | 0.9967 | 450 |
| `Residential` | 0.9890 | **1.0000** | 0.9945 | 450 |
| `Highway` | 0.9920 | 0.9920 | 0.9920 | 375 |
| `River` | 0.9973 | 0.9867 | 0.9920 | 375 |
| `Industrial` | **1.0000** | 0.9840 | 0.9919 | 375 |
| `HerbaceousVegetation` | 0.9824 | 0.9911 | 0.9867 | 450 |
| `Pasture` | 0.9833 | 0.9833 | 0.9833 | 300 |
| `PermanentCrop` | 0.9761 | 0.9813 | 0.9787 | 375 |
| `AnnualCrop` | 0.9756 | 0.9778 | 0.9767 | 450 |
| **Macro Average** | **0.9894** | **0.9890** | **0.9891** | **4,050** |

> **Scope note**: Single-seed image split without geographic holdout; the +0.17 pp (+7 tiles) gain over 128 px fine-tuning trades 2.36× training time for fewer crop-pair errors (**16 → 11** on test; **15 → 9** on validation).

---

## 13-Band Multispectral & NDVI Ablation

Separate experiment using 13-band Sentinel-2 GeoTIFFs ([`src/bands.py`](src/bands.py), [`src/train_bands.py`](src/train_bands.py)) on the same stratified split, fine-tuning ResNet-18 for 15 epochs at 128 px across **2 seeds (`42`, `43`)**. `NDVI = (B08 − B04) / (B08 + B04 + ε)`. Because GeoTIFF radiometry differs from RGB JPEGs, compare against the **`RGB from tif` control** rather than the JPEG table above.

| Input Channels | Val Acc (2-Seed Mean) | Test Acc (s42 / s43 → Mean) | Test Macro-F1 (Mean) | Annual↔Permanent Errors | Mean Train Time |
|---|---:|---:|---:|---:|---:|
| RGB from tif (control) | 98.84% | 98.79% / 99.04% (**98.91%**) | 0.9887 | 11 / 10 | 82.5 s |
| RGB + NDVI (4 ch) | 98.96% | 98.96% / 99.23% (**99.10%**) | 0.9906 | 9 / 8 | 86.6 s |
| **All 13 bands** | **99.02%** | 99.26% / 99.26% (**99.26%**) | **0.9923** | **4 / 4** | 97.1 s |
| 13 bands + NDVI (14 ch) | 98.96% | 99.19% / 99.23% (**99.21%**) | 0.9918 | 6 / 8 | 99.4 s |

- **Key finding**: All 13 spectral bands improve mean test accuracy by **+0.35 pp** over the GeoTIFF RGB control and cut `AnnualCrop ↔ PermanentCrop` errors by **>60%** (`11 / 10` → `4 / 4`) across both seeds. Appending explicit NDVI on top of all 13 bands adds no gain because the network already receives `B04` and `B08`. The deployed FastAPI service serves the RGB ONNX model (`fix_size224_pairw2`).

---

## Error Analysis & Visual Diagnostics

On validation, the fine-tuned 128 px ResNet-18 most frequently confused **`AnnualCrop` ↔ `PermanentCrop`** (15 errors). Comparing targeted fixes on validation only — 2× loss weight on the pair (11 errors), upscaling to 224 px (12 errors), and combining both (**9 errors**) — selected `fix_size224_pairw2` before single-shot test evaluation (**16 → 11** test crop-pair errors).

![Model comparison across baseline CNN, frozen ResNet-18, fine-tuned ResNet-18, and final RGB model](reports/figures/model_comparison.png)

### Confusion Matrices (Before vs After Fix)

| Before (`finetune`, 128 px) | After (`fix_size224_pairw2`, 224 px + 2× crop weight) |
|---|---|
| ![Confusion matrix before fix](reports/figures/confusion_matrix_before.png) | ![Confusion matrix after fix](reports/figures/confusion_matrix_after.png) |

### Grad-CAM Spatial Attention & Training Curves

| Grad-CAM Class Activation Maps | Training & Validation Curves |
|---|---|
| ![Grad-CAM visualizations](reports/figures/gradcam.png) | ![Training curves](reports/figures/training_curves.png) |

---

## Quick Start: CPU Inference API

The [FastAPI service](app/main.py) runs the bundled 42.65 MB ONNX model ([`models/eurosat_resnet18.onnx`](models/eurosat_resnet18.onnx), [`models/meta.json`](models/meta.json)) on CPU — **no GPU or dataset download required**.

### Run with Docker

```bash
docker build -t eurosat-api .
docker run --rm -d --name eurosat-demo -p 127.0.0.1:8000:8000 eurosat-api
```

Check health and send an RGB satellite tile (or open interactive Swagger docs at `http://127.0.0.1:8000/docs`):

```bash
curl http://127.0.0.1:8000/health
curl -F "file=@tile.jpg" http://127.0.0.1:8000/predict
```

Example response returns `prediction`, `confidence`, and top-3 ranked probabilities in `top`. Stop the container with `docker stop eurosat-demo`.

### Run Locally & Verify Tests

```bash
pip install -r requirements.txt pytest httpx
pytest -q tests/test_api.py
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### ONNX CPU Inference Benchmark (`models/eurosat_resnet18.onnx`)

| Metric | Value | Notes |
| --- | ---: | --- |
| **Exported model size** | **42.65 MB** | `fix_size224_pairw2`, FP32 ONNX (1×3×224×224) |
| **PyTorch vs ONNX parity** | **~7 × 10⁻⁷** | Max absolute logit difference on export check |
| **CPU latency (Xeon 6985P-C, 2 vCPUs)** | **11.33 ms** median · 11.70 ms p95 | `CPUExecutionProvider`, batch 1 (excludes HTTP) |
| **CPU latency (Core Ultra 9 275HX)** | **~9 ms** | Export-time reference measurement (excludes HTTP) |

<sub>Xeon 6985P-C latency is measured over 100 runs with <code>CPUExecutionProvider</code> (batch 1).</sub>

---

## Reproducing Training

For a zero-GPU walkthrough, inspect [`notebooks/eurosat_cnn.ipynb`](notebooks/eurosat_cnn.ipynb), [`reports/metrics/`](reports/metrics/), [`logs/`](logs/), and [`docs/INTERVIEW_NOTES.md`](docs/INTERVIEW_NOTES.md).

### 1. Environment Setup (CUDA + `bfloat16`)

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-dev.txt
```

Download EuroSAT RGB tiles from the [EuroSAT repository](https://github.com/phelber/EuroSAT) into `data/EuroSAT/<Class>/*.jpg` and generate the stratified split:

```bash
python -m src.data
```

### 2. Train & Evaluate Fresh Runs

Because [`reports/metrics/test_ledger.json`](reports/metrics/test_ledger.json) locks the published run names against re-scoring, pass fresh `--name` identifiers when reproducing locally:

```bash
python -m src.train --stage baseline --name local_baseline
python -m src.train --stage frozen --name local_frozen
python -m src.train --stage finetune --name local_finetune
python -m src.train --stage finetune --name local_final --size 224 --pair AnnualCrop PermanentCrop --pair-weight 2.0
python -m src.evaluate local_baseline local_frozen local_finetune local_final
```

To regenerate figures (`python -m src.figures`) or re-export ONNX (`python -m src.export`) from your fresh runs, update the run-name constants in your working copy.

### 3. Optional: 13-Band GeoTIFF Experiment

Install `tifffile` (`python -m pip install tifffile`), point `ZIP` in [`src/bands.py`](src/bands.py) to your local EuroSAT 13-band archive (`EuroSATallBands/<Class>/*.tif`), and use fresh run prefixes in [`src/train_bands.py`](src/train_bands.py) and [`src/evaluate_bands.py`](src/evaluate_bands.py) so the published ledger remains intact.

---

## Commercial Support & Consulting

- **Geospatial & Computer Vision Pipelines**: satellite/aerial imagery classification, multispectral band engineering, error analysis, and Grad-CAM explainability
- **Model Optimization & Serving**: PyTorch-to-ONNX parity export, CPU/GPU latency profiling, and production FastAPI + Docker inference services
- **Reproducible ML Engineering**: leak-free evaluation ledgers, experiment tracking, and CI-verified model delivery

Book a fixed-scope sprint or 48-hour fix at [trishul-dev.com/hire](https://www.trishul-dev.com/hire), or reach out directly at [sumit.dhaka@trishul-dev.com](mailto:sumit.dhaka@trishul-dev.com).

---

<div align="center">
<sub>Built by <a href="https://www.trishul-dev.com">Sumit Dhaka</a> · Part of the <a href="https://www.trishul-dev.com">Trishul Ecosystem</a></sub>
</div>
