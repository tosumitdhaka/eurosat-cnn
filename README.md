<div align="center">

# EuroSAT land-use classification

**Compare a small CNN with a fine-tuned ResNet-18 on Sentinel-2 imagery.**

[![EuroSAT RGB](https://img.shields.io/badge/EuroSAT-RGB-E8792A?style=flat)](#rgb-results)
[![PyTorch](https://img.shields.io/badge/training-PyTorch-2563EB?style=flat)](#retrain-on-cuda)
[![ONNX](https://img.shields.io/badge/inference-ONNX-16A34A?style=flat)](#try-the-rgb-model-locally)

[![GitHub Stars](https://img.shields.io/github/stars/tosumitdhaka/eurosat-cnn?style=flat&logo=github&color=F59E0B)](https://github.com/tosumitdhaka/eurosat-cnn/stargazers)

**[4,007/4,050 correct](reports/metrics/test_ledger.json)** · **98.94% RGB accuracy** · single-seed image split

[Notebook](notebooks/eurosat_cnn.ipynb) · [Results](#rgb-results) · [Try the API](#try-the-rgb-model-locally) · [Retrain](#retrain-on-cuda)

</div>

How much does fine-tuning buy you over a small CNN? On 4,050 held-out [EuroSAT](https://github.com/phelber/EuroSAT) tiles, a CNN trained from scratch reached **98.17% accuracy**. A fine-tuned ResNet-18 reached **98.77%**. Looking at which crops it confused led to seven more correct predictions, bringing the final RGB model to **98.94%**.

![Test accuracy and macro-F1 for the baseline CNN, frozen ResNet-18, fine-tuned ResNet-18 and final RGB model](reports/figures/model_comparison.png)

## Try the RGB model locally

The [FastAPI service](app/main.py) runs the bundled [ONNX model](models/eurosat_resnet18.onnx) on CPU. You need Docker and a checkout of this repository, but no GPU or training dataset. Run these commands from the repository root:

```sh
docker build -t eurosat-api .
docker run --rm -d --name eurosat-demo -p 127.0.0.1:8000:8000 eurosat-api
```

Once the service starts, check its status. Expect `"status":"ok"` and the ten class names.

```sh
curl http://127.0.0.1:8000/health
```

Replace `tile.jpg` with the path to an RGB satellite tile, or try the [interactive API](http://127.0.0.1:8000/docs).

```sh
curl -F "file=@tile.jpg" http://127.0.0.1:8000/predict
```

The response contains `prediction`, `confidence` and the three highest-scoring classes in `top`. Stop the disposable container with `docker stop eurosat-demo`.

The [model metadata](models/meta.json) identifies the exported run as `fix_size224_pairw2`. The API uses RGB images, not 13-band GeoTIFFs. The original export check reported a maximum absolute PyTorch vs ONNX logit difference of about 7 × 10⁻⁷. The reported CPU inference time of roughly 9 ms per image excludes HTTP overhead.

## RGB results

The dataset contains 27,000 Sentinel-2 tiles, each 64 × 64 pixels, across ten land-use classes. The [split script](src/data.py) stratifies images by class with seed 42: **18,900 train / 4,050 validation / 4,050 test**. This is a custom image-level split, not the dataset's supplied CSV split or a geographic holdout. The results do not establish performance in unseen regions.

| Model | Trainable parameters | Input size | Test accuracy | Test macro-F1 | Training time |
|---|---:|---:|---:|---:|---:|
| [CNN from scratch](reports/metrics/baseline_test.json) | 1.18 M | 64 px | 98.17% | 0.9814 | 89 s |
| [ResNet-18, frozen backbone](reports/metrics/frozen_test.json) | 5,130 | 128 px | 92.86% | 0.9255 | 52 s |
| [ResNet-18, fine-tuned](reports/metrics/finetune_test.json) | 11.2 M | 128 px | 98.77% | 0.9873 | 93 s |
| [ResNet-18, fine-tuned with crop weighting](reports/metrics/fix_size224_pairw2_test.json) | 11.2 M | 224 px | **98.94%** | **0.9891** | 218 s |

Each RGB model was trained once with seed 42. Best epochs and candidate fixes were selected on validation data. The [evaluation script](src/evaluate.py) records one test score per run name. Training times are from an RTX 5070 Laptop GPU (8 GB), Core Ultra 9 275HX, 31.4 GB RAM, Windows 11, PyTorch 2.11.0+cu128 and bfloat16 autocast.

### Why weight two crop classes?

The fine-tuned model mistook **AnnualCrop** for **PermanentCrop**, or vice versa, 15 times on validation. Doubling the loss weight for both classes reduced that count to 11. Increasing the input to 224 px alone reduced it to 12. Combining the changes gave the fewest validation errors on this pair: **9**.

On test, crop-pair errors fell from **16 to 11**. Overall, the model classified **4,007 instead of 4,000** tiles correctly. Training took 218 seconds instead of 93. That small gain comes from a single seed, without confidence intervals.

[Before](reports/figures/confusion_matrix_before.png) · [After](reports/figures/confusion_matrix_after.png) · [Grad-CAM examples](reports/figures/gradcam.png) · [Training curves](reports/figures/training_curves.png)

## Do extra spectral bands help?

This separate experiment uses 13-band Sentinel-2 GeoTIFFs and the same image split. Each ResNet-18 variant ran for 15 epochs at 128 px with seeds 42 and 43. **Compare against RGB extracted from the same GeoTIFFs**, not the JPEG results above: the radiometry differs. The [training script](src/train_bands.py) computes NDVI from near-infrared and red reflectance, (B08 − B04) / (B08 + B04), with an epsilon in the denominator.

| Input channels | Val acc (mean of 2 seeds) | Test acc (s42 / s43, mean) | Test macro-F1 (mean) | Annual↔Permanent test errors | Train time |
|---|---|---|---|---|---|
| RGB from tif (control) | 0.9884 | 0.9879 / 0.9904 (0.9891) | 0.9887 | 11 / 10 | ~83 s |
| RGB + NDVI | 0.9896 | 0.9896 / 0.9923 (0.9910) | 0.9906 | 9 / 8 | ~87 s |
| All 13 bands | **0.9902** | 0.9926 / 0.9926 (**0.9926**) | 0.9923 | **4 / 4** | ~97 s |
| 13 bands + NDVI | 0.9896 | 0.9919 / 0.9923 (0.9921) | 0.9918 | 6 / 8 | ~99 s |

Means are calculated from the unrounded [run metrics](reports/metrics/). All 13 bands improved mean test accuracy by about 0.35 percentage points over the GeoTIFF RGB control and cut crop-pair errors by more than half in both runs. NDVI alone added about 0.19 points, comparable to seed-to-seed variation. Adding NDVI to all 13 bands did not improve the mean. These comparisons cover only two seeds.

## Retrain on CUDA

For a no-training walkthrough, start with the [executed notebook](notebooks/eurosat_cnn.ipynb), [saved metrics](reports/metrics/), [logs](logs/) and [experiment notes](docs/INTERVIEW_NOTES.md). The images, split CSV, NumPy input caches, PyTorch checkpoints and MLflow runs in `mlruns/` are generated or supplied locally.

### 1. Set up an isolated checkout

Use a fresh working copy for experiments. Training and evaluation write into the checkout. The scripts require CUDA with bfloat16 support; the commands below use the original CUDA 12.8 wheel index. Create a virtual environment with `python -m venv .venv`, then activate it with `source .venv/bin/activate` on Linux or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell.

```sh
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-dev.txt
```

Download the RGB images from the [EuroSAT authors](https://github.com/phelber/EuroSAT). Arrange them as `data/EuroSAT/<Class>/*.jpg`. Run `python -m src.data` and check the counts above before training. Keep the input files and their ordering unchanged once the cache has been built.

### 2. Train and evaluate fresh runs

The [committed test ledger](reports/metrics/test_ledger.json) already contains the published run names. Reusing those names makes the evaluator refuse to score them again. The commands below use fresh names so that training does not overwrite the published reports. Run the evaluation only once, after fixing the model choices; it appends the new scores to your local ledger.

```sh
python -m src.train --stage baseline --name local_baseline
python -m src.train --stage frozen --name local_frozen
python -m src.train --stage finetune --name local_finetune
python -m src.train --stage finetune --name local_final --size 224 --pair AnnualCrop PermanentCrop --pair-weight 2.0
python -m src.evaluate local_baseline local_frozen local_finetune local_final
```

Inspect `reports/metrics/local_*_test.json` and compare with the published figures. GPU results may vary. The [figure generator](src/figures.py) and [ONNX exporter](src/export.py) use the original model names. Before running `python -m src.figures` or `python -m src.export`, adapt the name references in your isolated copy to the new runs. These commands replace local figures and model files. Run `python -m pytest -q tests` to check the API with the current ONNX model.

### 3. Optional: reproduce the GeoTIFF experiment

The [band loader](src/bands.py) currently expects a machine-specific ZIP path and imports `tifffile`, which is not listed in the [development requirements](requirements-dev.txt). Install it separately with `python -m pip install tifffile`. In your local copy, set `ZIP` in `src/bands.py` to the EuroSAT archive containing `EuroSATallBands/<Class>/*.tif`. The loader uses the RGB split CSV to align the tiles.

For each of `rgb_tif`, `rgb_ndvi`, `all13` and `all13_ndvi`, the original runs used seeds 42 and 43. The band scripts generate names from the variant and seed. For an independent reproduction, give those names a fresh prefix in your isolated copy of [the trainer](src/train_bands.py) and pass the resulting names to [the evaluator](src/evaluate_bands.py). Keep the published ledger intact.
