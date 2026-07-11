# HybridSeedNet

Attention-based, lightweight CNN for seed type and quality classification, with
Grad-CAM explainability.

**Architecture:** MobileNetV2 backbone → CBAM attention (channel + spatial) →
Mish-activated classifier head → Grad-CAM for visual explanations.

This is a from-scratch repackaging of a research notebook into a proper,
GPU-ready, config-driven Python project. No more re-running cells in Colab —
everything runs from the CLI, is checkpointed, and is reproducible from a
single YAML config.

---

## Project structure

```
hybridseednet/
├── configs/
│   └── default.yaml           # all hyperparameters & paths live here
├── src/hybridseednet/
│   ├── data/
│   │   ├── preprocess.py      # HEIC/DNG/etc -> JPG, 80/10/10 stratified split
│   │   └── datasets.py        # ImageFolder loading, augmentations, class weights
│   ├── models/
│   │   ├── layers.py          # Mish activation, CBAM (channel + spatial attention)
│   │   ├── hybrid_seed_net.py # full HybridSeedNet model
│   │   ├── baselines.py       # MobileNetV2/V3, ResNet50, ResNeXt50, EfficientNet-B0
│   │   └── ablation_model.py  # toggle CBAM/Mish independently
│   ├── training/
│   │   ├── engine.py          # train_one_epoch / evaluate / get_predictions
│   │   ├── train.py           # main training loop (freeze -> fine-tune, early stopping)
│   │   ├── evaluate.py        # test-set metrics + confusion matrix
│   │   ├── baselines.py       # train & compare baseline architectures
│   │   ├── ablation.py        # CBAM/Mish ablation study
│   │   └── plots.py           # training curves, confusion matrix, comparison charts
│   ├── inference/
│   │   ├── predict.py         # single-image prediction
│   │   ├── gradcam.py         # Grad-CAM implementation
│   │   └── gradcam_cli.py     # Grad-CAM CLI (per-class or single image)
│   └── utils/
│       ├── config.py          # YAML config loader + CLI dotted-key overrides
│       ├── seed.py             # reproducibility + device selection
│       └── logging_setup.py    # console + file logging
├── requirements.txt
├── pyproject.toml
└── README.md
```

---

## Setup

Requires Python ≥3.9 and (strongly recommended) a CUDA-capable GPU.

```bash
git clone <your-repo-url> hybridseednet
cd hybridseednet

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -e .
```

This installs the package in editable mode and registers the CLI commands
(`hsn-preprocess`, `hsn-train`, `hsn-evaluate`, `hsn-baselines`, `hsn-ablation`,
`hsn-predict`, `hsn-gradcam`). If you'd rather not install the package, `pip
install -r requirements.txt` and run scripts as `python -m
hybridseednet.training.train ...` instead.

**GPU note:** install the CUDA build of PyTorch that matches your driver
*before* running `pip install -e .`, e.g.:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```
Otherwise pip will pull the CPU-only wheel.

---

## 1. Prepare your data

Expected raw layout:
```
dataset/
├── dataset.csv          # columns: relative_path, license_type, crop_type, quality
└── <images...>          # jpg, jpeg, png, bmp, tiff, heic, dng
```

Each row's class label is built as `{license_type}_{crop_type}_{quality}`
(e.g. `License_Kumra_Good`).

Run preprocessing — this converts every image to JPG (handling HEIC via
`pillow-heif` and raw DNG via `rawpy`), and writes an 80/10/10 stratified
split to `dataset_processed/{train,val,test}/<class_name>/`:

```bash
hsn-preprocess --config configs/default.yaml
```

Adjust paths without editing the YAML by using `--set`:
```bash
hsn-preprocess --config configs/default.yaml \
    --set data.raw_csv=/path/to/dataset.csv \
    --set data.raw_dir=/path/to/dataset
```

At the end it prints the detected class names — sanity-check them against
`configs/default.yaml`'s `data.class_names` (this field is informational;
training always reads the actual classes from the processed folder).

---

## 2. Train

```bash
hsn-train --config configs/default.yaml
```

What happens:
- Backbone is loaded pretrained on ImageNet, with the first `model.freeze_layers`
  feature blocks frozen.
- Trains with class-weighted `CrossEntropyLoss`, AdamW, gradient clipping, and
  a `CosineAnnealingWarmRestarts` schedule.
- At epoch `training.unfreeze_epoch` (default 11), the whole backbone is
  unfrozen and a fresh optimizer/scheduler is built at
  `lr_init * lr_finetune_factor` for full fine-tuning.
- Early stopping on validation loss (`training.patience`).
- Outputs, by default under `./outputs/`:
  - `checkpoints/best_hybridseednet.pth` — best weights only
  - `checkpoints/hybridseednet_checkpoint.pth` — full checkpoint (weights +
    class names + config + training history)
  - `training_curves.png`
  - `train.log`

Override any hyperparameter from the CLI instead of editing the YAML:
```bash
hsn-train --config configs/default.yaml \
    --set training.max_epochs=50 \
    --set dataloader.batch_size=64 \
    --set training.lr_init=5e-4
```

Or keep experiment-specific configs as separate files, e.g. `configs/high_lr.yaml`,
and just point `--config` at whichever one you want.

---

## 3. Evaluate on the test set

```bash
hsn-evaluate --config configs/default.yaml \
    --checkpoint outputs/checkpoints/best_hybridseednet.pth
```

Prints accuracy/precision/recall/F1 and a full per-class classification
report, and saves `outputs/confusion_matrix.png` (raw counts + row-normalized).

---

## 4. Compare against baseline architectures

Trains MobileNetV2, MobileNetV3-Small, ResNet50, ResNeXt50, and
EfficientNet-B0 on the same data/split/hyperparameters, then compares them
against your trained HybridSeedNet checkpoint:

```bash
hsn-baselines --config configs/default.yaml \
    --checkpoint outputs/checkpoints/best_hybridseednet.pth \
    --epochs 30
```

Outputs `outputs/baseline_comparison.csv` and `outputs/model_comparison.png`.

---

## 5. Ablation study (does CBAM / Mish actually help?)

Trains four variants — MobileNetV2 alone, +Mish only, +CBAM only, and the
full HybridSeedNet — under identical conditions:

```bash
hsn-ablation --config configs/default.yaml --epochs 30
```

Outputs `outputs/ablation_results.csv` and `outputs/ablation_study.png`.

---

## 6. Explainability — Grad-CAM

One heatmap per class, sampled from the test set:
```bash
hsn-gradcam --config configs/default.yaml \
    --checkpoint outputs/checkpoints/best_hybridseednet.pth
```

Or for a single arbitrary image:
```bash
hsn-gradcam --config configs/default.yaml \
    --checkpoint outputs/checkpoints/best_hybridseednet.pth \
    --image path/to/seed.jpg
```

Saves `Original | Heatmap | Overlay` panels to `outputs/gradcam/`.

---

## 7. Predict a single image

```bash
hsn-predict --config configs/default.yaml \
    --checkpoint outputs/checkpoints/hybridseednet_checkpoint.pth \
    --image path/to/seed.jpg \
    --save-plot outputs/prediction.png
```

Note: use the **full checkpoint** (`hybridseednet_checkpoint.pth`) here, not
the best-weights-only file — it carries the class name list so predictions
are labeled correctly without needing the processed dataset on disk.

---

## Configuration reference

All settings live in `configs/default.yaml`. Key sections:

| Section        | Controls |
|----------------|----------|
| `data`         | raw/processed paths, image size, split ratios |
| `dataloader`   | batch size, workers, pin_memory |
| `augmentation` | flip/rotation/color-jitter/grayscale probabilities |
| `model`        | backbone, CBAM on/off + hyperparams, Mish on/off, dropout, freeze_layers |
| `training`     | device, epochs, LR schedule, fine-tuning epoch, early stopping, class weighting |
| `checkpoint`   | output paths for weights/checkpoint |
| `logging`      | output directory and log file name |
| `gradcam`      | target layer for CAM hooks, overlay blend alpha |

Any leaf value can be overridden per-run without touching the file:
```bash
--set training.max_epochs=40 --set model.freeze_layers=0
```
Booleans/null accept YAML-style lowercase (`true`, `false`, `null`) as well as
Python literals, numbers, and lists.

To run a completely separate experiment, copy `configs/default.yaml` to e.g.
`configs/experiment_a.yaml`, edit it, and pass `--config configs/experiment_a.yaml`.

---

## Notes on the architecture

- **Backbone:** MobileNetV2, `torchvision` ImageNet-pretrained weights, first
  `freeze_layers` feature blocks frozen for the initial training phase.
- **CBAM:** channel attention (shared MLP over avg+max pooled features) →
  spatial attention (7×7 conv over channel-pooled maps), applied sequentially
  to the backbone's 1280-channel output.
- **Mish activation** (`x * tanh(softplus(x))`) throughout the classifier
  head, in place of ReLU.
- **Classifier head:** `GAP → BN → Dropout → 1280→512 → Mish → BN → Dropout →
  512→256 → Mish → BN → 256→num_classes`.
- **Grad-CAM** hooks the final conv layer of the backbone (configurable via
  `gradcam.target_layer`, dotted-path with negative-index support, e.g.
  `backbone.-1.0`).

## Requirements

See `requirements.txt` / `pyproject.toml`. Notable dependencies:
`torch`, `torchvision`, `opencv-python-headless` (Grad-CAM heatmaps),
`pillow-heif` (HEIC), `rawpy` (DNG/raw), `scikit-learn` (metrics + splitting),
`pandas`/`matplotlib`/`seaborn` (comparison tables & plots).
