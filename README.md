# HybridSeedNet

Attention-based, lightweight CNN for seed type and quality classification, with
Grad-CAM explainability.

> ## Read this before quoting any number from this repository
>
> **This dataset cannot measure what the project name suggests.** Each of the 8
> classes comes from exactly one source directory, and each directory is a single
> recording. So the 3303 images are frames of **8 videos**, and every train / val /
> test image of a class is a frame of the *same* recording.
>
> Consequences:
> - A test score here measures **within-video discrimination**, not whether the
>   model recognises seed license or quality. A model can score highly by
>   identifying the recording — background, table, lighting, photographer.
> - The effective sample size is **8, not 3303**. The per-image bootstrap
>   intervals in `training/metrics.py` are correspondingly far too narrow.
> - The grouped split is a **within-video temporal split**. It guarantees no
>   near-duplicate frame straddles a boundary; it cannot make partitions
>   independent, because there is no second video to draw from.
>
> The single highest-value improvement to this project is collecting more
> recordings (2–3 per class), not any architecture change. Full evidence, with
> measurements, is in [`docs/DATASET.md`](docs/DATASET.md). The check runs
> automatically at the start of every preprocessing job.

The historical numbers in `outputs/` came from a row-level random split that put
**370 near-duplicate pairs across the split with a minimum Hamming distance of
0**, and gave 100% of test images a training frame within 3 frames. They are kept
for reference and are not comparable to anything produced by the current code.

**Current architecture (v2):** MobileNetV2 tapped at two depths (96ch@14x14 and
1280ch@7x7) → a second-order `TexturePyramid` stream and a `GlobalContextBranch`
descriptor → per-pixel `GatedMultiScaleFusion` → CBAM → Mish dual head. Every one
of those eight claims is a config toggle so the ablation measures them instead of
asserting them. v1 is preserved unchanged for comparison.

Everything runs from the CLI, is checkpointed every epoch so a power cut costs
you at most one epoch, and is reproducible from a single YAML config.

---

## Project structure

```
hybridseednet/
├── configs/
│   ├── default.yaml           # all hyperparameters & paths
│   └── legacy_random.yaml     # the historical leaky protocol, kept for measurement
├── docs/
│   ├── DATASET.md             # what this data can and cannot answer (read first)
│   └── ARCHITECTURE.md        # v2 fusion design as implemented, with the shapes
├── src/hybridseednet/
│   ├── data/
│   │   ├── cleaning.py        # missing files, MD5 dedup, conflicting-label audit
│   │   ├── splits.py          # pHash, frame grouping, coalescing, annealed split
│   │   ├── preprocess.py      # end-to-end preparation + leakage audit
│   │   ├── preprocess_images.py
│   │   └── datasets.py        # loading, augmentation, class weights
│   ├── models/
│   │   ├── layers.py          # Mish, CBAM, TexturePyramid, GatedMultiScaleFusion,
│   │   │                      # DualHead, GlobalContextBranch
│   │   ├── hybrid_seed_net.py     # v1, preserved unchanged
│   │   ├── hybrid_seed_net_v2.py  # v2
│   │   └── factory.py         # single registry: v1, v2, and 7 baselines
│   ├── training/
│   │   ├── engine.py          # train_one_epoch / evaluate_full / get_predictions
│   │   ├── experiment.py      # THE protocol: one (config, model, seed) run
│   │   ├── checkpointing.py   # per-epoch full-state window: atomic save, resume
│   │   ├── metrics.py         # macro/per-class metrics + stratified bootstrap
│   │   ├── reporting.py       # CSV / Markdown / plots from run JSON
│   │   ├── train.py           # single-run or suite CLI
│   │   ├── baselines.py       # baselines under the same protocol
│   │   ├── ablation.py        # 8 single-toggle axes
│   │   ├── evaluate.py        # test metrics from a checkpoint
│   │   └── plots.py
│   ├── inference/
│   │   ├── predict.py
│   │   ├── gradcam.py
│   │   └── gradcam_cli.py
│   ├── utils/
│   │   ├── config.py          # YAML loader + dotted CLI overrides
│   │   ├── seed.py
│   │   └── logging_setup.py
├── tests/                     # 172 tests, stdlib unittest (no extra dependency)
│   └── fixtures.py
├── requirements.txt
├── pyproject.toml
└── README.md
```

Run the tests with:

```bash
python -m unittest discover -s tests -t tests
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

```bash
hsn-preprocess --config configs/default.yaml
```

What it does, in order:

1. **Audits** the manifest: missing files, exact MD5 duplicates, and
   byte-identical files carrying **conflicting labels** (there are 70 of those in
   this dataset — no rule can recover the intended label, so they are dropped and
   listed in `outputs/reports/dedup_report.csv`).
2. **Warns about source structure.** Because the label is derived from the parent
   directory, one class is one recording here. See the warning box at the top of
   this file.
3. **Groups** near-duplicates. Frame bursts (`data.grouping.max_frame_gap`) are
   merged by pHash, then any residual near-duplicate pair *coalesces both whole
   groups* until no cross-group near-duplicate remains. Coalescing whole groups
   rather than clipping an edge is what makes the audit provably clean.
4. **Splits** by group using simulated annealing with an explicit per-class
   starvation penalty, so no group is ever divided.
5. **Audits the result** and refuses to claim a clean split unless groups-crossing
   = 0 and cross-split near-duplicates = 0.
6. **Materialises** the tree, then verifies it matches the manifest exactly.

Adjust paths without editing the YAML:
```bash
hsn-preprocess --config configs/default.yaml \
    --set data.raw_csv=/path/to/dataset.csv \
    --set data.raw_dir=/path/to/dataset \
    --set data.processed_dir=/somewhere/else \
    --set logging.output_dir=/somewhere/else
```

Reports land in `outputs/reports/`: `split_summary.csv`, `leakage_audit.csv`,
`split_warnings.txt`, `split_manifest.csv`. The audit file records the full row
funnel (source rows → usable → materialised) so it can never silently disagree
with the manifest that was actually written.

`data.split_strategy=legacy_random` reproduces the old leaky split. It exists
only so the leakage can be measured and reported — never use it for a headline
number.

---

## 2. Train

```bash
hsn-train --config configs/default.yaml                 # one seed
hsn-train --config configs/default.yaml --seeds 42 1337 2024
hsn-train --config configs/default.yaml --suite         # every registered model
```

What a run does, identically for **every** model:

- ImageNet-initialised backbone, first `model.freeze_layers` blocks frozen.
- Class-weighted cross-entropy with label smoothing, AdamW, gradient clipping.
- At `training.unfreeze_epoch` the backbone unfreezes and the optimiser is
  rebuilt at `lr_init * lr_finetune_factor`.
- **Checkpoint selection on validation macro-F1**, not loss. On an imbalanced
  8-class problem, loss rewards confidently ignoring the rare classes.
- Early stopping on that same metric.

Outputs per run, under `outputs/`:
- `runs/<model>_seed<seed>.json` — per-run metrics, per-class table, bootstrap CIs
- `checkpoints/<model>_seed<seed>/best.pth` — the checkpoint the metrics came from
- `checkpoints/<model>_seed<seed>/epoch/` — the rolling resume window (below)
- `suite_results.{json,csv,md}` and `model_comparison.png` when a suite is run
- `per_class_results.csv`, `per_class_summary.csv`, `confusion_matrices/`

### Interrupted runs continue where they stopped

Every epoch writes the **complete** training state — weights, optimiser
moments, schedule, best-so-far weights, early-stopping counters, metric history
and the RNG stream — to `checkpoints/<tag>/epoch/epoch_NNNN.pth`, keeps the
newest `checkpoint.keep_epoch_checkpoints` (default 3) and deletes the rest, so
disk use is bounded no matter how long the run is. The file is written to a
temporary name and `os.replace`d, so a power cut mid-write leaves the previous
checkpoint intact rather than a truncated one.

Re-issuing the **same command** resumes: a suite killed at model 6 of 9 comes
back as model 6, epoch 17. A resumed run produces bit-identical metrics to an
uninterrupted one (asserted by `tests/test_checkpointing.py`, and on real data
for a hard kill during epoch 3).

`--rerun` discards the window and trains from scratch. A resume is *refused*,
naming each offending key, if the config no longer matches the one the
checkpoint was trained under — resuming across a protocol change would produce
a result belonging to neither protocol.

`--rerun` retrains runs that already have a result file.

Override anything from the CLI:
```bash
hsn-train --config configs/default.yaml \
    --set training.max_epochs=50 \
    --set training.lr_init=5e-4
```

---

## 3. Evaluate on the test set

```bash
hsn-evaluate --config configs/default.yaml \
    --checkpoint outputs/checkpoints/hybridseednet_v2_seed42/best.pth
```

Reports accuracy, balanced accuracy, macro and weighted precision/recall/F1, the
full per-class table, bootstrap confidence intervals, and a confusion matrix.
The model to rebuild is read from the checkpoint, so the config's `model.name`
does not have to match.

---

## 4. Compare against baseline architectures

```bash
hsn-baselines --config configs/default.yaml
```

MobileNetV2, MobileNetV3-Small/Large, ResNet18, ResNet50, ResNeXt50,
EfficientNet-B0, plus v1 and v2 — all through `run_experiment`, so the split,
augmentation, loss, optimiser, schedule, checkpoint selection and metric code are
byte-identical and only the architecture changes. Add `--baselines-only` to skip
v1/v2.

> A previous version of this project trained baselines with a *different* number
> of epochs, no class weighting and its own optimiser settings, and reported
> weighted F1. That is why EfficientNet-B0 appeared to beat HybridSeedNet at
> 4.02M parameters against 3.22M. The comparison was not a comparison; the result
> reversed under a fair protocol.

---

## 5. Ablation study — do the eight components actually help?

```bash
hsn-ablation --config configs/default.yaml
```

Each variant differs from `full` by **exactly one flag** and runs through the same
`run_experiment` code path on all three seeds:

| variant | removes |
|---|---|
| `no_multi_tap` | the stride-16 shallow tap |
| `no_texture_stream` | the TexturePyramid |
| `no_global_branch` | the GlobalContextBranch |
| `no_gated_fusion` | the per-pixel gate (plain sum) |
| `no_cbam` | channel + spatial attention |
| `no_mish` | Mish (→ ReLU) |
| `no_dual_head` | the second classifier head |
| `no_label_smoothing` | label smoothing (0.1 → 0.0) |
| `v1_equivalent` | *all* of the above (extra control, not one of the eight) |

`no_mish` and `no_label_smoothing` leave the parameter count unchanged by design —
Mish is parameter-free and label smoothing is a loss setting. The suite tests
assert that every other axis does change the parameter count, and that `no_mish`
really swaps the activation everywhere including inside the texture and fusion
stacks.

Outputs `ablation_results.{csv,md}`, `ablation_study.png` (mean ± std, plus a
delta-vs-full panel shaded at ±1 std) and `ablation_summary.json`.

**A negative delta means the component was not earning its parameters.** A delta
inside one std is not evidence either way.

---

## 6. Explainability — Grad-CAM

```bash
hsn-gradcam --config configs/default.yaml \
    --checkpoint outputs/checkpoints/hybridseednet_v2_seed42/best.pth
```
or for a single image with `--image path/to/seed.jpg`.

---

## 7. Predict a single image

```bash
hsn-predict --config configs/default.yaml \
    --checkpoint outputs/checkpoints/hybridseednet_v2_seed42/best.pth \
    --image path/to/seed.jpg \
    --save-plot outputs/prediction.png
```

Weights are loaded with `strict=True`, so a config/architecture mismatch is
reported instead of producing confident nonsense.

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
| `checkpoint`   | weights path, per-epoch window size, resume on/off |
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

### v2 (current)

Three streams, fused once, then one shared head:

- **Shape stream** — MobileNetV2 (ImageNet), tapped at two depths: 96ch@14x14
  (stride 16) and 1280ch@7x7 (stride 32). The shallow tap is the point of v2: at
  7x7 a single seed covers only a few cells, so v1's features had already
  discarded the fine detail that separates these classes. Only the shallow tap
  gets a residual refinement block — a full-width block on the 1280ch tap would
  add ~3.3M parameters that the fusion's 1x1 projection immediately discards.
- **Texture stream** — `TexturePyramid` on the deep tap. Seed disease is largely a
  texture problem (lesions, speckling, husk patterns), and second-order statistics
  carry signal that mean-pooling discards: global channel mean/std, plus a small
  learned conv stack over the map concatenated with its local std.
- **Global branch** — `GlobalContextBranch` bottleneck over the globally pooled
  deep tap. The texture stream is local statistics; the head also needs an
  image-level view (colour cast, background uniformity, seed coverage) for ~0.36M
  parameters.
- **Fusion** — taps are resampled to a common resolution and combined by
  `GatedMultiScaleFusion`, which predicts a per-pixel gate, so the network can
  decide *per location* whether shape or texture is the better evidence. The
  texture and global streams are vectors and are concatenated into the head
  instead, since there is no spatial information left to gate on.
- **CBAM** — channel attention then spatial attention on the fused map.
- **Mish** (`x * tanh(softplus(x))`) throughout, in place of ReLU.
- **Dual head** — two classifier heads summed at inference, giving an independent
  gradient signal per head at this dataset size. `mode="shared"` forces identical
  weights, which isolates the effect of having two heads from them being
  independent.

Parameter counts: v2 4.87M, v1 3.22M, `v1_equivalent` control 2.72M.

Bad tap indices or channel counts raise at construction time with a message
naming the fix, rather than surfacing as a conv shape error mid-forward.

### v1 (preserved)

MobileNetV2 → CBAM on the 1280ch output → Mish MLP head
(`GAP → BN → Dropout → 1280→512 → Mish → BN → Dropout → 512→256 → Mish → BN → 256→classes`).
Unchanged, so the historical comparison stays possible.

### Grad-CAM

Hooks the target conv layer (configurable via `gradcam.target_layer`, dotted path
with negative-index support, e.g. `backbone.-1.0`), and is safe on a
single-image batch. When the configured layer's spatial size cannot be reduced
to a usable heatmap, the layer is resolved by name and the achieved resolution is
reported rather than silently cropping.

## Requirements

See `requirements.txt` / `pyproject.toml`. Notable dependencies:
`torch`, `torchvision`, `opencv-python-headless` (Grad-CAM heatmaps),
`pillow-heif` (HEIC), `rawpy` (DNG/raw), `scikit-learn` (metrics + splitting),
`pandas`/`matplotlib`/`seaborn` (comparison tables & plots).

Tests use stdlib `unittest`, so no test dependency is required:

```bash
python -m unittest discover -s tests -t tests
```
