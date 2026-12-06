"""Evaluate a trained checkpoint on the test split with the shared metric bundle.

Reports accuracy, macro- and weighted-averaged precision/recall/F1, the full
per-class table, bootstrap confidence intervals and a confusion matrix.

The original version reported only **weighted** averages, which on an imbalanced
8-class problem lets a model that fails entirely on a rare class still score well.
Macro-F1 is now the headline.

Run via:
    hsn-evaluate --config configs/default.yaml --checkpoint outputs/checkpoints/hybridseednet_v2_seed42/best.pth
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from hybridseednet.data.datasets import build_dataloaders, build_datasets
from hybridseednet.models.factory import build_model
from hybridseednet.training.checkpointing import EPOCH_SUBDIR
from hybridseednet.training.engine import get_predictions
from hybridseednet.training.experiment import apply_matmul_precision
from hybridseednet.training.metrics import compute_metrics
from hybridseednet.training.plots import plot_confusion_matrix
from hybridseednet.utils.config import load_config
from hybridseednet.utils.seed import get_device


def checkpoint_tag(checkpoint_path: str | Path) -> str:
    """Run tag a checkpoint belongs to, for naming ``eval_<tag>.json``.

    ``<tag>/best.pth`` gives the tag directly. A rolling-window checkpoint is
    one level deeper (``<tag>/epoch/epoch_NNNN.pth``), and taking its immediate
    parent would call every one of them ``epoch`` - so evaluating a window file
    from each of the 27 runs would silently overwrite a single ``eval_epoch.json``.
    """
    path = Path(checkpoint_path)
    if path.parent.name == EPOCH_SUBDIR:
        return path.parent.parent.name
    return path.parent.name


def load_checkpoint(cfg, checkpoint_path: str, device, num_classes: int):
    """Rebuild the model the checkpoint was trained from and load its weights."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        class_names = checkpoint.get("class_names")
        model_name = checkpoint.get("model_name") or cfg.model.name
    else:
        state_dict = checkpoint
        class_names = None
        model_name = cfg.model.name

    n_out = len(class_names) if class_names else num_classes
    model = build_model(cfg, num_classes=n_out, model_name=model_name)
    # Strict loading: a config/architecture mismatch must be reported here rather
    # than producing confidently wrong predictions later.
    model.load_state_dict(state_dict, strict=True)
    return model.to(device).eval(), class_names, model_name


def run_evaluation(cfg, checkpoint_path: str, save_figures: bool = True) -> dict:
    # Same fp32 kernel path the training run used (TF32 vs IEEE fp32), so the
    # numbers recomputed here agree with the ones already in the run's JSON.
    apply_matmul_precision(cfg)
    device = get_device(cfg.training.device)
    train_dataset, _, test_dataset = build_datasets(cfg)
    _, _, test_loader = build_dataloaders(cfg, train_dataset, train_dataset, test_dataset)

    model, class_names, model_name = load_checkpoint(
        cfg, checkpoint_path, device, num_classes=len(train_dataset.classes)
    )
    class_names = class_names or train_dataset.classes

    y_true, y_pred, y_probs = get_predictions(model, test_loader, device)
    metrics = compute_metrics(
        y_true,
        y_pred,
        class_names=class_names,
        y_score=y_probs,
        bootstrap_iterations=cfg.evaluation.bootstrap_iterations,
    )

    print("=" * 62)
    print(f"Test results — {model_name}")
    print("=" * 62)
    print(f"Accuracy          : {metrics['accuracy']*100:.2f}%")
    print(f"Balanced accuracy : {metrics['balanced_accuracy']*100:.2f}%")
    print(f"Macro    F1       : {metrics['macro_f1']*100:.2f}%")
    print(f"Macro    precision: {metrics['macro_precision']*100:.2f}%")
    print(f"Macro    recall   : {metrics['macro_recall']*100:.2f}%")
    print(f"Weighted F1       : {metrics['weighted_f1']*100:.2f}%")
    for key in ("accuracy", "macro_f1"):
        ci = metrics.get("bootstrap_ci", {}).get(key)
        if ci:
            print(
                f"  {key} 95% CI: [{ci['ci_low']*100:.2f}, {ci['ci_high']*100:.2f}] "
                f"(std {ci['std']*100:.2f})"
            )
    if "roc_auc_macro" in metrics:
        print(f"Macro ROC-AUC     : {metrics['roc_auc_macro']*100:.2f}%")
    if "absent_from_test" in metrics:
        print(f"WARNING: {metrics['macro_f1_caveat']}")

    print("\nPer class:")
    print(f"  {'class':<26}{'prec':>8}{'rec':>8}{'F1':>8}{'support':>9}")
    for name, row in metrics["per_class"].items():
        print(
            f"  {name:<26}{row['precision']*100:>7.1f}%{row['recall']*100:>7.1f}%"
            f"{row['f1']*100:>7.1f}%{row['support']:>9}"
        )

    output_dir = Path(cfg.logging.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tag = checkpoint_tag(checkpoint_path)
    payload = {k: v for k, v in metrics.items() if k != "history"}
    (output_dir / f"eval_{tag}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if save_figures:
        cm_path = output_dir / f"confusion_matrix_{tag}.png"
        # Positional (matrix, y_pred, class_names, output_path) - reporting.py
        # calls it the same way. Dropping y_pred here passed class_names in as
        # y_pred and the path in as class_names, which raised only when the
        # figure was actually being rendered: the JSON landed, the process
        # exited non-zero, and the pass reported a failure it had half-done.
        plot_confusion_matrix(
            np.array(metrics["confusion_matrix"]),
            None,
            class_names,
            cm_path,
            out_labels=class_names,
        )
        print(f"\nConfusion matrix: {cm_path}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a checkpoint on the test set with shared metrics"
    )
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model weights (.pth)")
    parser.add_argument(
        "--no-figures", action="store_true", help="Skip confusion-matrix rendering"
    )
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    args = parser.parse_args()

    cfg = load_config(args.config, overrides=args.overrides)
    run_evaluation(cfg, args.checkpoint, save_figures=not args.no_figures)


if __name__ == "__main__":
    main()
