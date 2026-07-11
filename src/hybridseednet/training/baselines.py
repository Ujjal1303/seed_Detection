"""Train and evaluate standard baseline architectures (MobileNetV2, MobileNetV3-Small,
ResNet50, ResNeXt50, EfficientNet-B0) on the same data/splits/hyperparameters, and
compare them against a trained HybridSeedNet checkpoint.

Run via:
    hsn-baselines --config configs/default.yaml --checkpoint outputs/checkpoints/best_hybridseednet.pth
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from hybridseednet.data.datasets import build_dataloaders, build_datasets, compute_class_weights
from hybridseednet.models.baselines import BASELINE_NAMES, build_baseline
from hybridseednet.models.hybrid_seed_net import HybridSeedNet
from hybridseednet.training.engine import evaluate, get_predictions, train_one_epoch
from hybridseednet.training.plots import plot_model_comparison
from hybridseednet.utils.config import load_config
from hybridseednet.utils.logging_setup import setup_logging
from hybridseednet.utils.seed import get_device, set_seed


def train_and_eval_baseline(model_name, num_classes, cfg, train_loader, val_loader, test_loader,
                             class_weights_tensor, device, logger, epochs=30, patience=8):
    logger.info(f"Training baseline: {model_name}")
    m = build_baseline(model_name, num_classes).to(device)

    optimizer = torch.optim.AdamW(m.parameters(), lr=cfg.training.lr_init, weight_decay=cfg.training.weight_decay)
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor) if class_weights_tensor is not None else nn.CrossEntropyLoss()

    best_weights, best_val_loss, patience_counter = None, float("inf"), 0

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(m, train_loader, criterion, optimizer, device, cfg.training.grad_clip_norm)
        val_loss, val_acc = evaluate(m, val_loader, criterion, device)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = copy.deepcopy(m.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= patience:
            break
        if epoch % 5 == 0:
            logger.info(f"  Epoch {epoch:3d}: train_acc={train_acc*100:.1f}%, val_acc={val_acc*100:.1f}%")

    m.load_state_dict(best_weights)

    y_true, y_pred, _ = get_predictions(m, test_loader, device)
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    total_params = sum(p.numel() for p in m.parameters()) / 1e6

    logger.info(f"  Test Accuracy: {acc*100:.2f}%  |  F1: {f1*100:.2f}%  |  Params: {total_params:.2f}M")
    return {"model": model_name, "accuracy": acc * 100, "precision": prec * 100,
            "recall": rec * 100, "f1": f1 * 100, "params_M": total_params}


def run_baselines(cfg, hybrid_checkpoint_path: str, epochs: int = 30):
    logger = setup_logging(cfg.logging.output_dir, name="baselines")
    set_seed(cfg.seed)
    device = get_device(cfg.training.device)

    train_dataset, val_dataset, test_dataset = build_datasets(cfg)
    train_loader, val_loader, test_loader = build_dataloaders(cfg, train_dataset, val_dataset, test_dataset)
    class_names = train_dataset.classes
    num_classes = len(class_names)

    class_weights_tensor = None
    if cfg.training.use_class_weights:
        class_weights_tensor = compute_class_weights(train_dataset, device)

    results = []
    for name in BASELINE_NAMES:
        result = train_and_eval_baseline(
            name, num_classes, cfg, train_loader, val_loader, test_loader,
            class_weights_tensor, device, logger, epochs=epochs,
        )
        results.append(result)

    # Evaluate the trained HybridSeedNet checkpoint for the comparison row
    model = HybridSeedNet.from_config(cfg, num_classes=num_classes).to(device)
    state_dict = torch.load(hybrid_checkpoint_path, map_location=device)
    if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
        state_dict = state_dict["model_state_dict"]
    model.load_state_dict(state_dict)

    y_true, y_pred, _ = get_predictions(model, test_loader, device)
    hybrid_params = model.count_parameters()[0] / 1e6
    results.append({
        "model": "HybridSeedNet (Ours)",
        "accuracy": accuracy_score(y_true, y_pred) * 100,
        "precision": precision_score(y_true, y_pred, average="weighted", zero_division=0) * 100,
        "recall": recall_score(y_true, y_pred, average="weighted", zero_division=0) * 100,
        "f1": f1_score(y_true, y_pred, average="weighted", zero_division=0) * 100,
        "params_M": hybrid_params,
    })

    df = pd.DataFrame(results).sort_values("accuracy", ascending=False).reset_index(drop=True)

    logger.info("\n" + "=" * 75)
    logger.info("           MODEL COMPARISON TABLE")
    logger.info("=" * 75)
    logger.info("\n" + df.to_string(index=False))
    logger.info("=" * 75)

    output_dir = Path(cfg.logging.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_dir / "baseline_comparison.csv", index=False)
    plot_model_comparison(df, output_dir / "model_comparison.png")
    logger.info(f"Comparison table and chart saved to {output_dir}")

    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and compare baseline models against HybridSeedNet")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--checkpoint", type=str, required=True, help="Trained HybridSeedNet weights (.pth)")
    parser.add_argument("--epochs", type=int, default=30, help="Max epochs per baseline model")
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    args = parser.parse_args()

    cfg = load_config(args.config, overrides=args.overrides)
    run_baselines(cfg, args.checkpoint, epochs=args.epochs)


if __name__ == "__main__":
    main()
