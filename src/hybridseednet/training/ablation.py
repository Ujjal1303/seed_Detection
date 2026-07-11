"""Ablation study: quantify the individual contribution of CBAM and Mish
by training four variants of the backbone+head combination.

    Model A: MobileNetV2 only        (no CBAM, no Mish)
    Model B: MobileNetV2 + Mish      (no CBAM)
    Model C: MobileNetV2 + CBAM      (no Mish, uses ReLU)
    Model D: MobileNetV2 + CBAM + Mish = HybridSeedNet (full)

Run via:
    hsn-ablation --config configs/default.yaml
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score

from hybridseednet.data.datasets import build_dataloaders, build_datasets, compute_class_weights
from hybridseednet.models.ablation_model import ABLATION_CONFIGS, AblationModel
from hybridseednet.training.engine import evaluate, get_predictions, train_one_epoch
from hybridseednet.training.plots import plot_ablation_results
from hybridseednet.utils.config import load_config
from hybridseednet.utils.logging_setup import setup_logging
from hybridseednet.utils.seed import get_device, set_seed


def run_ablation(cfg, epochs: int = 30, patience: int = 8):
    logger = setup_logging(cfg.logging.output_dir, name="ablation")
    set_seed(cfg.seed)
    device = get_device(cfg.training.device)

    train_dataset, val_dataset, test_dataset = build_datasets(cfg)
    train_loader, val_loader, test_loader = build_dataloaders(cfg, train_dataset, val_dataset, test_dataset)
    num_classes = len(train_dataset.classes)

    class_weights_tensor = None
    if cfg.training.use_class_weights:
        class_weights_tensor = compute_class_weights(train_dataset, device)

    results = []
    for ablation_cfg in ABLATION_CONFIGS:
        logger.info(f"Training {ablation_cfg['name']}...")
        m = AblationModel(
            num_classes=num_classes,
            use_cbam=ablation_cfg["use_cbam"],
            use_mish=ablation_cfg["use_mish"],
            dropout1=cfg.model.dropout1,
            dropout2=cfg.model.dropout2,
        ).to(device)

        optimizer = torch.optim.AdamW(m.parameters(), lr=cfg.training.lr_init, weight_decay=cfg.training.weight_decay)
        criterion = nn.CrossEntropyLoss(weight=class_weights_tensor) if class_weights_tensor is not None else nn.CrossEntropyLoss()

        best_weights, best_val_loss, patience_counter = None, float("inf"), 0

        for epoch in range(1, epochs + 1):
            train_one_epoch(m, train_loader, criterion, optimizer, device, cfg.training.grad_clip_norm)
            val_loss, _ = evaluate(m, val_loader, criterion, device)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_weights = copy.deepcopy(m.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= patience:
                break

        m.load_state_dict(best_weights)
        y_true, y_pred, _ = get_predictions(m, test_loader, device)
        acc = accuracy_score(y_true, y_pred) * 100
        f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0) * 100

        logger.info(f"  Accuracy: {acc:.2f}%  F1: {f1:.2f}%")
        results.append({"model": ablation_cfg["name"], "accuracy": acc, "f1": f1})

    df = pd.DataFrame(results)
    logger.info("\n" + df.to_string(index=False))

    output_dir = Path(cfg.logging.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_dir / "ablation_results.csv", index=False)
    plot_ablation_results(df, output_dir / "ablation_study.png")
    logger.info(f"Ablation results and chart saved to {output_dir}")

    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run HybridSeedNet ablation study (CBAM / Mish contribution)")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--epochs", type=int, default=30, help="Max epochs per ablation variant")
    parser.add_argument("--patience", type=int, default=8, help="Early stopping patience per variant")
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    args = parser.parse_args()

    cfg = load_config(args.config, overrides=args.overrides)
    run_ablation(cfg, epochs=args.epochs, patience=args.patience)


if __name__ == "__main__":
    main()
