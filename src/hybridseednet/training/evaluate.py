"""Evaluate a trained HybridSeedNet checkpoint on the test split.

Produces accuracy/precision/recall/F1, a per-class classification report,
and a confusion matrix plot.

Run via:
    hsn-evaluate --config configs/default.yaml --checkpoint outputs/checkpoints/best_hybridseednet.pth
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score

from hybridseednet.data.datasets import build_dataloaders, build_datasets
from hybridseednet.models.hybrid_seed_net import HybridSeedNet
from hybridseednet.training.engine import get_predictions
from hybridseednet.training.plots import plot_confusion_matrix
from hybridseednet.utils.config import load_config
from hybridseednet.utils.logging_setup import setup_logging
from hybridseednet.utils.seed import get_device, set_seed


def run_evaluation(cfg, checkpoint_path: str):
    logger = setup_logging(cfg.logging.output_dir, name="evaluate")
    set_seed(cfg.seed)
    device = get_device(cfg.training.device)

    train_dataset, val_dataset, test_dataset = build_datasets(cfg)
    _, _, test_loader = build_dataloaders(cfg, train_dataset, val_dataset, test_dataset)
    class_names = train_dataset.classes

    model = HybridSeedNet.from_config(cfg, num_classes=len(class_names)).to(device)
    state_dict = torch.load(checkpoint_path, map_location=device)
    if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
        state_dict = state_dict["model_state_dict"]
    model.load_state_dict(state_dict)

    y_true, y_pred, y_probs = get_predictions(model, test_loader, device)

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    recall = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    logger.info("=" * 50)
    logger.info("HybridSeedNet — Test Set Results")
    logger.info("=" * 50)
    logger.info(f"Accuracy  : {accuracy*100:.2f}%")
    logger.info(f"Precision : {precision*100:.2f}%")
    logger.info(f"Recall    : {recall*100:.2f}%")
    logger.info(f"F1-Score  : {f1*100:.2f}%")
    logger.info("\n" + classification_report(y_true, y_pred, target_names=class_names, digits=4))

    output_dir = Path(cfg.logging.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cm_path = output_dir / "confusion_matrix.png"
    plot_confusion_matrix(y_true, y_pred, class_names, cm_path)
    logger.info(f"Confusion matrix saved to {cm_path}")

    return {"accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate HybridSeedNet on the test set")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model weights (.pth)")
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    args = parser.parse_args()

    cfg = load_config(args.config, overrides=args.overrides)
    run_evaluation(cfg, args.checkpoint)


if __name__ == "__main__":
    main()
