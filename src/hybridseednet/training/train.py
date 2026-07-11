"""Train HybridSeedNet end-to-end: dataset loading, class-weighted loss,
two-phase training (frozen backbone -> full fine-tuning), early stopping,
and checkpointing.

Run via:
    hsn-train --config configs/default.yaml
    hsn-train --config configs/default.yaml --set training.max_epochs=50
"""
from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import torch
import torch.nn as nn

from hybridseednet.data.datasets import build_dataloaders, build_datasets, compute_class_weights
from hybridseednet.models.hybrid_seed_net import HybridSeedNet
from hybridseednet.training.engine import evaluate, train_one_epoch
from hybridseednet.training.plots import plot_training_curves
from hybridseednet.utils.config import load_config
from hybridseednet.utils.logging_setup import setup_logging
from hybridseednet.utils.seed import get_device, set_seed


def build_optimizer_and_scheduler(model: nn.Module, cfg, lr: float):
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
        weight_decay=cfg.training.weight_decay,
        betas=(0.9, 0.999),
    )
    sched_cfg = cfg.training.scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=sched_cfg.t0, T_mult=sched_cfg.t_mult, eta_min=sched_cfg.eta_min
    )
    return optimizer, scheduler


def run_training(cfg):
    logger = setup_logging(cfg.logging.output_dir, cfg.logging.log_file)
    set_seed(cfg.seed)
    device = get_device(cfg.training.device)
    logger.info(f"Using device: {device}")
    if device.type == "cuda":
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")

    train_dataset, val_dataset, test_dataset = build_datasets(cfg)
    train_loader, val_loader, test_loader = build_dataloaders(cfg, train_dataset, val_dataset, test_dataset)

    class_names = train_dataset.classes
    num_classes = len(class_names)
    logger.info(f"Train samples: {len(train_dataset)} | Val: {len(val_dataset)} | Test: {len(test_dataset)}")
    logger.info(f"Classes ({num_classes}): {class_names}")

    model = HybridSeedNet.from_config(cfg, num_classes=num_classes).to(device)
    total_params, trainable_params = model.count_parameters()
    logger.info(f"Total params: {total_params:,} | Trainable: {trainable_params:,}")

    if cfg.training.use_class_weights:
        class_weights_tensor = compute_class_weights(train_dataset, device, logger)
        criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer, scheduler = build_optimizer_and_scheduler(model, cfg, cfg.training.lr_init)

    ckpt_dir = Path(cfg.checkpoint.dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_weights_path = ckpt_dir / cfg.checkpoint.best_weights_name

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "lr": []}
    best_val_loss = float("inf")
    best_val_acc = 0.0
    patience_counter = 0
    best_weights = None
    unfreeze_done = False

    logger.info("=" * 65)
    logger.info(f"{'Epoch':>5} | {'Train Loss':>10} | {'Train Acc':>9} | {'Val Loss':>8} | {'Val Acc':>7} | {'LR':>10}")
    logger.info("=" * 65)

    start_time = time.time()

    for epoch in range(1, cfg.training.max_epochs + 1):
        if epoch == cfg.training.unfreeze_epoch and not unfreeze_done:
            model.unfreeze_all()
            logger.info("All backbone layers unfrozen — switching to full fine-tuning.")
            optimizer, scheduler = build_optimizer_and_scheduler(
                model, cfg, cfg.training.lr_init * cfg.training.lr_finetune_factor
            )
            unfreeze_done = True

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, cfg.training.grad_clip_norm
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        scheduler.step(epoch)
        current_lr = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["lr"].append(current_lr)

        logger.info(
            f"{epoch:>5} | {train_loss:>10.4f} | {train_acc*100:>8.2f}% | "
            f"{val_loss:>8.4f} | {val_acc*100:>6.2f}% | {current_lr:>10.2e}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_weights = copy.deepcopy(model.state_dict())
            patience_counter = 0
            torch.save(best_weights, best_weights_path)
        else:
            patience_counter += 1

        if patience_counter >= cfg.training.patience:
            logger.info(f"Early stopping triggered at epoch {epoch}. Best val loss: {best_val_loss:.4f}")
            break

    total_time = time.time() - start_time
    logger.info("=" * 65)
    logger.info(f"Training complete in {total_time/60:.1f} minutes")
    logger.info(f"Best Validation Loss    : {best_val_loss:.4f}")
    logger.info(f"Best Validation Accuracy: {best_val_acc*100:.2f}%")
    logger.info(f"Best weights saved to   : {best_weights_path}")

    model.load_state_dict(best_weights)

    full_ckpt_path = ckpt_dir / cfg.checkpoint.full_checkpoint_name
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "class_names": class_names,
        "num_classes": num_classes,
        "img_size": cfg.data.img_size,
        "model_config": dict(cfg.model),
        "training_history": history,
    }
    torch.save(checkpoint, full_ckpt_path)
    logger.info(f"Full checkpoint saved to: {full_ckpt_path}")

    curves_path = Path(cfg.logging.output_dir) / "training_curves.png"
    plot_training_curves(history, curves_path)
    logger.info(f"Training curves saved to: {curves_path}")

    return model, history, (train_dataset, val_dataset, test_dataset), (train_loader, val_loader, test_loader)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train HybridSeedNet")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--set", dest="overrides", action="append", default=[],
                         help="Override config value: key.path=value (repeatable)")
    args = parser.parse_args()

    cfg = load_config(args.config, overrides=args.overrides)
    run_training(cfg)


if __name__ == "__main__":
    main()
