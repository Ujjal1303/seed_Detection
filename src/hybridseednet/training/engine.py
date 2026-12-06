"""Single-epoch training and evaluation loops, shared by the main trainer,
baseline comparison, and ablation study scripts."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from tqdm import tqdm

#: Training-compute precisions. ``None`` means "run the matmuls in fp32".
#: bf16 rather than fp16 because it shares fp32's exponent range, so there is no
#: loss-scale underflow and no GradScaler to skip steps.
PRECISION_DTYPES: dict[str, "torch.dtype | None"] = {"fp32": None, "bf16": torch.bfloat16}


def train_one_epoch(
    model: nn.Module,
    loader,
    criterion,
    optimizer,
    device: torch.device,
    grad_clip_norm: float | None = 1.0,
    precision: str = "fp32",
) -> tuple[float, float]:
    """One training epoch, optionally under bf16 autocast.

    ``precision`` applies to the forward matmuls only. The loss and the argmax
    are cast back to fp32 before they are scored, so ``train_loss``/``train_acc``
    are accumulated at fp32 precision rather than bf16's 7 mantissa bits — at
    which ``0.9560`` would otherwise quantise to ~0.9531 and the logged history
    would disagree with eval by a visible third decimal.

    Evaluation is deliberately *not* in scope: ``evaluate_full`` and
    ``get_predictions`` are separate functions, and autocast is a context
    manager that cannot leak past this loop. Every metric a report cites is
    therefore computed in fp32 regardless of ``precision``.
    """
    if precision not in PRECISION_DTYPES:
        raise ValueError(f"precision must be one of {sorted(PRECISION_DTYPES)}, got {precision!r}")
    amp_dtype = PRECISION_DTYPES[precision]

    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in tqdm(loader, desc="Train", leave=False):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        with torch.autocast(device_type=images.device.type, dtype=amp_dtype,
                            enabled=amp_dtype is not None):
            logits = model(images)
        logits_f = logits.float()
        loss = criterion(logits_f, labels)
        loss.backward()

        if grad_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)

        optimizer.step()

        total_loss += loss.item() * images.size(0)
        preds = logits_f.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += images.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model: nn.Module, loader, criterion, device: torch.device) -> tuple[float, float]:
    """Backwards-compatible (loss, accuracy) evaluation."""
    stats = evaluate_full(model, loader, criterion, device)
    return stats["loss"], stats["accuracy"]


@torch.no_grad()
def evaluate_full(
    model: nn.Module,
    loader,
    criterion,
    device: torch.device,
    num_classes: int | None = None,
) -> dict:
    """Evaluate returning loss, accuracy and macro-F1.

    Macro-F1 matters here because model selection used to key on loss alone.
    On an 8-class problem with sizes from 72 to 664, the lowest-loss checkpoint is
    not reliably the best-macro-F1 checkpoint, so selecting on loss and then
    reporting F1 measures something the selection never optimised.  The shared
    protocol selects on val macro-F1 instead.
    """
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    preds_all, labels_all = [], []

    for images, labels in tqdm(loader, desc="Eval", leave=False):
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)

        total_loss += loss.item() * images.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += images.size(0)
        preds_all.append(preds.cpu().numpy())
        labels_all.append(labels.cpu().numpy())

    y_true = np.concatenate(labels_all) if labels_all else np.array([])
    y_pred = np.concatenate(preds_all) if preds_all else np.array([])
    n = max(num_classes, 1) if num_classes else None
    macro_f1 = (
        float(f1_score(y_true, y_pred, labels=list(range(n)), average="macro", zero_division=0))
        if y_true.size
        else 0.0
    )
    return {
        "loss": total_loss / max(total, 1),
        "accuracy": correct / max(total, 1),
        "macro_f1": macro_f1,
    }


@torch.no_grad()
def get_predictions(model: nn.Module, loader, device: torch.device):
    """Run inference over a full loader; returns (y_true, y_pred, y_probs)."""
    model.eval()
    all_preds, all_labels, all_probs = [], [], []

    for images, labels in tqdm(loader, desc="Predict", leave=False):
        images = images.to(device)
        logits = model(images)
        probs = F.softmax(logits, dim=1)
        preds = logits.argmax(dim=1).cpu().numpy()

        all_preds.extend(preds)
        all_labels.extend(labels.numpy())
        all_probs.extend(probs.cpu().numpy())

    return np.array(all_labels), np.array(all_preds), np.array(all_probs)
