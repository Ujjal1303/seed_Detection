"""Plotting utilities: training curves, confusion matrices, model/ablation comparison charts."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix


def plot_training_curves(history: dict, output_path: str | Path) -> None:
    epochs_range = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("HybridSeedNet — Training Curves", fontsize=14, fontweight="bold")

    axes[0].plot(epochs_range, history["train_loss"], label="Train Loss", color="#2196F3")
    axes[0].plot(epochs_range, history["val_loss"], label="Val Loss", color="#F44336")
    axes[0].set_title("Loss per Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs_range, [a * 100 for a in history["train_acc"]], label="Train Acc", color="#4CAF50")
    axes[1].plot(epochs_range, [a * 100 for a in history["val_acc"]], label="Val Acc", color="#FF9800")
    axes[1].set_title("Accuracy per Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(epochs_range, history["lr"], color="#9C27B0")
    axes[2].set_title("Learning Rate Schedule")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Learning Rate")
    axes[2].set_yscale("log")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(
    y_true,
    y_pred,
    class_names,
    output_path: str | Path,
    out_labels=None,
) -> None:
    """Two-panel confusion matrix: raw counts and row-normalised proportions.

    Accepts either ``(y_true, y_pred)`` or a precomputed 2-D count matrix as the
    first argument, so it can render a matrix that has already been through
    ``compute_metrics``.
    """
    if isinstance(y_true, np.ndarray) and y_true.ndim == 2:
        cm = y_true
    else:
        cm = confusion_matrix(y_true, y_pred)
    cm = np.asarray(cm, dtype=float)
    labels = out_labels or class_names
    row_totals = cm.sum(axis=1)
    # Rows with no test support have no meaningful normalised value; NaN makes
    # seaborn render them blank instead of implying a perfect or total failure.
    with np.errstate(invalid="ignore", divide="ignore"):
        cm_norm = np.where(row_totals[:, None] > 0, cm / np.maximum(row_totals[:, None], 1), np.nan)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    sns.heatmap(cm, annot=True, fmt=".0f", cmap="Blues", xticklabels=labels,
                yticklabels=labels, ax=axes[0], square=True)
    axes[0].set_title("Confusion Matrix (counts)", fontweight="bold")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")

    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Greens", xticklabels=labels,
                yticklabels=labels, ax=axes[1], square=True, vmin=0, vmax=1)
    axes[1].set_title("Confusion Matrix (row-normalised)", fontweight="bold")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(df, output_path: str | Path, value_col: str = "macro_f1",
                          label: str = "Macro-F1", title: str | None = None) -> None:
    """Bar chart of a comparison metric with +/- std error bars when present."""
    model_col = "model"
    std_col = f"{value_col}_std"
    has_std = std_col in df.columns
    highlight = df[model_col].tolist()
    colors = [
        "#1565C0" if m in ("hybridseednet_v2",) else "#90CAF9" for m in highlight
    ]

    fig, ax = plt.subplots(figsize=(11, max(4, 0.5 * len(df))))
    values = df[value_col].to_numpy() * 100
    errors = df[std_col].to_numpy() * 100 if has_std else None

    bars = ax.barh(df[model_col], values, xerr=errors, color=colors, capsize=4)
    for i, (bar, val) in enumerate(zip(bars, values)):
        err = errors[i] if errors is not None else 0.0
        ax.text(val + err + 0.2, bar.get_y() + bar.get_height() / 2, f"{val:.2f}%",
                va="center", fontsize=9)

    ax.set_xlabel(f"{label} (%)")
    ax.set_title(title or f"Model comparison — {label}", fontweight="bold")
    lo = float(np.nanmin(values - (errors if errors is not None else 0)))
    ax.set_xlim(max(0, lo - 3), min(100, float(np.nanmax(values + (errors if errors is not None else 0)) + 4)))
    ax.grid(axis="x", alpha=0.3)
    if has_std:
        ax.set_xlabel(f"{label} (%) — bars show mean ± std over seeds", fontsize=10)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_ablation_results(df, output_path: str | Path, value_col: str = "macro_f1",
                          delta_col: str | None = "delta_vs_full_mean",
                          title: str = "Ablation — single-toggle variants of HybridSeedNet-v2") -> None:
    """Ablation chart: macro-F1 per variant plus the delta against the full model.

    The delta panel is the one that answers "does this component help", and it
    draws a zero line plus a shaded band of one std, so a variant whose bar sits
    inside the band is visibly not distinguishable from `full`.
    """
    variants = df["variant"].tolist()
    values = df[value_col].to_numpy() * 100
    stds = (df[f"{value_col}_std"].to_numpy() * 100) if f"{value_col}_std" in df.columns else None

    fig, axes = plt.subplots(1, 2, figsize=(16, max(4.5, 0.55 * len(df))))

    bars = axes[0].barh(variants, values, xerr=stds, capsize=4,
                       color=["#1565C0" if v == "full" else "#90CAF9" for v in variants])
    for bar, val in zip(bars, values):
        axes[0].text(val + 0.2, bar.get_y() + bar.get_height() / 2, f"{val:.2f}%",
                     va="center", fontsize=9)
    axes[0].set_xlabel("Macro-F1 (%)")
    axes[0].set_title("Ablation variants", fontweight="bold")
    axes[0].grid(axis="x", alpha=0.3)

    if delta_col and delta_col in df.columns:
        deltas = df[delta_col].to_numpy() * 100
        labels = [v for v, d in zip(variants, deltas) if not np.isnan(d) and v != "full"]
        plotted = [d for v, d in zip(variants, deltas) if not np.isnan(d) and v != "full"]
        colors = ["#C62828" if d < 0 else "#2E7D32" for d in plotted]
        axes[1].barh(labels, plotted, color=colors, capsize=4)
        axes[1].axvline(0, color="black", linewidth=1)
        if stds is not None:
            band = float(np.nanmean([s for s, v in zip(stds, variants) if v != "full"])) if len(variants) > 1 else 0.0
            if band > 0:
                axes[1].axvspan(-band, band, color="grey", alpha=0.2,
                                label=f"±1 std ({band:.2f} pp)")
                axes[1].legend(fontsize=8)
        axes[1].set_xlabel("Δ macro-F1 vs full (percentage points)")
        axes[1].set_title("Effect of removing each component", fontweight="bold")
        axes[1].grid(axis="x", alpha=0.3)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
