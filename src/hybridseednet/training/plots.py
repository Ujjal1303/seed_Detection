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


def plot_confusion_matrix(y_true, y_pred, class_names, output_path: str | Path) -> None:
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1)[:, np.newaxis]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names,
                yticklabels=class_names, ax=axes[0])
    axes[0].set_title("Confusion Matrix (Counts)", fontweight="bold")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")

    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Greens", xticklabels=class_names,
                yticklabels=class_names, ax=axes[1])
    axes[1].set_title("Confusion Matrix (Normalized)", fontweight="bold")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(df, output_path: str | Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("HybridSeedNet vs Baseline Models", fontsize=14, fontweight="bold")

    colors = ["#90CAF9"] * (len(df) - 1) + ["#1565C0"]

    bars = axes[0].barh(df["model"], df["accuracy"], color=colors)
    axes[0].set_xlabel("Accuracy (%)")
    axes[0].set_title("Test Accuracy Comparison")
    axes[0].set_xlim(70, 100)
    for bar, val in zip(bars, df["accuracy"]):
        axes[0].text(val + 0.2, bar.get_y() + bar.get_height() / 2, f"{val:.2f}%", va="center", fontsize=9)
    axes[0].grid(axis="x", alpha=0.3)

    bars2 = axes[1].barh(df["model"], df["f1"], color=colors)
    axes[1].set_xlabel("F1-Score (%)")
    axes[1].set_title("Weighted F1-Score Comparison")
    axes[1].set_xlim(70, 100)
    for bar, val in zip(bars2, df["f1"]):
        axes[1].text(val + 0.2, bar.get_y() + bar.get_height() / 2, f"{val:.2f}%", va="center", fontsize=9)
    axes[1].grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_ablation_results(df, output_path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(df))
    width = 0.35

    bars1 = ax.bar(x - width / 2, df["accuracy"], width, label="Accuracy", color="#42A5F5")
    bars2 = ax.bar(x + width / 2, df["f1"], width, label="F1-Score", color="#66BB6A")

    ax.set_xticks(x)
    ax.set_xticklabels(df["model"], rotation=15, ha="right", fontsize=9)
    ax.set_ylim(70, 100)
    ax.set_ylabel("Score (%)")
    ax.set_title("Ablation Study — Effect of CBAM and Mish", fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                 f"{bar.get_height():.1f}%", ha="center", va="bottom", fontsize=8)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                 f"{bar.get_height():.1f}%", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
