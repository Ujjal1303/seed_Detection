"""Evaluation metrics shared by every model, so scores are directly comparable.

What was wrong with the original metrics
----------------------------------------
``training/evaluate.py`` reported only **weighted**-average precision/recall/F1.
On an imbalanced 8-class problem that is dominated by the large classes, so a
model that completely failed on a rare class still scored well.  The published
comparison table was built on exactly those numbers, which is a large part of why
the baseline ranking was not trustworthy.

This module computes, once, for every evaluation:

* accuracy, plus **macro**- and **weighted**-averaged precision/recall/F1;
* a full per-class table including support and the one-vs-rest scores, so a
  single failing class is visible rather than averaged away;
* bootstrap confidence intervals, because a 421-image test set means a
  difference of one or two percent is not a difference at all;
* the confusion matrix in raw counts.

``average="macro"`` is the headline.  Macro-F1 weights every class equally, which
is the honest default when the class sizes range from 72 to 664.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

BOOTSTRAP_ITERATIONS = 2000
BOOTSTRAP_SEED = 12345


def _safe_ratio(numerator: float, denominator: float) -> float:
    return float(numerator) / float(denominator) if denominator else float("nan")


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str] | None = None,
    y_score: np.ndarray | None = None,
    bootstrap_iterations: int = BOOTSTRAP_ITERATIONS,
    bootstrap_seed: int = BOOTSTRAP_SEED,
) -> dict:
    """Full metric bundle for one (y_true, y_pred) pair.

    ``y_score`` is optional and only used for ROC-AUC; macro AUC needs probabilities
    for every class, so it is skipped when they are unavailable.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"y_true {y_true.shape} and y_pred {y_pred.shape} must have the same shape"
        )
    if y_true.size == 0:
        raise ValueError("cannot compute metrics on an empty test set")

    labels = list(range(len(class_names))) if class_names else sorted(set(y_true.tolist()))
    names = list(class_names) if class_names else [str(i) for i in labels]

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )

    metrics: dict = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": _safe_ratio(precision.sum(), len(labels)),
        "macro_recall": _safe_ratio(recall.sum(), len(labels)),
        "macro_f1": _safe_ratio(f1.sum(), len(labels)),
        "weighted_precision": float(np.average(precision, weights=support))
        if support.sum()
        else float("nan"),
        "weighted_recall": float(np.average(recall, weights=support))
        if support.sum()
        else float("nan"),
        "weighted_f1": float(np.average(f1, weights=support)) if support.sum() else float("nan"),
        "n_samples": int(y_true.size),
        "n_classes": len(labels),
        "per_class": {
            name: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, name in enumerate(names)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }

    # Classes with no test images make macro-F1 meaningless, so say so loudly in
    # the payload rather than letting a nan slip into a results table.
    absent = [names[i] for i, s in enumerate(support) if s == 0]
    if absent:
        metrics["absent_from_test"] = absent
        metrics["macro_f1_caveat"] = (
            f"{len(absent)} class(es) have zero test support ({', '.join(absent)}); "
            "macro averages are computed over all classes and are not meaningful."
        )

    if y_score is not None:
        metrics.update(_roc_metrics(y_true, y_score, labels, names))

    if bootstrap_iterations and y_true.size > 1:
        metrics["bootstrap_ci"] = bootstrap_confidence_intervals(
            y_true,
            y_pred,
            labels=labels,
            iterations=bootstrap_iterations,
            seed=bootstrap_seed,
        )
    return metrics


def _roc_metrics(y_true, y_score, labels, names) -> dict:
    from sklearn.metrics import roc_auc_score

    out: dict = {}
    try:
        if len(labels) == 2:
            out["roc_auc"] = float(roc_auc_score((y_true == labels[1]).astype(int), y_score[:, 1]))
        else:
            present = [i for i in labels if np.isin(y_true, i).any()]
            probs = y_score[:, present]
            if len(present) > 1:
                out["roc_auc_macro"] = float(
                    roc_auc_score(
                        y_true,
                        probs,
                        labels=present,
                        multi_class="ovr",
                        average="macro",
                    )
                )
    except ValueError as exc:
        # A class absent from y_true makes ROC-AUC undefined; record why.
        out["roc_auc_error"] = str(exc)
    return out


def bootstrap_confidence_intervals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[int],
    iterations: int = BOOTSTRAP_ITERATIONS,
    seed: int = BOOTSTRAP_SEED,
    alpha: float = 0.05,
) -> dict:
    """Percentile bootstrap CIs for accuracy, macro-F1 and macro-recall.

    Resampling is **stratified within each class**. A plain bootstrap will
    sometimes draw a resample with no examples of a rare class, which makes
    macro-F1 undefined for that draw; on a 421-image test set that happens often
    enough to matter. Stratifying keeps every class present in every resample.

    Trade-off, stated plainly: because every class is guaranteed present, the
    resulting macro-F1 interval is **narrower** than an unstratified bootstrap
    would give. It is the right interval for "how much would macro-F1 move if I
    resampled this test set", but it does not capture uncertainty about whether
    the *test split itself* is representative.
    """
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    by_class = {c: np.flatnonzero(y_true == c) for c in labels}
    stats: dict[str, list[float]] = {"accuracy": [], "macro_f1": [], "macro_recall": []}
    for _ in range(max(0, iterations)):
        picks = [rng.choice(idx, size=idx.size, replace=True) for idx in by_class.values()]
        idx = np.concatenate(picks)
        bt, bp = y_true[idx], y_pred[idx]
        _, recall, f1, _ = precision_recall_fscore_support(
            bt, bp, labels=labels, zero_division=0
        )
        stats["accuracy"].append(float(accuracy_score(bt, bp)))
        stats["macro_f1"].append(float(f1.mean()))
        stats["macro_recall"].append(float(recall.mean()))

    lo_q = 100 * alpha / 2
    hi_q = 100 * (1 - alpha / 2)
    out = {}
    for key, values in stats.items():
        arr = np.asarray(values)
        out[key] = {
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
            "ci_low": float(np.percentile(arr, lo_q)),
            "ci_high": float(np.percentile(arr, hi_q)),
        }
    return out


def format_comparison_table(rows: list[dict], metric: str = "macro_f1") -> str:
    """Render a sorted comparison table with confidence intervals when present."""
    header = f"{'model':<26}{'acc':>8}{'macro-F1':>11}{'macro-R':>9}{'params(M)':>11}{'CI95':>18}"
    lines = [header, "-" * len(header)]
    for row in sorted(rows, key=lambda r: r.get(metric, float("nan")), reverse=True):
        ci = row.get("bootstrap_ci", {}).get(metric)
        ci_text = (
            f"[{ci['ci_low']*100:.1f}, {ci['ci_high']*100:.1f}]" if ci else "-"
        )
        lines.append(
            f"{row['model']:<26}"
            f"{row.get('accuracy', float('nan'))*100:>7.2f}%"
            f"{row.get('macro_f1', float('nan'))*100:>10.2f}%"
            f"{row.get('macro_recall', float('nan'))*100:>8.2f}%"
            f"{row.get('params_m', float('nan')):>11.3f}"
            f"{ci_text:>18}"
        )
    return "\n".join(lines)
