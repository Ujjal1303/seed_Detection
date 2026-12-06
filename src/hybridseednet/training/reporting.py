"""Turn run JSON into the artefacts a reader actually wants: CSV, Markdown, plots.

The per-run JSON files are the source of truth.  Everything here is derived from
them, so a report can be regenerated at any time without retraining, and a
half-finished suite still produces whatever tables its completed runs support.

Tables report **macro-F1 first**.  On an 8-class problem with 127-701 images per
class, accuracy and weighted-F1 are both dominated by the three largest classes
and can stay high while a rare class is never predicted correctly.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from hybridseednet.training.plots import (
    plot_ablation_results,
    plot_confusion_matrix,
    plot_model_comparison,
)

#: ``aggregate_runs`` reports a model as the *mean* over seeds under the bare
#: metric name (``macro_f1``) with the spread under ``<metric>_std``. The columns
#: below mirror that convention; the ``_mean`` form would silently produce an
#: all-empty table.
SUITE_COLUMNS = [
    "model",
    "params_m",
    "n_runs",
    "accuracy",
    "accuracy_std",
    "macro_f1",
    "macro_f1_std",
    "macro_recall",
    "macro_recall_std",
    "macro_precision",
    "macro_precision_std",
    "balanced_accuracy",
    "balanced_accuracy_std",
    "weighted_f1",
    "weighted_f1_std",
]

ABLATION_COLUMNS = [
    "variant",
    "n_seeds",
    "macro_f1_mean",
    "macro_f1_std",
    "accuracy_mean",
    "accuracy_std",
    "delta_vs_full_mean",
    "params_m",
]


def _pct(value, digits: int = 2) -> str:
    return "-" if value is None or pd.isna(value) else f"{value * 100:.{digits}f}"


def _pm(mean, std, digits: int = 2) -> str:
    if mean is None or pd.isna(mean):
        return "-"
    if std is None or pd.isna(std):
        return _pct(mean, digits)
    return f"{mean * 100:.{digits}f} ± {std * 100:.{digits}f}"


def suite_dataframe(suite: dict) -> pd.DataFrame:
    df = pd.DataFrame(suite["results"])
    for col in SUITE_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA
    df = df[SUITE_COLUMNS]
    return df.sort_values("macro_f1", ascending=False, na_position="last").reset_index(drop=True)


def write_suite_report(suite: dict, output_dir: str | Path) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = suite_dataframe(suite)

    csv_path = output_dir / "suite_results.csv"
    df.to_csv(csv_path, index=False)

    lines = [
        "# Model comparison",
        "",
        f"{suite['n_runs']} runs — models {len(suite['models'])}, seeds {suite['seeds']}.",
        "",
        "All rows share one protocol: same grouped split, same augmentation, same",
        "optimiser/schedule, same checkpoint selection on validation macro-F1, same",
        "metric code. Only the architecture changes.",
        "",
        "| model | params (M) | runs | accuracy % | macro-F1 % | macro-recall % | macro-prec % | bal-acc % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"| {r['model']} | {r['params_m']:.3f} | {int(r['n_runs'])} | "
            f"{_pm(r['accuracy'], r['accuracy_std'])} | "
            f"{_pm(r['macro_f1'], r['macro_f1_std'])} | "
            f"{_pm(r['macro_recall'], r['macro_recall_std'])} | "
            f"{_pm(r['macro_precision'], r['macro_precision_std'])} | "
            f"{_pm(r['balanced_accuracy'], r['balanced_accuracy_std'])} |"
        )
    lines += [
        "",
        "Values are mean ± std over seeds. A gap smaller than roughly one std is not",
        "evidence that the better-ranked model is actually better on a test split of",
        "this size; read the per-seed rows in `runs/` before claiming a winner.",
        "",
    ]

    md_path = output_dir / "suite_results.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")

    try:
        plot_model_comparison(
            df, output_dir / "model_comparison.png", value_col="macro_f1", label="Macro-F1"
        )
        plot_model_comparison(
            df, output_dir / "model_comparison_accuracy.png",
            value_col="accuracy", label="Accuracy",
            title="Model comparison — accuracy (secondary metric)",
        )
    except Exception as exc:  # pragma: no cover - plotting must never lose results
        print(f"warning: could not render comparison plots ({exc})")

    return csv_path


def write_per_class_report(runs: list[dict], output_dir: str | Path, prefix: str = "") -> Path:
    """Long-format per-class table across every run supplied."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for run in runs:
        model = run.get("model", "?")
        seed = run.get("seed", "?")
        for cls, stats in run.get("metrics", {}).get("per_class", {}).items():
            rows.append(
                {
                    "model": model,
                    "seed": seed,
                    "class": cls,
                    "precision": stats["precision"],
                    "recall": stats["recall"],
                    "f1": stats["f1"],
                    "support": stats["support"],
                }
            )
    df = pd.DataFrame(rows)
    path = output_dir / f"per_class_results{prefix}.csv"
    df.to_csv(path, index=False)

    if not df.empty:
        pivots = []
        for metric in ("precision", "recall", "f1"):
            table = df.pivot_table(
                index="class", columns="model", values=metric, aggfunc="mean"
            )
            table.columns = [f"{c} {metric}" for c in table.columns]
            pivots.append(table)
        merged = pd.concat(pivots, axis=1)
        merged.round(4).to_csv(output_dir / f"per_class_summary{prefix}.csv")

    return path


def write_confusion_matrices(runs: list[dict], output_dir: str | Path) -> list[Path]:
    """One row-normalised confusion matrix per run, plus a mean matrix per model."""
    output_dir = Path(output_dir)
    cm_dir = output_dir / "confusion_matrices"
    cm_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    by_model: dict[str, list[np.ndarray]] = {}
    class_names: list[str] | None = None

    for run in runs:
        cm = run.get("metrics", {}).get("confusion_matrix")
        if not cm:
            continue
        import numpy as np

        arr = np.asarray(cm, dtype=float)
        by_model.setdefault(run["model"], []).append(arr)
        class_names = list(run["metrics"]["per_class"].keys()) or class_names
        path = cm_dir / f"{run['model']}_seed{run['seed']}.png"
        try:
            plot_confusion_matrix(arr, None, class_names, path, out_labels=class_names)
            written.append(path)
        except Exception as exc:  # pragma: no cover
            print(f"warning: confusion matrix for {run['model']} failed ({exc})")

    for model, matrices in by_model.items():
        if len(matrices) < 2:
            continue
        import numpy as np

        mean_cm = np.mean(np.stack(matrices, axis=0), axis=0)
        path = cm_dir / f"{model}_mean.png"
        try:
            plot_confusion_matrix(mean_cm, None, class_names, path, out_labels=class_names)
            written.append(path)
        except Exception as exc:  # pragma: no cover
            print(f"warning: mean confusion matrix for {model} failed ({exc})")

    return written


def write_ablation_report(summary: dict, output_dir: str | Path) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(summary["variants"])
    for col in ABLATION_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA
    df = df[ABLATION_COLUMNS].sort_values("macro_f1_mean", ascending=False, na_position="last")

    csv_path = output_dir / "ablation_results.csv"
    df.to_csv(csv_path, index=False)

    lines = [
        "# Ablation — HybridSeedNet-v2 single-toggle variants",
        "",
        f"Seeds: {summary['seeds']}. Every variant differs from `full` by exactly one",
        "flag and runs through the same protocol as the headline model, so the delta",
        "column is the only number that isolates a component's contribution.",
        "",
        "| variant | params (M) | seeds | macro-F1 % | Δ vs full (pp) | accuracy % |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for _, r in df.iterrows():
        delta = r["delta_vs_full_mean"]
        delta_text = "-" if delta is None or pd.isna(delta) else f"{delta * 100:+.2f}"
        lines.append(
            f"| {r['variant']} | {float(r['params_m']):.3f} | {int(r['n_seeds'])} | "
            f"{_pm(r['macro_f1_mean'], r['macro_f1_std'])} | {delta_text} | "
            f"{_pm(r['accuracy_mean'], r['accuracy_std'])} |"
        )
    lines += [
        "",
        "A negative Δ means removing the component *helped*, i.e. the component is not",
        "earning its parameters. A Δ inside ±1 std is not evidence either way. Only the",
        "first row of each block is a single-toggle comparison; `v1_equivalent` is a",
        "multi-toggle control and bounds the total effect of the redesign.",
        "",
    ]
    md_path = output_dir / "ablation_results.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")

    try:
        plot_ablation_results(df, output_dir / "ablation_study.png")
    except Exception as exc:  # pragma: no cover
        print(f"warning: could not render ablation plot ({exc})")

    return csv_path


def load_run_jsons(run_dir: str | Path, pattern: str = "*.json") -> list[dict]:
    run_dir = Path(run_dir)
    runs = []
    for path in sorted(run_dir.glob(pattern)):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and "metrics" in payload:
            runs.append(payload)
    return runs
