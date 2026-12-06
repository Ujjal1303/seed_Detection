"""Ablation study: isolate the contribution of each HybridSeedNet-v2 component.

What changed
------------
The original study trained four hand-written variants with their own optimiser and
their own early-stopping rule, and reported **weighted** F1.  Its "full" variant
scored 94.67% while ``train.py``'s full model scored 95.86% — the two were not the
same experiment, so the ablation could not be used to justify a design choice.

This version turns each architectural claim into a **single-toggle** variant of
v2 and runs every variant through :func:`~hybridseednet.training.experiment.run_experiment`,
the same code path as the headline model.  Only one flag changes per run, so any
difference is attributable to that flag (modulo seed noise, which is why every
variant runs on all of ``training.seeds``).

The eight axes
--------------
=========================  ====================================================
``multi_tap``              shallow stride-16 tap in addition to the deep one
``texture_stream``         TexturePyramid second-order-statistics branch
``global_branch``          GlobalContextBranch image-level descriptor
``gated_fusion``           per-pixel gate vs plain sum
``cbam``                   channel + spatial attention on the fused map
``mish``                   Mish activation vs ReLU
``dual_head``              two summed classifier heads vs one
``label_smoothing``        0.1 label smoothing vs 0.0
=========================  ====================================================

``v1_equivalent`` is carried as an extra control: it strips every v2 addition at
once, so the gap between it and ``full`` bounds the total effect of the redesign.
It is not one of the eight axes and should not be read as one.

Run via:
    hsn-ablation --config configs/default.yaml
    hsn-ablation --config configs/default.yaml --seeds 42

Interrupted runs resume: each variant has its own per-epoch checkpoint window,
so re-running the command continues every unfinished variant where it stopped.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from hybridseednet.training.experiment import run_experiment
from hybridseednet.training.reporting import write_ablation_report
from hybridseednet.utils.config import Config, apply_overrides, load_config

# name -> overrides applied on top of the default v2 config
ABLATION_VARIANTS: dict[str, dict] = {
    "full": {},
    "no_multi_tap": {"model.v2.use_multi_tap": False},
    "no_texture_stream": {"model.v2.use_texture_stream": False},
    "no_global_branch": {"model.v2.use_global_branch": False},
    "no_gated_fusion": {"model.v2.use_gated_fusion": False},
    "no_cbam": {"model.v2.use_cbam": False},
    "no_mish": {"model.v2.use_mish": False},
    "no_dual_head": {"model.v2.use_dual_head": False},
    "no_label_smoothing": {"model.label_smoothing": 0.0},
    # Extra control, not one of the eight axes: MobileNetV2 + a plain MLP head.
    "v1_equivalent": {
        "model.v2.use_multi_tap": False,
        "model.v2.use_texture_stream": False,
        "model.v2.use_global_branch": False,
        "model.v2.use_gated_fusion": False,
        "model.v2.use_cbam": False,
        "model.v2.use_mish": False,
        "model.v2.use_dual_head": False,
        "model.label_smoothing": 0.0,
    },
}


def _apply(cfg_raw: dict, overrides: dict) -> Config:
    """Derive one variant config; kept as a thin alias so the loop reads clearly."""
    return apply_overrides(cfg_raw, overrides)


def run_ablation(cfg, seeds: list[int] | None = None, skip_existing: bool = True,
                 resume: bool = True) -> dict:
    """Train every single-toggle variant, skipping and resuming like a suite run."""
    seeds = list(seeds or cfg.training.seeds)
    cfg_raw = copy.deepcopy(dict(cfg))
    output_dir = Path(cfg.logging.output_dir)
    run_dir = output_dir / "runs" / "ablation"
    run_dir.mkdir(parents=True, exist_ok=True)

    full_macro_f1: dict[int, float] = {}

    for name, overrides in ABLATION_VARIANTS.items():
        variant_cfg = _apply(cfg_raw, overrides)
        variant_cfg.model.name = "hybridseednet_v2"

        for seed in seeds:
            path = run_dir / f"{name}_seed{seed}.json"
            if skip_existing and path.exists():
                tqdm.write(f"skip {name} seed={seed}")
                continue
            tqdm.write(f"=== ablation variant '{name}' (seed {seed}) ===")
            result = run_experiment(
                variant_cfg,
                "hybridseednet_v2",
                seed,
                output_dir=output_dir,
                save_checkpoint=False,
                run_tag=f"ablation_{name}_seed{seed}",
                resume=resume,
            )
            if name == "full":
                full_macro_f1[seed] = result["metrics"]["macro_f1"]
            payload = {
                "variant": name,
                "overrides": overrides,
                "seed": seed,
                "accuracy": result["metrics"]["accuracy"],
                "macro_f1": result["metrics"]["macro_f1"],
                "macro_recall": result["metrics"]["macro_recall"],
                "params_m": result["params_m"],
            }
            path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    summary = summarise(run_dir, seeds, full_macro_f1)
    (output_dir / "ablation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    try:
        write_ablation_report(summary, output_dir)
    except Exception as exc:  # pragma: no cover - never lose results to a plot failure
        tqdm.write(f"warning: ablation report generation failed ({exc})")
    _print_table(summary)
    return summary


def summarise(run_dir: Path, seeds: list[int], full_macro_f1: dict[int, float]) -> dict:
    """Mean/std per variant plus the per-seed delta against the full model."""
    rows = []
    for name in ABLATION_VARIANTS:
        per_seed = []
        for seed in seeds:
            path = run_dir / f"{name}_seed{seed}.json"
            if not path.exists():
                continue
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["delta_vs_full"] = (
                payload["macro_f1"] - full_macro_f1[seed] if seed in full_macro_f1 else None
            )
            per_seed.append(payload)
        if not per_seed:
            continue
        f1 = np.array([p["macro_f1"] for p in per_seed])
        acc = np.array([p["accuracy"] for p in per_seed])
        deltas = [p["delta_vs_full"] for p in per_seed if p["delta_vs_full"] is not None]
        rows.append(
            {
                "variant": name,
                "n_seeds": len(per_seed),
                "macro_f1_mean": float(f1.mean()),
                "macro_f1_std": float(f1.std(ddof=1)) if f1.size > 1 else 0.0,
                "accuracy_mean": float(acc.mean()),
                "accuracy_std": float(acc.std(ddof=1)) if acc.size > 1 else 0.0,
                "delta_vs_full_mean": float(np.mean(deltas)) if deltas else None,
                "params_m": float(np.mean([p["params_m"] for p in per_seed])),
            }
        )
    return {"seeds": seeds, "variants": rows}


def _print_table(summary: dict) -> None:
    header = (
        f"{'variant':<24}{'macro-F1':>18}{'delta vs full':>16}{'accuracy':>16}"
        f"{'params(M)':>11}{'seeds':>7}"
    )
    print("\n" + "=" * len(header))
    print("Ablation — each variant differs from `full` by exactly one flag")
    print("=" * len(header))
    print(header)
    print("-" * len(header))
    for row in summary["variants"]:
        delta = row["delta_vs_full_mean"]
        delta_text = f"{delta*100:+.2f} pp" if delta is not None else "-"
        print(
            f"{row['variant']:<24}"
            f"{row['macro_f1_mean']*100:>11.2f}±{row['macro_f1_std']*100:.2f}"
            f"{delta_text:>16}"
            f"{row['accuracy_mean']*100:>9.2f}±{row['accuracy_std']*100:.2f}"
            f"{row['params_m']:>11.3f}"
            f"{row['n_seeds']:>7}"
        )
    print(
        "\nA delta smaller than roughly one std is not evidence that the removed "
        "component helps."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the HybridSeedNet-v2 single-toggle ablation study"
    )
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--rerun", action="store_true",
                        help="Retrain variants that already have a result JSON, "
                             "discarding any per-epoch checkpoint")
    parser.add_argument(
        "--set", dest="overrides", action="append", default=[]
    )
    args = parser.parse_args()

    cfg = load_config(args.config, overrides=args.overrides)
    run_ablation(cfg, seeds=args.seeds, skip_existing=not args.rerun)


if __name__ == "__main__":
    main()
