"""Train HybridSeedNet v2 (or any registered model) with the shared protocol.

Run via:
    hsn-train --config configs/default.yaml
    hsn-train --config configs/default.yaml --model hybridseednet_v1
    hsn-train --config configs/default.yaml --model efficientnet_b0 --seeds 42 1337 2024
    hsn-train --config configs/default.yaml --suite

``--suite`` runs the whole model comparison and writes the aggregate table.
Without it, a single (model, seed) run is performed and written to
``outputs/runs/<model>_seed<seed>.json``.

Re-issuing the same command is safe and is how you continue after a crash: a
run with no result JSON resumes from its latest per-epoch checkpoint, a run
with one is skipped. ``--rerun`` overrides both and starts from scratch.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from tqdm import tqdm

from hybridseednet.models.factory import MODEL_NAMES
from hybridseednet.training.experiment import run_experiment, run_suite
from hybridseednet.utils.config import load_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a HybridSeedNet variant or any registered baseline"
    )
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=f"Model to train. Default: model.name from config. One of {MODEL_NAMES}",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Seeds to run. Default: training.seeds from config.",
    )
    parser.add_argument(
        "--suite",
        action="store_true",
        help="Train every model in --models and write the aggregate comparison table",
    )
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        default=None,
        help="Models to include in a --suite run. Default: hybridseednet_v2 plus all baselines.",
    )
    parser.add_argument(
        "--rerun",
        action="store_true",
        help="Retrain even if a result JSON already exists (default is to reuse it). "
        "Also discards any per-epoch checkpoint instead of resuming from it.",
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        help="Override config value: key.path=value (repeatable)",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    cfg = load_config(args.config, overrides=args.overrides)
    model_name = args.model or cfg.model.name
    output_dir = Path(cfg.logging.output_dir)

    if args.suite:
        models = args.models or ["hybridseednet_v2", *MODEL_NAMES[2:]]
        suite = run_suite(
            cfg,
            models,
            seeds=args.seeds,
            output_dir=output_dir,
            skip_existing=not args.rerun,
            resume=not args.rerun,
        )
        _print_suite(suite, output_dir)
        return

    seeds = args.seeds or [cfg.seed]
    for seed in seeds:
        path = output_dir / "runs" / f"{model_name}_seed{seed}.json"
        if path.exists() and not args.rerun:
            tqdm.write(f"skip: {path} already exists (pass --rerun to retrain)")
            continue
        run_experiment(cfg, model_name, seed, output_dir=output_dir, resume=not args.rerun)


def _print_suite(suite: dict, output_dir: Path) -> None:
    rows = suite["results"]
    header = (
        f"{'model':<24}{'acc':>16}{'macro-F1':>18}{'macro-R':>16}{'params(M)':>11}{'runs':>6}"
    )
    print("\n" + "=" * len(header))
    print(f"Model comparison — {suite['n_runs']} runs, seeds {suite['seeds']}")
    print("=" * len(header))
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['model']:<24}"
            f"{row['accuracy']*100:>9.2f}±{row['accuracy_std']*100:.2f}"
            f"{row['macro_f1']*100:>11.2f}±{row['macro_f1_std']*100:.2f}"
            f"{row['macro_recall']*100:>9.2f}±{row['macro_recall_std']*100:.2f}"
            f"{row['params_m']:>11.3f}"
            f"{row['n_runs']:>6}"
        )
    path = output_dir / "suite_results.json"
    print(f"\nFull results (per-run metrics, per-class tables, CIs): {path}")
    print(
        "Note: differences smaller than roughly one std are not meaningful on a "
        f"{rows[0]['n_runs']}-seed test split of this size."
    )


if __name__ == "__main__":
    main()
