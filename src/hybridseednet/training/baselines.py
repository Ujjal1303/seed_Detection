"""Baseline comparison: train every registered baseline under the shared protocol.

What changed
------------
This script used to carry its **own** training settings — different epochs, no
class weighting, its own optimiser — so the baseline column of the results table
was produced under a different protocol from the HybridSeedNet column.  The
comparison was therefore not a comparison.  That is why EfficientNet-B0 appeared
to "beat" HybridSeedNet while being a 4.02M-parameter model against 3.22M, a
result that reversed under a fair protocol.

Now this module is a thin wrapper over
:func:`~hybridseednet.training.experiment.run_suite`, so every baseline and both
HybridSeedNet versions run identical code.  Use ``hsn-train --suite`` for the
same thing.

Run via:
    hsn-baselines --config configs/default.yaml
    hsn-baselines --config configs/default.yaml --seeds 42
"""
from __future__ import annotations

import argparse
from pathlib import Path

from hybridseednet.models.factory import BASELINE_NAMES, V1_NAME, V2_NAME
from hybridseednet.training.experiment import run_suite
from hybridseednet.training.train import _print_suite
from hybridseednet.utils.config import load_config


def run_baselines(cfg, seeds=None, include_hybridseednet: bool = True,
                  skip_existing: bool = True, resume: bool = True) -> dict:
    """Train all baselines (plus v1/v2 by default) and return the aggregate table."""
    models = list(BASELINE_NAMES)
    if include_hybridseednet:
        models = [V2_NAME, V1_NAME, *models]
    return run_suite(
        cfg,
        models,
        seeds=seeds,
        output_dir=Path(cfg.logging.output_dir),
        skip_existing=skip_existing,
        resume=resume,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train every baseline under the shared HybridSeedNet protocol"
    )
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument(
        "--baselines-only",
        action="store_true",
        help="Skip HybridSeedNet v1/v2 and train only the baseline architectures",
    )
    parser.add_argument(
        "--rerun",
        action="store_true",
        help="Retrain runs that already have a result JSON, discarding any "
        "per-epoch checkpoint instead of resuming from it",
    )
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    args = parser.parse_args()

    cfg = load_config(args.config, overrides=args.overrides)
    suite = run_baselines(
        cfg,
        seeds=args.seeds,
        include_hybridseednet=not args.baselines_only,
        skip_existing=not args.rerun,
        resume=not args.rerun,
    )
    _print_suite(suite, Path(cfg.logging.output_dir))


if __name__ == "__main__":
    main()
