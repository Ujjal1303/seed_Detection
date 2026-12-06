"""Compare each run's in-training metrics with what hsn-evaluate recomputed
from its saved best.pth.

Any non-zero delta is a bug in one of the two paths: the run JSON's numbers
come from the training process holding the model in memory, the eval JSON's
from loading the weights cold out of best.pth. The paper cites the first; a
reader reproducing it gets the second, so they must agree bit for bit.

Usage:  python scripts/compare_eval.py [output_dir]
Exit code: 0 = all agree, 1 = at least one mismatch.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

KEYS = [
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "macro_precision",
    "macro_recall",
    "weighted_f1",
    "weighted_precision",
    "weighted_recall",
    "roc_auc_macro",
]


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("outputs/clean_split_v2")
    runs = sorted(root.glob("runs/*.json"))
    if not runs:
        print(f"no runs found in {root}/runs - nothing to compare yet")
        return 0

    checked = mismatched = 0
    for run_path in runs:
        tag = run_path.stem
        eval_path = root / f"eval_{tag}.json"
        if not eval_path.exists():
            print(f"{tag:<34} not evaluated yet")
            continue

        checked += 1
        run = json.loads(run_path.read_text(encoding="utf-8"))["metrics"]
        ev = json.loads(eval_path.read_text(encoding="utf-8"))

        deltas = {}
        for key in KEYS:
            a, b = run.get(key), ev.get(key)
            if a is None or b is None:
                continue
            if abs(a - b) > 1e-9:
                deltas[key] = b - a
        same_cm = run.get("confusion_matrix") == ev.get("confusion_matrix")
        same_pc = run.get("per_class") == ev.get("per_class")

        if deltas or not same_cm or not same_pc:
            mismatched += 1
            print(f"{tag:<34} MISMATCH  cm={same_cm} per_class={same_pc} deltas={deltas}")
        else:
            print(
                f"{tag:<34} OK        acc={run['accuracy']:.4f}"
                f"  macroF1={run['macro_f1']:.4f}  cm+per_class identical"
            )

    print(f"\ncompared {checked} run(s), {mismatched} mismatch(es)")
    if checked < len(runs):
        print(f"{len(runs) - checked} run(s) still awaiting evaluation (step 2)")
    return 1 if mismatched else 0


if __name__ == "__main__":
    sys.exit(main())
