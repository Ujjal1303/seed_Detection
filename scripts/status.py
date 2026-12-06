"""Read-only progress report for the 9 models x 3 seeds grid (step 4).

Answers the four questions the batch scripts care about, without touching
anything: how much is trained, how much is evaluated, what is safe to resume,
and how long is left. The model list and seeds are read from the project's own
registry and config rather than restated here, so this report can never drift
from what step 1 actually runs.

Usage:  python scripts/status.py [output_dir]
"""
from __future__ import annotations

import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

from hybridseednet.models.factory import MODEL_NAMES
from hybridseednet.utils.config import load_config


def _processes(fragment: str) -> list[int]:
    """Pids of running python processes whose command line mentions `fragment`."""
    cmd = (
        "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
        f"Where-Object CommandLine -match '{fragment}' | "
        "ForEach-Object ProcessId"
    )
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command", cmd],
            capture_output=True, text=True, timeout=30,
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [int(p) for p in out.split() if p.strip().isdigit()]


def _load(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("outputs/clean_split_v2")
    cfg = load_config("configs/default.yaml")
    seeds = [int(s) for s in cfg.training.seeds]
    tags = [f"{m}_seed{s}" for m in MODEL_NAMES for s in seeds]
    total = len(tags)

    print(f"== pipeline status ==  {root}")
    print(f"   {len(MODEL_NAMES)} models x seeds {seeds} = {total} runs expected\n")

    trained: list[tuple[str, dict]] = []
    evaluated: list[str] = []
    pending_eval: list[str] = []
    pending_train: list[str] = []
    half_done: list[tuple[str, float]] = []
    seconds: list[float] = []

    for tag in tags:
        run_path = root / "runs" / f"{tag}.json"
        has_run = run_path.exists()
        if has_run:
            data = _load(run_path)
            trained.append((tag, data))
            seconds.append(float(data.get("train_seconds") or 0.0))
        else:
            pending_train.append(tag)
            window = list((root / "checkpoints" / tag / "epoch").glob("*.pth"))
            if window:
                half_done.append((tag, max(w.stat().st_mtime for w in window)))

        if (root / f"eval_{tag}.json").exists():
            evaluated.append(tag)
        elif has_run:
            pending_eval.append(tag)

    print(f"training   {len(trained):>2}/{total} done   ({len(pending_train)} to go)")
    print(f"evaluation {len(evaluated):>2}/{total} done   ({total - len(evaluated)} to go)")

    trainer = _processes("hybridseednet.training.train")
    evaluator = _processes("hybridseednet.training.evaluate")
    print("trainer    " + (f"RUNNING, pid {', '.join(map(str, trainer))}" if trainer else "not running"))
    print("evaluator  " + (f"RUNNING, pid {', '.join(map(str, evaluator))}" if evaluator else "not running"))

    if half_done:
        print("\ninterrupted - safe to resume, newest epoch checkpoint kept:")
        for tag, mtime in half_done:
            when = dt.datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M:%S")
            print(f"  {tag:<34} last saved {when}")

    if trained:
        print("\ncompleted runs:")
        print(f"  {'tag':<34}{'acc':>8}{'macroF1':>9}{'best_ep':>8}{'train_s':>9}")
        for tag, data in trained:
            m = data.get("metrics") or {}
            print(
                f"  {tag:<34}{m.get('accuracy', 0) * 100:>7.2f}%"
                f"{m.get('macro_f1', 0) * 100:>8.2f}%"
                f"{data.get('best_epoch', 0):>8}"
                f"{data.get('train_seconds', 0):>9.0f}"
            )

    if pending_eval:
        print(f"\ntrained, not yet evaluated ({len(pending_eval)}): " + ", ".join(pending_eval))
    if pending_train:
        print(f"\nnot yet trained ({len(pending_train)}): " + ", ".join(pending_train))

    if pending_train and seconds:
        mean = sum(seconds) / len(seconds)
        left = len(pending_train)
        print(
            f"\nETA: mean {mean:.0f}s/run x {left} remaining = "
            f"{mean * left / 3600:.1f} h of training (steps 2-3 add ~1 min/run)"
        )

    if pending_train:
        nxt = "next: click 1_train.bat"
    elif pending_eval:
        nxt = "next: click 2_evaluate.bat (all training finished)"
    elif len(evaluated) < total:
        nxt = "next: click 2_evaluate.bat"
    else:
        nxt = f"next: click 3_verify.bat - all {total} runs are trained and evaluated"
    print("\n" + nxt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
