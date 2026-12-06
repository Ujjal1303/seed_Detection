"""The one training/evaluation protocol every model goes through.

Why this module exists
----------------------
The project previously had three training scripts — ``train.py``,
``baselines.py`` and ``ablation.py`` — that shared an engine but not a protocol:

* ``train.py`` selected its checkpoint on **validation loss** and trained the
  HybridSeedNet for 30 epochs with class-weighted loss;
* ``baselines.py`` used different epochs, no class weighting, and its own
  optimiser settings;
* ``ablation.py`` rebuilt the model per variant with settings that matched
  neither of the above.

The consequence is visible in the historical results: the v1 "full model" scored
95.86% while the same code path's "full variant" in the ablation scored 94.67%.
Those two numbers were never comparable, so neither could support a claim about
which architectural component matters.

Everything now runs through :func:`run_experiment`.  A run is fully described by
a config, a model name and a seed, and nothing else is allowed to differ between
models.  :func:`run_suite` repeats that over seeds and aggregates mean +/- std.

Statistical note
----------------
With a 421-image test split, one image is 0.24% accuracy, so single-seed
differences of one or two points are noise. That is why ``training.seeds`` holds
three seeds and why the aggregate reports std, not just a mean.
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from hybridseednet.data.datasets import (
    build_dataloaders,
    build_datasets,
    compute_class_weights,
)
from hybridseednet.models.factory import build_model, count_parameters, unfreeze_all
from hybridseednet.training.checkpointing import (
    EPOCH_CKPT_VERSION,
    capture_rng_state,
    clear_epoch_checkpoints,
    epoch_checkpoint_settings,
    load_latest_epoch_checkpoint,
    protocol_fingerprint,
    restore_rng_state,
    save_epoch_checkpoint,
)
from hybridseednet.training.engine import (
    PRECISION_DTYPES,
    evaluate_full,
    get_predictions,
    train_one_epoch,
)
from hybridseednet.training.metrics import compute_metrics
from hybridseednet.training.reporting import (
    write_confusion_matrices,
    write_per_class_report,
    write_suite_report,
)
from hybridseednet.utils.config import Config
from hybridseednet.utils.seed import get_device, set_seed

#: Metric the best checkpoint is selected on. Named because it is a protocol
#: decision, not an implementation detail: the historical runs selected on
#: validation loss, which on an imbalanced 8-class problem rewards confidently
#: ignoring the rare classes.
SELECTION_METRIC = "macro_f1"


def apply_matmul_precision(cfg) -> str:
    """Set the process-global fp32 matmul precision from ``cfg``; return it.

    Shared by training and evaluation: ``evaluate.py`` calls it so that a
    metric recomputed from ``best.pth`` runs on the same kernels the run JSON's
    metric ran on. TF32 and IEEE fp32 disagree in the last bits, which on a
    near-tie can move an argmax, so evaluating without it can silently report a
    different number for the same weights.

    Raises rather than defaulting silently, because a run whose protocol block
    claims one precision while the numbers were computed at another would be an
    unreproducible result.
    """
    matmul_precision = getattr(cfg.training, "matmul_precision", "highest")
    if matmul_precision not in ("high", "highest"):
        raise ValueError(
            f"training.matmul_precision must be 'high' or 'highest', "
            f"got {matmul_precision!r}"
        )
    torch.set_float32_matmul_precision(matmul_precision)
    torch.backends.cuda.matmul.allow_tf32 = matmul_precision == "high"
    torch.backends.cudnn.allow_tf32 = matmul_precision == "high"
    return matmul_precision


def configure_numeric(cfg) -> str:
    """Apply the run's process-global numeric settings; return the train precision.

    Two knobs are global, so they are set once here rather than threaded
    through every call site.

    * ``training.matmul_precision`` — applied by :func:`apply_matmul_precision`:
      ``"high"`` routes fp32 matmuls and convs through TF32 tensor cores,
      ``"highest"`` keeps IEEE fp32. This governs evaluation, bootstrap and any
      ``precision: "fp32"`` run; bf16 matmuls are unaffected either way.
    * ``training.precision`` — returned for :func:`train_one_epoch`. Only the
      training loop consumes it, deliberately: metrics stay fp32.

    Raises rather than defaulting silently, because a run whose protocol block
    claims bf16 but which computed fp32 would be an unreproducible result.
    """
    apply_matmul_precision(cfg)

    precision = getattr(cfg.training, "precision", "fp32")
    if precision not in PRECISION_DTYPES:
        raise ValueError(
            f"training.precision must be one of {sorted(PRECISION_DTYPES)}, "
            f"got {precision!r}"
        )
    if precision == "bf16" and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        raise RuntimeError(
            f"training.precision is 'bf16' but {torch.cuda.get_device_name(0)} "
            "does not support bf16; set training.precision=fp32"
        )
    return precision



def build_criterion(cfg, train_dataset, device, logger) -> nn.Module:
    """Loss for a run, identical in form for every model.

    Label smoothing is part of the shared protocol (and one of the eight ablation
    axes), so it is read from ``cfg.model.label_smoothing`` rather than being
    hard-coded in any single training script.
    """
    smoothing = float(cfg.model.label_smoothing or 0.0)
    if cfg.training.use_class_weights:
        weights = compute_class_weights(train_dataset, device, logger)
        logger.info(
            f"CrossEntropyLoss(weight=inverse-frequency, label_smoothing={smoothing})"
        )
        return nn.CrossEntropyLoss(weight=weights, label_smoothing=smoothing)
    logger.info(f"CrossEntropyLoss(label_smoothing={smoothing})")
    return nn.CrossEntropyLoss(label_smoothing=smoothing)


def build_optimizer_and_scheduler(model: nn.Module, cfg, lr: float):
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=lr,
        weight_decay=cfg.training.weight_decay,
        betas=(0.9, 0.999),
    )
    sched = cfg.training.scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer,
        T_0=sched.t0,
        T_mult=sched.t_mult,
        eta_min=sched.eta_min,
    )
    return optimizer, scheduler


def run_experiment(
    cfg,
    model_name: str,
    seed: int,
    output_dir: Path | None = None,
    save_checkpoint: bool = True,
    run_tag: str | None = None,
    resume: bool = True,
) -> dict:
    """Train and evaluate one (model, seed) pair under the shared protocol.

    ``run_tag`` distinguishes runs that share a model name and seed but differ in
    config — the ablation needs this, otherwise every variant would write to (and
    skip) the same ``hybridseednet_v2_seed42.json``.

    Resuming is on by default: the run looks in ``checkpoint.dir/<tag>/epoch/``
    for a per-epoch checkpoint and, if one exists, continues from the epoch
    after it. Everything the next epoch needs comes back with it: weights,
    optimiser moments, scheduler, best-so-far weights, early-stopping counters,
    metric history and the RNG stream, so an interrupted run reaches the same
    result an uninterrupted one would. Pass ``resume=False`` (as ``--rerun``
    does) or set ``checkpoint.resume=false`` to discard that state and start
    over. See :mod:`hybridseednet.training.checkpointing`.
    """
    output_dir = Path(output_dir or cfg.logging.output_dir)
    tag = run_tag or f"{model_name}_seed{seed}"
    ckpt_dir = Path(cfg.checkpoint.dir) / tag
    resume_enabled, keep = epoch_checkpoint_settings(cfg)
    resume = bool(resume) and resume_enabled
    set_seed(seed)
    device = get_device(cfg.training.device)
    precision = configure_numeric(cfg)
    started = time.time()

    train_ds, val_ds, test_ds = build_datasets(cfg)
    train_loader, val_loader, test_loader = build_dataloaders(
        cfg, train_ds, val_ds, test_ds
    )
    class_names = train_ds.classes
    num_classes = len(class_names)

    run_cfg = _config_for_model(cfg, model_name)
    model = build_model(run_cfg, num_classes).to(device)
    total_params, trainable_params = count_parameters(model)

    log_lines = [
        f"model={model_name} seed={seed}",
        f"classes={num_classes} train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}",
        f"params_total={total_params} params_trainable={trainable_params}",
        f"label_smoothing={run_cfg.model.label_smoothing} "
        f"class_weights={bool(cfg.training.use_class_weights)} "
        f"epochs={cfg.training.max_epochs}",
        f"precision={precision} matmul_precision={torch.get_float32_matmul_precision()} "
        f"batch_size={cfg.dataloader.batch_size}",
    ]
    for line in log_lines:
        tqdm.write(line)

    criterion = build_criterion(run_cfg, train_ds, device, _TqdmLogger())
    optimizer, scheduler = build_optimizer_and_scheduler(model, run_cfg, cfg.training.lr_init)

    history: dict[str, list] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "val_macro_f1": [],
        "lr": [],
    }
    best_val_f1 = -1.0
    best_state: dict | None = None
    best_epoch = 0
    patience = 0
    unfrozen = False

    fingerprint = protocol_fingerprint(cfg, model_name, seed)
    start_epoch = 1
    resumed_from: int | None = None
    if keep > 0:
        state = (
            load_latest_epoch_checkpoint(ckpt_dir, fingerprint, log=tqdm.write)
            if resume
            else None
        )
        if state is None:
            # Nothing usable (a fresh run, or an unreadable window), or the
            # caller asked for a fresh start (--rerun). Drop whatever is there:
            # left in place it would be mixed with this run's epochs by rotation
            # and offered to a future resume as if it belonged.
            clear_epoch_checkpoints(ckpt_dir)
        else:
            # requires_grad is not part of a state_dict (see factory.py), and
            # neither is the optimiser's parameter list: a run resumed past the
            # unfreeze epoch has to be put back into phase 2 before its phase-2
            # optimiser state can be loaded into it. The rebuild is then
            # overwritten by load_state_dict, so the LR and schedule come back
            # exactly as the interrupted epoch left them.
            if bool(state["unfrozen"]):
                unfreeze_all(model)
                optimizer, scheduler = build_optimizer_and_scheduler(
                    model,
                    run_cfg,
                    cfg.training.lr_init * cfg.training.lr_finetune_factor,
                )
            start_epoch, resumed_from = _restore_run_state(
                state,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                history=history,
                model_name=model_name,
                seed=seed,
                tag=tag,
                class_names=class_names,
                num_classes=num_classes,
            )
            best_val_f1 = float(state["best_val_f1"])
            best_state = state["best_state"]
            best_epoch = int(state["best_epoch"])
            patience = int(state["patience"])
            unfrozen = bool(state["unfrozen"])
            restore_rng_state(state["rng"])
            tqdm.write(
                f"  resuming {tag} from epoch {resumed_from} "
                f"(best val macro-F1 {best_val_f1*100:.2f}% at epoch {best_epoch}, "
                f"patience {patience}/{cfg.training.patience})"
            )

    for epoch in range(start_epoch, cfg.training.max_epochs + 1):
        if patience > 0 and patience >= cfg.training.patience:
            # The checkpoint this run resumed from already spent the patience
            # budget, so the stop decision it was saved after still holds.
            tqdm.write(
                f"  early stopping on restore: patience {patience} spent at epoch "
                f"{epoch - 1} (best val macro-F1 {best_val_f1*100:.2f}% at epoch "
                f"{best_epoch})"
            )
            break

        if epoch == cfg.training.unfreeze_epoch and not unfrozen:
            unfreeze_all(model)
            optimizer, scheduler = build_optimizer_and_scheduler(
                model, run_cfg, cfg.training.lr_init * cfg.training.lr_finetune_factor
            )
            unfrozen = True
            tqdm.write(f"epoch {epoch}: backbone unfrozen, lr scaled to "
                       f"{cfg.training.lr_init * cfg.training.lr_finetune_factor:.2e}")

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, cfg.training.grad_clip_norm,
            precision=precision,
        )
        val_stats = evaluate_full(model, val_loader, criterion, device, num_classes)

        scheduler.step(epoch)
        current_lr = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_stats["loss"])
        history["val_acc"].append(val_stats["accuracy"])
        history["val_macro_f1"].append(val_stats["macro_f1"])
        history["lr"].append(current_lr)

        tqdm.write(
            f"  epoch {epoch:>3} | train loss {train_loss:.4f} acc {train_acc*100:6.2f}% "
            f"| val loss {val_stats['loss']:.4f} acc {val_stats['accuracy']*100:6.2f}% "
            f"macroF1 {val_stats['macro_f1']*100:6.2f}% | lr {current_lr:.2e}"
        )

        # Selection on validation macro-F1, not loss: see evaluate_full().
        if val_stats[SELECTION_METRIC] > best_val_f1:
            best_val_f1 = val_stats[SELECTION_METRIC]
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            patience = 0
        else:
            patience += 1

        # Saved after the selection bookkeeping and *before* the stop check, so
        # the window always describes a completed epoch — including the patience
        # spend that ended it — and a resume replays that same decision instead
        # of training one epoch too many.
        if keep > 0:
            save_epoch_checkpoint(
                ckpt_dir,
                {
                    "format_version": EPOCH_CKPT_VERSION,
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "best_state": best_state,
                    "best_val_f1": best_val_f1,
                    "best_epoch": best_epoch,
                    "patience": patience,
                    "unfrozen": unfrozen,
                    "history": history,
                    "rng": capture_rng_state(),
                    "model_name": model_name,
                    "seed": seed,
                    "run_tag": tag,
                    "class_names": class_names,
                    "num_classes": num_classes,
                    "fingerprint": fingerprint,
                },
                keep,
            )

        # `patience > 0` keeps the original semantics of patience=0: stop on the
        # first non-improving epoch, never on an improving one.
        if patience > 0 and patience >= cfg.training.patience:
            tqdm.write(
                f"  early stopping at epoch {epoch} (best val macro-F1 "
                f"{best_val_f1*100:.2f}% at epoch {best_epoch})"
            )
            break

    if best_state is None:  # pragma: no cover - only if max_epochs < 1
        raise RuntimeError("training produced no checkpoint; check training.max_epochs")
    model.load_state_dict(best_state)

    y_true, y_pred, y_probs = get_predictions(model, test_loader, device)
    metrics = compute_metrics(
        y_true,
        y_pred,
        class_names=class_names,
        y_score=y_probs,
        bootstrap_iterations=cfg.evaluation.bootstrap_iterations,
    )

    elapsed = time.time() - started
    result = {
        "model": model_name,
        "seed": seed,
        "params_total": total_params,
        "params_trainable": trainable_params,
        "params_m": total_params / 1e6,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        # Epoch the per-epoch checkpoint put this run at, or None for a run
        # that started at 1. Recorded so a resumed row is identifiable in the
        # results rather than indistinguishable from an uninterrupted one.
        "resumed_from_epoch": resumed_from,
        "train_seconds": elapsed,
        "history": history,
        "metrics": metrics,
        "protocol": {
            "epochs": cfg.training.max_epochs,
            "unfreeze_epoch": cfg.training.unfreeze_epoch,
            "lr_init": cfg.training.lr_init,
            "batch_size": cfg.dataloader.batch_size,
            "label_smoothing": run_cfg.model.label_smoothing,
            "class_weights": bool(cfg.training.use_class_weights),
            "selection_metric": "val_macro_f1",
            "img_size": cfg.data.img_size,
            "split_strategy": cfg.data.split_strategy,
            # Numeric precision, stated per-run because it is a protocol
            # decision a reader needs to reproduce the row: bf16 changes only
            # the training matmuls (weights, optimizer state and every metric
            # below stay fp32), while matmul_precision governs the fp32 paths.
            "precision": precision,
            "matmul_precision": torch.get_float32_matmul_precision(),
            "phase1_trainable_params": trainable_params,
        },
    }

    if save_checkpoint:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
                "num_classes": num_classes,
                "model_name": model_name,
                "run_tag": tag,
                "seed": seed,
                "img_size": cfg.data.img_size,
                "training_history": history,
            },
            ckpt_dir / "best.pth",
        )

    run_dir = output_dir / "runs"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / f"{tag}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    # Only now is the run complete and its result durable, so only now is the
    # rolling window safe to drop: until the JSON exists, a kill could still
    # leave this run unfinished and needing its epoch state.
    if keep > 0:
        clear_epoch_checkpoints(ckpt_dir)
    tqdm.write(
        f"  {tag}: test acc {metrics['accuracy']*100:.2f}% | macro-F1 "
        f"{metrics['macro_f1']*100:.2f}% | {elapsed/60:.1f} min"
    )
    return result


def _restore_run_state(
    state: dict,
    *,
    model: nn.Module,
    optimizer,
    scheduler,
    history: dict,
    model_name: str,
    seed: int,
    tag: str,
    class_names: list[str],
    num_classes: int,
) -> tuple[int, int]:
    """Load a per-epoch checkpoint into a freshly built run.

    Returns ``(start_epoch, resumed_from)``. The identity and class set are
    verified first: loading another run's weights, or a head of the wrong
    width, *succeeds* and then produces confident nonsense, which is exactly
    the failure the shared protocol exists to prevent.
    """
    mismatches = []
    for key, now in (("model_name", model_name), ("seed", seed), ("run_tag", tag)):
        if state.get(key) != now:
            mismatches.append(f"{key}: checkpoint={state.get(key)!r}, now={now!r}")
    saved_classes = list(state.get("class_names") or [])
    if saved_classes != list(class_names):
        mismatches.append(f"class_names: checkpoint={saved_classes}, now={list(class_names)}")
    if int(state.get("num_classes") or -1) != num_classes:
        mismatches.append(
            f"num_classes: checkpoint={state.get('num_classes')!r}, now={num_classes}"
        )
    if mismatches:
        raise RuntimeError(
            f"refusing to resume {tag} from its epoch checkpoint:\n  "
            + "\n  ".join(mismatches)
            + "\nDiscard the checkpoint with --rerun / --set checkpoint.resume=false."
        )

    model.load_state_dict(state["model_state_dict"])
    optimizer.load_state_dict(state["optimizer_state_dict"])
    scheduler.load_state_dict(state["scheduler_state_dict"])

    # Keyed by the current code's history schema, not the checkpoint's, so a
    # metric added since the checkpoint was written starts empty instead of
    # desynchronising every later list from the epoch count.
    saved_history = state.get("history") or {}
    for key in history:
        history[key] = list(saved_history.get(key, []))

    epoch = int(state["epoch"])
    return epoch + 1, epoch


def _config_for_model(cfg, model_name: str) -> Config:
    """Return a copy of ``cfg`` whose ``model.name`` is ``model_name``.

    Per-model keys live under ``models.<name>`` so that a baseline cannot
    accidentally inherit v2's fusion settings.
    """
    clone = copy.deepcopy(dict(cfg))
    clone["model"] = copy.deepcopy(dict(cfg.model))
    clone["model"]["name"] = model_name
    return Config(clone)


class _TqdmLogger:
    """Adapter so build_criterion can log through tqdm without duplicating code."""

    @staticmethod
    def info(message: str) -> None:
        tqdm.write(f"  {message}")


def aggregate_runs(runs: list[dict], metric: str = "macro_f1") -> list[dict]:
    """Mean +/- std across seeds, per model. Returns one row per model."""
    by_model: dict[str, list[dict]] = {}
    for run in runs:
        by_model.setdefault(run["model"], []).append(run)

    rows = []
    for model, group in by_model.items():
        def stats(key: str) -> tuple[float, float]:
            values = [g["metrics"][key] for g in group if key in g["metrics"]]
            if not values:
                return float("nan"), float("nan")
            arr = np.asarray(values, dtype=float)
            return float(arr.mean()), float(arr.std(ddof=1)) if arr.size > 1 else 0.0

        acc_mean, acc_std = stats("accuracy")
        f1_mean, f1_std = stats(metric)
        rec_mean, rec_std = stats("macro_recall")
        rows.append(
            {
                "model": model,
                "seeds": [g["seed"] for g in group],
                "n_runs": len(group),
                "accuracy": acc_mean,
                "accuracy_std": acc_std,
                "macro_f1": f1_mean,
                "macro_f1_std": f1_std,
                "macro_recall": rec_mean,
                "macro_recall_std": rec_std,
                "params_m": float(np.mean([g["params_m"] for g in group])),
                "best_val_macro_f1": float(np.mean([g["best_val_macro_f1"] for g in group])),
                "train_seconds": float(np.sum([g["train_seconds"] for g in group])),
            }
        )
    return sorted(rows, key=lambda r: r["macro_f1"], reverse=True)


def run_suite(
    cfg,
    model_names: list[str],
    seeds: list[int] | None = None,
    output_dir: Path | None = None,
    skip_existing: bool = True,
    resume: bool = True,
) -> dict:
    """Run every (model, seed) pair and write the aggregate table.

    ``skip_existing`` skips pairs whose result JSON is already on disk;
    ``resume`` picks up a pair that is *part-way* through training. A suite
    killed at model 6 of 9 therefore restarts at model 6, epoch 17 — not at
    model 6, epoch 1. Both default to True, so re-running a suite command is
    idempotent and continues where it stopped.
    """
    output_dir = Path(output_dir or cfg.logging.output_dir)
    seeds = list(seeds or cfg.training.seeds)
    run_dir = output_dir / "runs"
    run_dir.mkdir(parents=True, exist_ok=True)

    runs: list[dict] = []
    for model_name in model_names:
        for seed in seeds:
            path = run_dir / f"{model_name}_seed{seed}.json"
            if skip_existing and path.exists():
                tqdm.write(f"skip {model_name} seed={seed} (already in {path.name})")
                runs.append(json.loads(path.read_text(encoding="utf-8")))
                continue
            runs.append(
                run_experiment(
                    cfg, model_name, seed, output_dir=output_dir, resume=resume
                )
            )

    rows = aggregate_runs(runs)
    suite = {
        "models": model_names,
        "seeds": seeds,
        "n_runs": len(runs),
        "results": rows,
        "per_run": [
            {
                "model": r["model"],
                "seed": r["seed"],
                "accuracy": r["metrics"]["accuracy"],
                "macro_f1": r["metrics"]["macro_f1"],
            }
            for r in runs
        ],
    }
    (output_dir / "suite_results.json").write_text(
        json.dumps(suite, indent=2), encoding="utf-8"
    )
    # Derived artefacts: CSV/Markdown tables, comparison charts, confusion
    # matrices. Failures here must never discard the results just computed.
    try:
        write_suite_report(suite, output_dir)
        write_per_class_report(runs, output_dir)
        write_confusion_matrices(runs, output_dir)
    except Exception as exc:  # pragma: no cover
        print(f"warning: report generation failed ({exc})")
    return suite
