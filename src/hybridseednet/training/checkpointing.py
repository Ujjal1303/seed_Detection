"""Per-epoch, full-state checkpoints that survive a power cut.

Why this module exists
----------------------
Runs here get killed without warning — power outages, an external kill, a
machine going to sleep. Before this existed the only durable artefact of a run
was ``best.pth``, written *after* training finished, so a run that died at
epoch 27 of 30 lost everything and had to start from epoch 1.

Every epoch now writes the complete training state — model weights, optimiser
moments, scheduler, best-so-far weights, early-stopping bookkeeping, the metric
history and the RNG stream — to::

    <checkpoint.dir>/<tag>/epoch/epoch_NNNN.pth

keeping the newest ``checkpoint.keep_epoch_checkpoints`` (default 3) and
deleting older ones, so disk use is bounded regardless of run length.

Power-cut safety
----------------
Two properties make a mid-write kill harmless:

1. **Atomic replace.** The payload is written to ``epoch_NNNN.pth.tmp``,
   flushed and ``fsync``-ed, then ``os.replace``-d onto the final name. A
   reader therefore never observes a half-written file: it sees either the
   previous complete checkpoint or the next one, never a torn one.
2. **Load falls back.** If a file is unreadable anyway (failing disk, fs
   damage), :func:`load_latest_epoch_checkpoint` reports it and tries the
   next-newest instead of failing the run.

Rotation runs *after* the replace, so a cut between the two leaves ``keep + 1``
files, which the next save prunes. A cut before the replace leaves a ``.tmp``
that no reader ever looks at; rotation sweeps those up.

Resume safety
-------------
Resuming across a protocol change would silently mix two protocols inside one
run's history — exactly the failure this project's shared protocol exists to
prevent. Every checkpoint therefore carries a :func:`protocol_fingerprint` of
the settings that change what a result *means*; loading refuses to resume when
the current config disagrees and names each differing key.

``requires_grad`` is deliberately not part of the payload: it is not in a
state_dict, so the caller restores the phase it represents (see
:func:`~hybridseednet.training.experiment.run_experiment`).
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import shutil
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

#: Bumped when the payload layout changes. An old file is refused outright
#: rather than resumed into a state this code no longer understands.
EPOCH_CKPT_VERSION = 1

#: Sub-directory of ``<checkpoint.dir>/<tag>/`` holding the rolling window, so
#: the epoch files never compete with ``best.pth`` for attention or deletion.
EPOCH_SUBDIR = "epoch"

#: Rolling window size when ``checkpoint.keep_epoch_checkpoints`` is absent.
DEFAULT_KEEP = 3

_FILE_RE = re.compile(r"^epoch_(\d+)\.pth$")

#: Settings whose change would make a resumed run describe a different
#: experiment than the part of it already trained. Checked one-by-one so the
#: refusal can name the exact keys. Preprocessing-only knobs (cleaning,
#: grouping, annealing steps) are excluded: they shape the materialised split
#: on disk, which is identified by ``class_names``/``split_strategy`` here, and
#: blocking a resume over them would be a false alarm.
FINGERPRINT_PATHS: tuple[str, ...] = (
    "training.max_epochs",
    "training.unfreeze_epoch",
    "training.lr_init",
    "training.lr_finetune_factor",
    "training.weight_decay",
    "training.grad_clip_norm",
    "training.patience",
    "training.use_class_weights",
    "training.precision",
    "training.matmul_precision",
    "training.scheduler.type",
    "training.scheduler.t0",
    "training.scheduler.t_mult",
    "training.scheduler.eta_min",
    "data.img_size",
    "data.split_strategy",
    "data.splits",
    "data.class_names",
)

#: Whole sections are fingerprinted by digest: they are nested (``model.v2.*``,
#: ``augmentation.color_jitter``) and every field in them affects the result.
#: Per-key paths above stay flat only where a diff message is worth reading.
FINGERPRINT_SECTIONS: tuple[str, ...] = ("model", "augmentation", "dataloader")


def _log(log: Callable[[str], None] | None, message: str) -> None:
    if log is not None:
        log(message)


def epoch_dir(ckpt_dir: str | Path) -> Path:
    """Directory holding the rolling per-epoch checkpoints for one run."""
    return Path(ckpt_dir) / EPOCH_SUBDIR


def _epoch_files(directory: Path) -> list[tuple[int, Path]]:
    """``(epoch, path)`` pairs present in ``directory``, oldest first.

    ``.tmp`` files are not matched, so an interrupted write can never be
    mistaken for a usable checkpoint.
    """
    if not directory.is_dir():
        return []
    found = []
    for path in directory.glob("epoch_*.pth"):
        match = _FILE_RE.match(path.name)
        if match:
            found.append((int(match.group(1)), path))
    return sorted(found, key=lambda pair: pair[0])


def save_epoch_checkpoint(ckpt_dir: str | Path, payload: dict, keep: int) -> Path:
    """Atomically persist ``payload`` and trim the window to the newest ``keep``.

    ``payload["epoch"]`` decides the file name, so the checkpoint a resumed run
    comes back to is always the last *completed* epoch.
    """
    if keep < 1:
        raise ValueError(f"keep must be >= 1, got {keep}")
    epoch = int(payload["epoch"])
    directory = epoch_dir(ckpt_dir)
    directory.mkdir(parents=True, exist_ok=True)

    final = directory / f"epoch_{epoch:04d}.pth"
    tmp = directory / f"epoch_{epoch:04d}.pth.tmp"
    with open(tmp, "wb") as handle:
        torch.save(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, final)

    _rotate(directory, keep)
    return final


def _rotate(directory: Path, keep: int) -> None:
    """Delete everything past the newest ``keep`` epochs, plus stale temp files."""
    files = _epoch_files(directory)
    stale = files if keep <= 0 else files[:-keep]
    for _, path in stale:
        path.unlink(missing_ok=True)
    for tmp in directory.glob("*.pth.tmp"):
        tmp.unlink(missing_ok=True)


def load_latest_epoch_checkpoint(
    ckpt_dir: str | Path,
    fingerprint: dict | None = None,
    log: Callable[[str], None] | None = None,
) -> dict | None:
    """Newest readable checkpoint for ``ckpt_dir``, or ``None`` if there is none.

    Falls back to older epochs when a newer file cannot be read, so a damaged
    latest file costs one epoch of progress rather than the whole run. Raises
    when the file is readable but belongs to a different protocol
    (:func:`fingerprint_diff`) or a layout this code does not know — resuming
    *that* would be worse than starting over, so it is never done silently.
    """
    directory = epoch_dir(ckpt_dir)
    files = _epoch_files(directory)
    for _, path in reversed(files):
        try:
            state = torch.load(path, map_location="cpu", weights_only=False)
        except Exception as exc:  # noqa: BLE001 - any read failure means "skip it"
            _log(log, f"warning: ignoring unreadable epoch checkpoint {path.name}: {exc}")
            continue

        if not isinstance(state, dict):
            _log(log, f"warning: ignoring {path.name}: not a checkpoint dict")
            continue
        saved_version = state.get("format_version")
        if saved_version != EPOCH_CKPT_VERSION:
            raise RuntimeError(
                f"{path.name} has format_version={saved_version!r} but this code "
                f"writes {EPOCH_CKPT_VERSION}. Delete {directory} or start over "
                "with --rerun / --set checkpoint.resume=false."
            )
        if fingerprint is not None:
            diffs = fingerprint_diff(state.get("fingerprint") or {}, fingerprint)
            if diffs:
                raise RuntimeError(
                    f"refusing to resume from {path.name}: the interrupted run was "
                    "started under a different protocol\n  "
                    + "\n  ".join(diffs)
                    + "\nRestore those settings to continue it, or discard the "
                    "checkpoint with --rerun / --set checkpoint.resume=false."
                )
        return state
    return None


def clear_epoch_checkpoints(ckpt_dir: str | Path) -> None:
    """Drop the rolling window for one run (after it finished, or before a rerun)."""
    directory = epoch_dir(ckpt_dir)
    if directory.is_dir():
        shutil.rmtree(directory, ignore_errors=True)


def capture_rng_state() -> dict:
    """All four RNG streams, so a resumed epoch draws the numbers it would have.

    Python ``random``, NumPy and torch all feed augmentation and shuffling, and
    the CUDA generator feeds dropout. Exact continuation holds on the same
    device count; :func:`restore_rng_state` degrades gracefully when it does not.
    """
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": None,
    }
    if torch.cuda.is_available():
        try:
            state["cuda"] = torch.cuda.get_rng_state_all()
        except RuntimeError:  # pragma: no cover - initialised-but-unusable driver
            state["cuda"] = None
    return state


def restore_rng_state(state: dict | None) -> None:
    """Restore a :func:`capture_rng_state` payload; a no-op when it is unusable."""
    if not state:
        return
    if state.get("python") is not None:
        random.setstate(state["python"])
    if state.get("numpy") is not None:
        np.random.set_state(state["numpy"])
    if state.get("torch") is not None:
        torch.set_rng_state(state["torch"].cpu())
    cuda_states = state.get("cuda")
    if cuda_states and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all(cuda_states)
        except RuntimeError:
            # Fewer devices now than when the checkpoint was written: the CPU
            # streams are already restored and per-device seeding is best
            # effort, so carry on rather than losing the run.
            pass


def _dig(obj: Any, dotted: str) -> Any:
    node = obj
    for part in dotted.split("."):
        if isinstance(node, dict) and part in node:
            node = node[part]
        else:
            return None
    return node


def _plain(value: Any) -> Any:
    """Plain JSON-comparable form of a config value (Config/list/np scalar)."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _section_digest(cfg: Any, section: str) -> str:
    blob = json.dumps(_plain(_dig(cfg, section) or {}), sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def protocol_fingerprint(cfg: Any, model_name: str, seed: int) -> dict:
    """Identity + settings that make a resumed run the *same* experiment.

    Stored inside every epoch checkpoint and re-checked on load; see the module
    docstring for why the check refuses rather than warns.
    """
    fingerprint: dict[str, Any] = {
        "identity.model_name": model_name,
        "identity.seed": int(seed),
    }
    for path in FINGERPRINT_PATHS:
        fingerprint[path] = _plain(_dig(cfg, path))
    for section in FINGERPRINT_SECTIONS:
        fingerprint[f"{section}.digest"] = _section_digest(cfg, section)
    return fingerprint


def fingerprint_diff(saved: dict, current: dict) -> list[str]:
    """``"key: checkpoint=<x>, now=<y>"`` for every key the two disagree on."""
    diffs: list[str] = []
    for key in sorted(set(saved) | set(current)):
        if saved.get(key) != current.get(key):
            diffs.append(
                f"{key}: checkpoint={saved.get(key)!r}, now={current.get(key)!r}"
            )
    return diffs


def epoch_checkpoint_settings(cfg: Any) -> tuple[bool, int]:
    """``(resume_enabled, keep)`` from the ``checkpoint`` section, validated.

    ``keep=0`` disables per-epoch checkpointing entirely (no saving, no
    clearing, no resuming); ``resume=false`` starts every run from scratch and
    discards any window left behind, which is what ``--rerun`` asks for.
    """
    section = cfg.get("checkpoint") or {}
    resume = section.get("resume", True)
    if not isinstance(resume, bool):
        raise ValueError(f"checkpoint.resume must be true/false, got {resume!r}")
    keep = section.get("keep_epoch_checkpoints", DEFAULT_KEEP)
    try:
        keep = int(keep)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"checkpoint.keep_epoch_checkpoints must be an integer, got {keep!r}"
        ) from exc
    if keep < 0:
        raise ValueError(
            f"checkpoint.keep_epoch_checkpoints must be >= 0 (0 disables), got {keep}"
        )
    return resume, keep


def has_epoch_checkpoints(ckpt_dir: str | Path) -> bool:
    """True when a rolling window exists for ``ckpt_dir``."""
    return bool(_epoch_files(epoch_dir(ckpt_dir)))


def checkpoint_epoch_numbers(ckpt_dir: str | Path) -> list[int]:
    """Epoch numbers present, oldest first. Exposed for tests and diagnostics."""
    return [epoch for epoch, _ in _epoch_files(epoch_dir(ckpt_dir))]
