"""Per-epoch checkpointing: rotation, atomic writes, resume, protocol guard.

The integration cases run :func:`~hybridseednet.training.experiment.run_experiment`
against a synthetic dataset and a two-layer model, kill it the way a power cut
does — no warning, no cleanup — and then re-issue the same command. The bar is
the highest one available: a resumed run must reach *the same numbers* an
uninterrupted run reaches, including the epoch at which the backbone unfreezes.
"""
from __future__ import annotations

import contextlib
import json
import random
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from hybridseednet.training import experiment as exp
from hybridseednet.training.checkpointing import (
    DEFAULT_KEEP,
    EPOCH_CKPT_VERSION,
    checkpoint_epoch_numbers,
    clear_epoch_checkpoints,
    epoch_checkpoint_settings,
    fingerprint_diff,
    has_epoch_checkpoints,
    load_latest_epoch_checkpoint,
    protocol_fingerprint,
    restore_rng_state,
    save_epoch_checkpoint,
)
from hybridseednet.utils.config import load_config

DEFAULT = "configs/default.yaml"


def _payload(epoch: int, **extra) -> dict:
    payload = {
        "format_version": EPOCH_CKPT_VERSION,
        "epoch": epoch,
        "model_state_dict": {"weight": torch.tensor([float(epoch)])},
        "optimizer_state_dict": {"state": {}, "param_groups": []},
        "scheduler_state_dict": {"last_epoch": epoch},
        "best_state": {"weight": torch.tensor([0.5])},
        "best_val_f1": 0.5,
        "best_epoch": epoch,
        "patience": 0,
        "unfrozen": False,
        "history": {"train_loss": [1.0 - epoch / 100]},
        "rng": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": None,
        },
        "model_name": "tiny",
        "seed": 42,
        "run_tag": "tiny_seed42",
        "class_names": ["alpha", "beta"],
        "num_classes": 2,
        "fingerprint": {"identity.model_name": "tiny", "identity.seed": 42},
    }
    payload.update(extra)
    return payload


class TestRotation(unittest.TestCase):
    def test_newest_three_survive_five_saves(self):
        """A 30-epoch run must never leave 30 files on disk."""
        with TemporaryDirectory() as tmp:
            for epoch in range(1, 6):
                save_epoch_checkpoint(tmp, _payload(epoch), keep=3)
            self.assertEqual(checkpoint_epoch_numbers(tmp), [3, 4, 5])

    def test_keep_one_retains_only_the_newest(self):
        with TemporaryDirectory() as tmp:
            for epoch in range(1, 4):
                save_epoch_checkpoint(tmp, _payload(epoch), keep=1)
            self.assertEqual(checkpoint_epoch_numbers(tmp), [3])

    def test_saving_keeps_older_files_when_the_window_is_not_full(self):
        with TemporaryDirectory() as tmp:
            for epoch in range(1, 3):
                save_epoch_checkpoint(tmp, _payload(epoch), keep=3)
            self.assertEqual(checkpoint_epoch_numbers(tmp), [1, 2])

    def test_no_temp_file_is_left_behind(self):
        with TemporaryDirectory() as tmp:
            save_epoch_checkpoint(tmp, _payload(1), keep=3)
            leftovers = list(Path(tmp).glob("*.tmp"))
            self.assertEqual(leftovers, [], "the atomic write must rename, not leave a temp file")

    def test_saver_rejects_a_window_of_zero(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                save_epoch_checkpoint(tmp, _payload(1), keep=0)

    def test_a_leftover_temp_file_is_never_loaded_and_is_swept_up(self):
        """A cut mid-write leaves a .tmp; it must not be mistaken for progress."""
        with TemporaryDirectory() as tmp:
            save_epoch_checkpoint(tmp, _payload(1), keep=3)
            directory = Path(tmp) / "epoch"
            torn = directory / "epoch_0009.pth.tmp"
            torn.write_bytes(b"half a torch.save")

            state = load_latest_epoch_checkpoint(tmp)
            self.assertIsNotNone(state)
            self.assertEqual(state["epoch"], 1, "a .tmp must never be read as a checkpoint")

            save_epoch_checkpoint(tmp, _payload(2), keep=3)
            self.assertFalse(torn.exists(), "rotation must sweep stale temp files")

    def test_clear_removes_the_window_but_not_best_weights(self):
        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "tiny_seed42"
            save_epoch_checkpoint(run_dir, _payload(1), keep=3)
            (run_dir / "best.pth").write_bytes(b"best")

            clear_epoch_checkpoints(run_dir)

            self.assertFalse(has_epoch_checkpoints(run_dir))
            self.assertTrue((run_dir / "best.pth").exists())


class TestLoad(unittest.TestCase):
    def test_missing_directory_returns_none(self):
        with TemporaryDirectory() as tmp:
            self.assertIsNone(load_latest_epoch_checkpoint(Path(tmp) / "never-created"))

    def test_empty_directory_returns_none(self):
        with TemporaryDirectory() as tmp:
            (Path(tmp) / "epoch").mkdir()
            self.assertIsNone(load_latest_epoch_checkpoint(tmp))

    def test_newest_complete_epoch_wins(self):
        with TemporaryDirectory() as tmp:
            for epoch in range(1, 4):
                save_epoch_checkpoint(tmp, _payload(epoch), keep=3)
            self.assertEqual(load_latest_epoch_checkpoint(tmp)["epoch"], 3)

    def test_unreadable_newest_falls_back_and_says_so(self):
        """A damaged latest file costs one epoch, not the run."""
        with TemporaryDirectory() as tmp:
            for epoch in (1, 2):
                save_epoch_checkpoint(tmp, _payload(epoch), keep=3)
            (Path(tmp) / "epoch" / "epoch_0002.pth").write_bytes(b"not a pickle")

            messages: list[str] = []
            state = load_latest_epoch_checkpoint(tmp, log=messages.append)

            self.assertEqual(state["epoch"], 1)
            self.assertTrue(any("unreadable" in m for m in messages), messages)

    def test_unknown_format_version_is_refused_not_resumed(self):
        with TemporaryDirectory() as tmp:
            save_epoch_checkpoint(tmp, _payload(1, format_version=999), keep=3)
            with self.assertRaises(RuntimeError) as ctx:
                load_latest_epoch_checkpoint(tmp)
            self.assertIn("format_version", str(ctx.exception))
            self.assertIn("checkpoint.resume=false", str(ctx.exception))

    def test_payload_round_trips_everything_a_resume_needs(self):
        with TemporaryDirectory() as tmp:
            original = _payload(7, patience=4, unfrozen=True, best_val_f1=0.8125)
            save_epoch_checkpoint(tmp, original, keep=3)

            restored = load_latest_epoch_checkpoint(tmp)

            self.assertEqual(restored["epoch"], 7)
            self.assertEqual(restored["patience"], 4)
            self.assertIs(restored["unfrozen"], True)
            self.assertEqual(restored["best_val_f1"], 0.8125)
            self.assertTrue(torch.equal(
                restored["model_state_dict"]["weight"], original["model_state_dict"]["weight"]
            ))
            self.assertEqual(restored["history"], original["history"])
            self.assertEqual(restored["class_names"], ["alpha", "beta"])


class TestProtocolGuard(unittest.TestCase):
    """Resuming across a protocol change would quietly produce a mixed run."""

    def test_identical_config_is_accepted(self):
        cfg = load_config(DEFAULT)
        fingerprint = protocol_fingerprint(cfg, "hybridseednet_v2", 42)
        with TemporaryDirectory() as tmp:
            save_epoch_checkpoint(tmp, _payload(1, fingerprint=fingerprint), keep=3)
            self.assertIsNotNone(load_latest_epoch_checkpoint(tmp, fingerprint=fingerprint))

    def test_a_changed_hyperparameter_is_named_in_the_error(self):
        saved = protocol_fingerprint(load_config(DEFAULT), "hybridseednet_v2", 42)
        now = protocol_fingerprint(
            load_config(DEFAULT, overrides=["training.lr_init=1e-3"]),
            "hybridseednet_v2", 42,
        )
        with TemporaryDirectory() as tmp:
            save_epoch_checkpoint(tmp, _payload(1, fingerprint=saved), keep=3)
            with self.assertRaises(RuntimeError) as ctx:
                load_latest_epoch_checkpoint(tmp, fingerprint=now)
        message = str(ctx.exception)
        self.assertIn("training.lr_init", message)
        self.assertIn("0.0005", message, "the checkpoint's value must be quoted")
        self.assertIn("0.001", message, "the current value must be quoted")

    def test_an_ablation_toggle_is_caught_by_the_model_digest(self):
        base = protocol_fingerprint(load_config(DEFAULT), "hybridseednet_v2", 42)
        off = protocol_fingerprint(
            load_config(DEFAULT, overrides=["model.v2.use_cbam=false"]),
            "hybridseednet_v2", 42,
        )
        diffs = fingerprint_diff(base, off)
        self.assertEqual(len(diffs), 1)
        self.assertTrue(diffs[0].startswith("model.digest:"), diffs)

    def test_fingerprint_diff_names_every_differing_key(self):
        diffs = fingerprint_diff({"a": 1, "b": 2}, {"a": 1, "b": 3, "c": 4})
        self.assertEqual(len(diffs), 2)
        self.assertTrue(any(d.startswith("b:") for d in diffs))
        self.assertTrue(any(d.startswith("c:") for d in diffs))

    def test_the_fingerprint_covers_the_schedule_and_the_split(self):
        fingerprint = protocol_fingerprint(load_config(DEFAULT), "hybridseednet_v2", 42)
        for key in ("training.scheduler.t0", "data.split_strategy", "model.digest"):
            self.assertIn(key, fingerprint)


class TestRngRoundTrip(unittest.TestCase):
    def test_restoring_replays_the_same_stream(self):
        random.seed(7)
        np.random.seed(7)
        torch.manual_seed(7)
        random.random(), np.random.rand(), torch.rand(3)  # advance the streams
        state = {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": None,
        }
        expected = (random.random(), float(np.random.rand()), torch.rand(3))
        # Perturb everything, then rewind.
        random.random(), np.random.rand(), torch.rand(3)

        restore_rng_state(state)

        self.assertEqual(random.random(), expected[0])
        self.assertEqual(float(np.random.rand()), expected[1])
        self.assertTrue(torch.equal(torch.rand(3), expected[2]))

    def test_a_none_state_is_a_no_op(self):
        restore_rng_state(None)
        restore_rng_state({})


class TestSettings(unittest.TestCase):
    def test_defaults_are_a_window_of_three_with_resume_on(self):
        self.assertEqual(epoch_checkpoint_settings(load_config(DEFAULT)), (True, DEFAULT_KEEP))

    def test_zero_disables_the_window(self):
        cfg = load_config(DEFAULT, overrides=["checkpoint.keep_epoch_checkpoints=0"])
        self.assertEqual(epoch_checkpoint_settings(cfg), (True, 0))

    def test_resume_can_be_switched_off(self):
        cfg = load_config(DEFAULT, overrides=["checkpoint.resume=false"])
        self.assertEqual(epoch_checkpoint_settings(cfg), (False, DEFAULT_KEEP))

    def test_a_negative_window_is_rejected(self):
        cfg = load_config(DEFAULT, overrides=["checkpoint.keep_epoch_checkpoints=-1"])
        with self.assertRaises(ValueError):
            epoch_checkpoint_settings(cfg)

    def test_a_non_boolean_resume_is_rejected(self):
        cfg = load_config(DEFAULT, overrides=["checkpoint.resume=yes"])
        with self.assertRaises(ValueError):
            epoch_checkpoint_settings(cfg)


# ---------------------------------------------------------------------------
# Integration: run_experiment under a simulated power cut
# ---------------------------------------------------------------------------

_INPUT = 12
_CLASSES = ("alpha", "beta")


class _PowerCut(Exception):
    """The process died. No finally blocks, no cleanup, no exit code."""


class _TinyDataset(Dataset):
    def __init__(self, n: int, seed: int):
        generator = torch.Generator().manual_seed(seed)
        self.x = torch.randn(n, _INPUT, generator=generator)
        self.y = torch.randint(0, len(_CLASSES), (n,), generator=generator)
        self.classes = list(_CLASSES)
        self.targets = self.y.tolist()

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, index: int):
        return self.x[index], self.y[index]


def _tiny_model(cfg, num_classes: int) -> nn.Module:
    model = nn.Sequential(nn.Linear(_INPUT, 16), nn.ReLU(), nn.Linear(16, num_classes))
    # Phase 1 freezes everything but the head, exactly as the real factory
    # does, so the unfreeze epoch (and the optimiser rebuild it forces) is
    # exercised on the resume path rather than skipped over in the tests.
    for param in model.parameters():
        param.requires_grad = False
    for param in model[2].parameters():
        param.requires_grad = True
    return model


def _build_datasets(cfg):
    # Rebuilt from fixed seeds on every call, so the resumed process trains on
    # exactly the data the interrupted one was training on.
    return _TinyDataset(16, 0), _TinyDataset(8, 1), _TinyDataset(8, 2)


def _build_dataloaders(cfg, train, val, test):
    batch = cfg.dataloader.batch_size
    return (
        DataLoader(train, batch_size=batch, shuffle=True, num_workers=0),
        DataLoader(val, batch_size=batch, shuffle=False, num_workers=0),
        DataLoader(test, batch_size=batch, shuffle=False, num_workers=0),
    )


@contextlib.contextmanager
def _training(interrupt_after_epoch: int | None = None, die_after_save: int | None = None):
    """Patch run_experiment's collaborators with the tiny, hermetic versions.

    ``interrupt_after_epoch`` kills inside the next training epoch (the cut
    lands before that epoch's checkpoint exists); ``die_after_save`` kills right
    after the named epoch's checkpoint is on disk — the state a real outage
    most often leaves behind.
    """
    real_train = exp.train_one_epoch
    real_save = exp.save_epoch_checkpoint
    seen = {"train": 0}

    def train(*args, **kwargs):
        seen["train"] += 1
        if interrupt_after_epoch is not None and seen["train"] > interrupt_after_epoch:
            raise _PowerCut(f"killed during training epoch {seen['train']}")
        return real_train(*args, **kwargs)

    def save(ckpt_dir, payload, keep):
        path = real_save(ckpt_dir, payload, keep)
        if die_after_save is not None and payload["epoch"] >= die_after_save:
            raise _PowerCut(f"killed after saving epoch {payload['epoch']}")
        return path

    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(exp, "build_datasets", new=_build_datasets))
        stack.enter_context(mock.patch.object(exp, "build_dataloaders", new=_build_dataloaders))
        stack.enter_context(mock.patch.object(exp, "build_model", new=_tiny_model))
        if interrupt_after_epoch is not None:
            stack.enter_context(mock.patch.object(exp, "train_one_epoch", new=train))
        if die_after_save is not None:
            stack.enter_context(mock.patch.object(exp, "save_epoch_checkpoint", new=save))
        yield


def _config(root: Path, extra: list[str] | None = None):
    """A cpu/fp32 config whose outputs land under ``root`` and nowhere else."""
    overrides = [
        "training.device=cpu",
        "training.precision=fp32",
        "training.matmul_precision=highest",
        "training.max_epochs=4",
        "training.unfreeze_epoch=2",
        "training.lr_init=0.05",
        "training.patience=99",
        "dataloader.batch_size=4",
        "dataloader.num_workers=0",
        "dataloader.pin_memory=false",
        "evaluation.bootstrap_iterations=0",
        f"checkpoint.dir={(root / 'ckpt').as_posix()}",
        f"logging.output_dir={(root / 'out').as_posix()}",
    ]
    return load_config(DEFAULT, overrides=[*overrides, *(extra or [])])


class TestResumeIntegration(unittest.TestCase):
    def test_interrupted_run_reaches_the_same_result_as_an_uninterrupted_one(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)

            with _training():
                reference = exp.run_experiment(
                    _config(root / "ref"), "tiny", 42, output_dir=root / "ref"
                )

            cfg = _config(root / "run")
            window = Path(cfg.checkpoint.dir) / "tiny_seed42"
            with _training(interrupt_after_epoch=2):
                with self.assertRaises(_PowerCut):
                    exp.run_experiment(cfg, "tiny", 42, output_dir=root / "run")
            self.assertEqual(checkpoint_epoch_numbers(window), [1, 2])

            with _training():
                resumed = exp.run_experiment(cfg, "tiny", 42, output_dir=root / "run")

            self.assertEqual(resumed["resumed_from_epoch"], 2)
            self.assertEqual(len(resumed["history"]["train_loss"]), 4,
                             "the resumed run must not repeat or skip an epoch")
            self.assertFalse(has_epoch_checkpoints(window),
                             "the window must be cleared once the result is durable")

            self.assertEqual(reference["best_epoch"], resumed["best_epoch"])
            for key in ("accuracy", "macro_f1"):
                self.assertAlmostEqual(
                    reference["metrics"][key], resumed["metrics"][key], places=9,
                    msg=f"{key} differs after the resume",
                )
            for key, expected in reference["history"].items():
                actual = resumed["history"][key]
                self.assertEqual(len(expected), len(actual), f"history[{key}] length")
                for epoch, (a, b) in enumerate(zip(expected, actual), start=1):
                    self.assertAlmostEqual(a, b, places=6,
                                           msg=f"history[{key}] at epoch {epoch}")

    def test_a_suite_continues_at_the_model_it_died_in(self):
        """The command the whole suite runs on: re-issue it and it continues."""
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _config(root)

            with _training(interrupt_after_epoch=2):
                with self.assertRaises(_PowerCut):
                    exp.run_suite(cfg, ["tiny_a", "tiny_b"], seeds=[42],
                                  output_dir=root / "suite")

            window = Path(cfg.checkpoint.dir) / "tiny_a_seed42"
            self.assertEqual(checkpoint_epoch_numbers(window), [1, 2])
            self.assertFalse((root / "suite" / "runs" / "tiny_b_seed42.json").exists())

            with _training():
                suite = exp.run_suite(cfg, ["tiny_a", "tiny_b"], seeds=[42],
                                      output_dir=root / "suite")

            self.assertEqual(len(suite["results"]), 2)
            resumed = json.loads(
                (root / "suite" / "runs" / "tiny_a_seed42.json").read_text(encoding="utf-8")
            )
            self.assertEqual(resumed["resumed_from_epoch"], 2)
            self.assertEqual(len(resumed["history"]["train_loss"]), 4)
            self.assertFalse(has_epoch_checkpoints(window))

            # A third pass has nothing left to do: every run is complete.
            with _training():
                again = exp.run_suite(cfg, ["tiny_a", "tiny_b"], seeds=[42],
                                      output_dir=root / "suite")
            self.assertEqual(len(again["results"]), 2)

    def test_early_stopping_decided_before_the_cut_still_applies(self):
        """A stop recorded in the checkpoint must not train one more epoch."""
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            # lr=0 freezes the weights, so epoch 2 cannot beat epoch 1 and the
            # patience budget of 1 is spent exactly there.
            cfg = _config(root, ["training.lr_init=0", "training.patience=1",
                                 "training.max_epochs=6"])
            window = Path(cfg.checkpoint.dir) / "tiny_seed42"

            with _training(die_after_save=2):
                with self.assertRaises(_PowerCut):
                    exp.run_experiment(cfg, "tiny", 42, output_dir=root)
            self.assertEqual(checkpoint_epoch_numbers(window), [1, 2])

            with _training():
                result = exp.run_experiment(cfg, "tiny", 42, output_dir=root)

            self.assertEqual(result["resumed_from_epoch"], 2)
            self.assertEqual(len(result["history"]["train_loss"]), 2,
                             "epochs 3+ must not run once patience is spent")
            self.assertEqual(result["best_epoch"], 1)
            self.assertFalse(has_epoch_checkpoints(window))

    def test_rerun_discards_the_window_instead_of_resuming(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _config(root)
            with _training(interrupt_after_epoch=2):
                with self.assertRaises(_PowerCut):
                    exp.run_experiment(cfg, "tiny", 42, output_dir=root)

            with _training():
                fresh = exp.run_experiment(cfg, "tiny", 42, output_dir=root, resume=False)

            self.assertIsNone(fresh["resumed_from_epoch"])
            self.assertEqual(len(fresh["history"]["train_loss"]), 4,
                             "resume=False must train every epoch from scratch")

    def test_a_changed_protocol_refuses_to_resume_and_keeps_the_evidence(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with _training(interrupt_after_epoch=2):
                with self.assertRaises(_PowerCut):
                    exp.run_experiment(_config(root), "tiny", 42, output_dir=root)

            changed = _config(root, ["training.lr_init=0.5"])
            window = Path(changed.checkpoint.dir) / "tiny_seed42"
            with _training():
                with self.assertRaises(RuntimeError) as ctx:
                    exp.run_experiment(changed, "tiny", 42, output_dir=root)

            self.assertIn("training.lr_init", str(ctx.exception))
            self.assertEqual(checkpoint_epoch_numbers(window), [1, 2],
                             "the refusal must not destroy the interrupted run")

    def test_a_window_of_one_keeps_only_the_latest_epoch(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _config(root, ["checkpoint.keep_epoch_checkpoints=1"])
            window = Path(cfg.checkpoint.dir) / "tiny_seed42"

            with _training(die_after_save=3):
                with self.assertRaises(_PowerCut):
                    exp.run_experiment(cfg, "tiny", 42, output_dir=root)

            self.assertEqual(checkpoint_epoch_numbers(window), [3])

    def test_a_disabled_window_never_touches_the_disk(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _config(root, ["checkpoint.keep_epoch_checkpoints=0"])
            with _training():
                result = exp.run_experiment(cfg, "tiny", 42, output_dir=root)

            self.assertEqual(len(result["history"]["train_loss"]), 4)
            self.assertFalse((Path(cfg.checkpoint.dir) / "tiny_seed42" / "epoch").exists())
            self.assertTrue((Path(cfg.checkpoint.dir) / "tiny_seed42" / "best.pth").exists())


if __name__ == "__main__":
    unittest.main()
