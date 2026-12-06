"""Evaluator: which name a checkpoint's metrics get written under, and that the
metric bundle reaches disk.

The naming rule is not cosmetic. ``hsn-evaluate`` derives the run tag from the
checkpoint's parent directory, and a rolling-window checkpoint sits one level
deeper than ``best.pth``; getting that wrong would have every model's window
file write to the same ``eval_epoch.json`` and silently overwrite the last one.
"""
from __future__ import annotations

import contextlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from hybridseednet.training import evaluate
from hybridseednet.utils.config import load_config

DEFAULT = "configs/default.yaml"
CLASSES = ["alpha", "beta", "gamma"]


class _TinyModel(nn.Module):
    def __init__(self, n_in: int = 4, n_out: int = len(CLASSES)):
        super().__init__()
        self.fc = nn.Linear(n_in, n_out)

    def forward(self, x):
        return self.fc(x)


class _Rows(Dataset):
    classes = CLASSES

    def __init__(self, n: int = 12, n_in: int = 4):
        g = torch.Generator().manual_seed(0)
        self.x = torch.randn(n, n_in, generator=g)
        self.y = torch.arange(n) % len(CLASSES)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], int(self.y[i])


def _config(output_dir: Path):
    return load_config(
        DEFAULT,
        overrides=[
            "training.device=cpu",
            "training.precision=fp32",
            "training.matmul_precision=highest",
            "evaluation.bootstrap_iterations=0",
            f"logging.output_dir={output_dir.as_posix()}",
        ],
    )


def _checkpoint(path: Path, model: _TinyModel) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_name": "tiny",
            "class_names": CLASSES,
        },
        path,
    )
    return path


def _fakes():
    """Datasets/loaders/model as hermetic stand-ins; predictions are canned so
    the metric bundle runs for real over labels the test can compute itself."""
    datasets = (_Rows(), _Rows(n=8), _Rows())
    y_true = np.asarray(datasets[2].y)
    y_pred = y_true.copy()
    # Break a third of them so the bundle sees a non-degenerate case.
    y_pred[: len(y_true) // 3] = (y_pred[: len(y_true) // 3] + 1) % len(CLASSES)
    y_probs = np.random.default_rng(0).dirichlet(np.ones(len(CLASSES)), size=len(y_true))

    def build_dataloaders(cfg, train, val, test):
        return (
            DataLoader(train, batch_size=4, num_workers=0),
            DataLoader(val, batch_size=4, num_workers=0),
            DataLoader(test, batch_size=4, num_workers=0),
        )

    return {
        "build_datasets": lambda cfg: datasets,
        "build_dataloaders": build_dataloaders,
        "build_model": lambda cfg, num_classes, model_name=None: _TinyModel(),
        "get_predictions": lambda model, loader, device: (y_true, y_pred, y_probs),
    }


def _patched(mapping):
    stack = contextlib.ExitStack()
    for name, value in mapping.items():
        stack.enter_context(mock.patch.object(evaluate, name, new=value))
    return stack


class TestCheckpointTag(unittest.TestCase):
    def test_best_checkpoint_gives_the_run_tag(self):
        self.assertEqual(
            evaluate.checkpoint_tag(
                "outputs/clean_split_v2/checkpoints/swin_t_seed2024/best.pth"
            ),
            "swin_t_seed2024",
        )

    def test_epoch_window_checkpoint_gives_the_run_tag_not_epoch(self):
        tag = evaluate.checkpoint_tag(
            "outputs/clean_split_v2/checkpoints/swin_t_seed2024/epoch/epoch_0012.pth"
        )
        self.assertEqual(tag, "swin_t_seed2024")
        self.assertNotEqual(tag, "epoch")


class TestRunEvaluation(unittest.TestCase):
    def test_writes_eval_json_under_the_run_tag_even_from_the_epoch_window(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            ckpt = _checkpoint(
                root / "checkpoints" / "hybridseednet_v2_seed42" / "epoch" / "epoch_0007.pth",
                _TinyModel(),
            )
            cfg = _config(out)

            with _patched(_fakes()):
                metrics = evaluate.run_evaluation(cfg, str(ckpt), save_figures=False)

            written = sorted(p.name for p in out.iterdir())
            self.assertEqual(written, ["eval_hybridseednet_v2_seed42.json"])
            payload = json.loads((out / "eval_hybridseednet_v2_seed42.json").read_text("utf-8"))
            for key in ("accuracy", "macro_f1", "per_class", "confusion_matrix"):
                self.assertIn(key, payload)
                self.assertIn(key, metrics)

    def test_renders_the_confusion_matrix_when_asked_for(self):
        """hsn-evaluate used to die here: plot_confusion_matrix takes
        (matrix, y_pred, class_names, output_path) and the call passed the path
        as class_names, so the JSON landed, no PNG did, and the process exited
        non-zero - a failure the batch pass could only report as FAILED."""
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            ckpt = _checkpoint(root / "checkpoints" / "t_seed42" / "best.pth", _TinyModel())
            cfg = _config(out)

            with _patched(_fakes()):
                evaluate.run_evaluation(cfg, str(ckpt), save_figures=True)

            png = out / "confusion_matrix_t_seed42.png"
            self.assertTrue(png.exists(), "confusion matrix figure was not written")
            self.assertGreater(png.stat().st_size, 0)

    def test_metrics_match_the_labels_it_was_handed(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = _checkpoint(root / "checkpoints" / "t_seed42" / "best.pth", _TinyModel())
            fakes = _fakes()
            cfg = _config(root / "out")

            with _patched(fakes):
                metrics = evaluate.run_evaluation(cfg, str(ckpt), save_figures=False)

            y_true, y_pred, _ = fakes["get_predictions"](None, None, None)
            expected = float((np.asarray(y_true) == np.asarray(y_pred)).mean())
            self.assertNotAlmostEqual(expected, 1.0)  # the case must not be trivial
            self.assertAlmostEqual(metrics["accuracy"], expected, places=6)


if __name__ == "__main__":
    unittest.main()
