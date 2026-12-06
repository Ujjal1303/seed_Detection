"""Training-loop precision: bf16 autocast scoped to the forward pass only."""
from __future__ import annotations

import math
import unittest

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from hybridseednet.training.engine import PRECISION_DTYPES, train_one_epoch

NUM_CLASSES = 4
SHAPE = (3, 8, 8)


class _Synthetic(Dataset):
    def __init__(self, n: int = 16):
        g = torch.Generator().manual_seed(0)
        self.x = torch.randn(n, *SHAPE, generator=g)
        self.y = torch.randint(0, NUM_CLASSES, (n,), generator=g)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        return self.x[index], self.y[index]


def _tiny() -> nn.Module:
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(int(math.prod(SHAPE)), NUM_CLASSES),
    )


class PrecisionRegistryTests(unittest.TestCase):
    def test_registry_covers_exactly_the_two_documented_modes(self):
        self.assertEqual(set(PRECISION_DTYPES), {"fp32", "bf16"})
        self.assertIsNone(PRECISION_DTYPES["fp32"], "fp32 must disable autocast")
        self.assertEqual(PRECISION_DTYPES["bf16"], torch.bfloat16)

    def test_unknown_precision_is_rejected_before_any_forward_pass(self):
        model = _tiny()
        with self.assertRaises(ValueError) as ctx:
            train_one_epoch(model, DataLoader(_Synthetic()), nn.CrossEntropyLoss(),
                            torch.optim.SGD(model.parameters(), lr=1e-3),
                            torch.device("cpu"), precision="fp16")
        self.assertIn("fp16", str(ctx.exception))
        self.assertIn("bf16", str(ctx.exception), "error should name the valid modes")


class TrainOneEpochPrecisionTests(unittest.TestCase):
    """Both modes must produce a finite, fp32-accumulated (loss, accuracy)."""

    def _run(self, precision: str):
        model = _tiny()
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-2)
        before = [p.clone() for p in model.parameters()]
        loss, acc = train_one_epoch(
            model,
            DataLoader(_Synthetic(), batch_size=4),
            nn.CrossEntropyLoss(),
            optimizer,
            torch.device("cpu"),
            precision=precision,
        )
        self.assertTrue(math.isfinite(loss), f"{precision} loss not finite: {loss}")
        self.assertGreaterEqual(acc, 0.0)
        self.assertLessEqual(acc, 1.0)
        self.assertTrue(
            any(not torch.equal(b, p.detach()) for b, p in zip(before, model.parameters())),
            "optimizer.step() never ran",
        )
        # The loss must accumulate at fp32 resolution. Under bf16 the scalar
        # would land on 1/256 boundaries and the returned value would share
        # exactly those digits.
        self.assertAlmostEqual(loss, float(loss), places=6)
        return loss, acc

    def test_fp32(self):
        self._run("fp32")

    def test_bf16(self):
        self._run("bf16")

    def test_both_modes_take_a_real_optimizer_step(self):
        losses = {p: self._run(p)[0] for p in ("fp32", "bf16")}
        self.assertNotEqual(
            losses["fp32"], losses["bf16"],
            "identical losses would mean autocast is not actually engaged",
        )


class ConfigureNumericTests(unittest.TestCase):
    def test_returns_the_configured_precision_and_enables_tf32(self):
        from hybridseednet.training.experiment import configure_numeric
        from hybridseednet.utils.config import load_config

        cfg = load_config("configs/default.yaml")
        cfg.training.precision = "bf16"
        cfg.training.matmul_precision = "high"
        try:
            self.assertEqual(configure_numeric(cfg), "bf16")
            self.assertEqual(torch.get_float32_matmul_precision(), "high")
            self.assertTrue(torch.backends.cuda.matmul.allow_tf32)
        finally:
            torch.set_float32_matmul_precision("highest")
            torch.backends.cuda.matmul.allow_tf32 = False

    def test_rejects_an_unsupported_precision(self):
        from hybridseednet.training.experiment import configure_numeric
        from hybridseednet.utils.config import load_config

        cfg = load_config("configs/default.yaml")
        cfg.training.precision = "float64"
        with self.assertRaises(ValueError) as ctx:
            configure_numeric(cfg)
        self.assertIn("float64", str(ctx.exception))

    def test_rejects_an_unsupported_matmul_precision(self):
        from hybridseednet.training.experiment import configure_numeric
        from hybridseednet.utils.config import load_config

        cfg = load_config("configs/default.yaml")
        cfg.training.matmul_precision = "medium"
        with self.assertRaises(ValueError):
            configure_numeric(cfg)

    def test_matmul_precision_is_shared_with_evaluation(self):
        """evaluate.py must reach the same kernels, or it recomputes a different number."""
        from hybridseednet.training.experiment import apply_matmul_precision
        from hybridseednet.utils.config import load_config

        cfg = load_config("configs/default.yaml")
        try:
            self.assertEqual(apply_matmul_precision(cfg), "high")
            self.assertTrue(torch.backends.cuda.matmul.allow_tf32)
            self.assertTrue(torch.backends.cudnn.allow_tf32)
            cfg.training.matmul_precision = "highest"
            self.assertEqual(apply_matmul_precision(cfg), "highest")
            self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
        finally:
            torch.set_float32_matmul_precision("highest")
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

    def test_evaluation_applies_it_before_touching_the_model(self):
        import inspect

        from hybridseednet.training import evaluate

        source = inspect.getsource(evaluate.run_evaluation)
        self.assertLess(
            source.index("apply_matmul_precision"),
            source.index("get_predictions("),
            "the kernel path must be set before any metric is computed",
        )


if __name__ == "__main__":
    unittest.main()
