"""Backwards-compatible alias for :mod:`hybridseednet.models.factory`.

This module used to carry its own copy of the baseline registry and its own
``build_baseline``, which silently drifted from the factory's: it listed 5
models while the factory listed 7, and its ``build_baseline`` had no
``pretrained`` flag, so it could not honour ``model.pretrained`` from config.

Nothing imports from here any more — ``training/baselines.py`` imports
``BASELINE_NAMES`` and ``build_model`` from ``models.factory`` — so the
registry now lives in exactly one place. The names are re-exported here so
that any external script importing from this path keeps working.
"""
from __future__ import annotations

from hybridseednet.models.factory import BASELINE_NAMES, build_baseline, build_model

__all__ = ["BASELINE_NAMES", "build_baseline", "build_model"]
