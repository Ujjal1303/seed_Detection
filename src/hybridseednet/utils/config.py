"""Load YAML configs and apply dotted-path CLI overrides.

Example:
    cfg = load_config("configs/default.yaml", overrides=["training.batch_size=64"])
    cfg.training.batch_size  # -> 64  (also cfg["training"]["batch_size"])
"""
from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, Iterable

import yaml


class Config(dict):
    """Dict that also supports attribute access, recursively."""

    def __getattr__(self, item: str) -> Any:
        try:
            value = self[item]
        except KeyError as exc:
            raise AttributeError(item) from exc
        if isinstance(value, dict) and not isinstance(value, Config):
            value = Config(value)
            self[item] = value
        return value

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value


def _wrap(obj: Any) -> Any:
    if isinstance(obj, dict):
        return Config({k: _wrap(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_wrap(v) for v in obj]
    return obj


_YAML_LITERALS = {
    "true": True, "false": False,
    "null": None, "~": None,
}


def _parse_value(raw: str) -> Any:
    """Best-effort parse of a CLI override value into a Python type.

    Accepts YAML-style booleans/null (true/false/null, any case) in addition
    to whatever ast.literal_eval understands (ints, floats, lists, Python
    True/False/None, quoted strings, etc).
    """
    lowered = raw.lower()
    if lowered in _YAML_LITERALS:
        return _YAML_LITERALS[lowered]
    try:
        return ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return raw


def _apply_override(cfg: dict, dotted_key: str, value: Any) -> None:
    keys = dotted_key.split(".")
    node = cfg
    for k in keys[:-1]:
        if k not in node or not isinstance(node[k], dict):
            node[k] = {}
        node = node[k]
    node[keys[-1]] = value


def load_config(path: str | Path, overrides: Iterable[str] | None = None) -> Config:
    """Load a YAML config file and apply optional `key.path=value` overrides."""
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must be in the form key.path=value, got: {item!r}")
        key, _, value = item.partition("=")
        _apply_override(raw, key.strip(), _parse_value(value.strip()))

    return _wrap(raw)


def apply_overrides(cfg: Config | dict, overrides: dict[str, Any]) -> Config:
    """Return a **copy** of ``cfg`` with dotted keys set to already-parsed values.

    Used by the ablation to derive one variant per axis from the same base
    config. The copy is deep, so variants cannot leak settings into each other
    and the caller's config is never mutated. ``overrides`` maps dotted paths to
    Python values (``{"model.v2.use_cbam": False}``), unlike
    :func:`load_config`, which takes unparsed ``"key=value"`` strings.
    """
    import copy

    merged = copy.deepcopy(dict(cfg))
    for dotted, value in overrides.items():
        _apply_override(merged, dotted, value)
    return _wrap(merged)
