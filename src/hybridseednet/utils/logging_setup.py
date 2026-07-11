"""Standard logging setup — console + file handler, shared across all entry points."""
from __future__ import annotations

import logging
import sys
from pathlib import Path


def setup_logging(output_dir: str | Path, log_file: str = "train.log", name: str = "hybridseednet") -> logging.Logger:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    logger.addHandler(console)

    file_handler = logging.FileHandler(output_dir / log_file)
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    return logger
