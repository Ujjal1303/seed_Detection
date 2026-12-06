"""Shared synthetic fixtures.

The real dataset is 3303 images on a slow filesystem; these tests build the
smallest structure that still exercises the invariant under test, so the whole
suite runs in seconds.
"""
from __future__ import annotations

import numpy as np

from hybridseednet.data.cleaning import DatasetRow

CLASSES = ("alpha", "beta")


def make_row(index: int, class_name: str, directory: str = "vid0",
             frame: int = 0, exists: bool = True,
             content_hash: str | None = None) -> DatasetRow:
    from pathlib import Path

    return DatasetRow(
        index=index,
        image_name=f"img{index:05d}.jpg",
        relative_path=f"{directory}/{class_name}/img{index:05d}.jpg",
        class_name=class_name,
        source_path=Path(f"C:/data/{directory}/{class_name}/img{index:05d}.jpg"),
        exists=exists,
        # Distinct by default, so deduplication only triggers where a test asks
        # for it by passing the same hash twice.
        content_hash=content_hash if content_hash is not None else f"{index:032x}",
        frame_index=frame,
    )


def make_dataset(n_per_class: int = 20, n_videos: int = 2,
                 exists: bool = True) -> list[DatasetRow]:
    """Two classes spread over ``n_videos`` directories, frames spaced apart.

    Frame indices are deliberately far apart so frame grouping does not silently
    merge everything; tests that care about merging set their own groups.
    """
    rows: list[DatasetRow] = []
    idx = 0
    for video in range(n_videos):
        for class_name in CLASSES:
            for i in range(n_per_class):
                rows.append(
                    make_row(idx, class_name, directory=f"vid{video}",
                             frame=1000 * (i + 1) + video, exists=exists)
                )
                idx += 1
    return rows


def uniform_hashes(rows, value: int = 0) -> dict[int, np.uint64]:
    return {r.index: np.uint64(value) for r in rows}


def distinct_hashes(rows) -> dict[int, np.uint64]:
    """pHashes spread far apart, so nothing is a near-duplicate of anything else."""
    mask = (1 << 64) - 1
    return {r.index: np.uint64(((r.index + 1) * 0x9E3779B97F4A7C15) & mask) for r in rows}
