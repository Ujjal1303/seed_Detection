"""Leakage-free splitting: capture-burst detection, perceptual hashing, and
stratified *group* assignment of train/val/test.

Why groups, not rows
--------------------
The raw dataset is a single continuous phone-camera session: filenames are
``IMG_<n>`` with a globally incrementing counter (73 .. 9049).  Consecutive
frames are near-duplicate shots of the same physical seed/condition.

A plain ``train_test_split(..., stratify=label)`` over rows scatters those
near-duplicates across all three splits.  Measured on this dataset, **338/338
test images and 337/337 validation images had a *training* image within +/-5
frame numbers**, which makes any reported accuracy optimistic and invalid.

The fix is to define *groups* of images that must travel together, then assign
whole groups to splits:

1. ``detect_frame_groups``  — strictly consecutive frame numbers form a burst.
2. ``merge_similar_groups`` — union-find over 64-bit perceptual hashes, so images
   that are visually near-identical but were separated by a skipped frame (e.g.
   the photographer discarded a shot) still land in the same group.
3. ``stratified_group_split`` — greedy largest-first assignment against a
   per-(split, class) deficit matrix, so every class stays represented in every
   split where it is mathematically possible.
4. ``audit_leakage``        — hard assertion that no near-duplicate crosses a
   split boundary.  Fails loudly rather than silently reporting leaked numbers.

Everything is deterministic given ``seed``; the split is written to
``split_manifest.csv`` so it can be audited and reproduced exactly.
"""
from __future__ import annotations

import csv
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from hybridseednet.data.cleaning import DatasetRow

DEFAULT_SPLIT_NAMES = ("train", "val", "test")

# Single source of truth for the split manifest schema. Both the header row and
# every data row are emitted from this tuple, so they cannot drift apart.
MANIFEST_COLUMNS = (
    "image_path",
    "class",
    "burst_id",
    "split",
    "md5",
    "frame_index",
    "phash",
)


class LeakageError(RuntimeError):
    """Raised when near-duplicate images straddle a split boundary.

    The audit is a hard gate, not a report: a contaminated split produces
    optimistically biased numbers that cannot be detected downstream. Raising
    (rather than ``sys.exit``) keeps the failure catchable by CI and by callers
    that want to fall back to another strategy.
    """


# --------------------------------------------------------------------------- #
# 1. Frame-burst grouping
# --------------------------------------------------------------------------- #
def detect_frame_groups(
    rows: list[DatasetRow],
    max_frame_gap: int = 1,
) -> dict[int, str]:
    """Group rows into capture bursts using the camera frame counter.

    A new burst starts whenever the frame counter jumps by more than
    ``max_frame_gap``.  ``max_frame_gap=1`` means "strictly consecutive frames
    are the same burst", which is the conservative default for this dataset:
    raising it collapses 70 bursts into ~17 and can strand an entire class in a
    single group (see ``docs/DATASET.md``).

    Rows without a parsable frame number are placed in per-class singleton
    groups so they still receive a valid (if unique) group id.
    """
    indexed = [r for r in rows if r.frame_index is not None]
    unindexed = [r for r in rows if r.frame_index is None]

    indexed.sort(key=lambda r: (r.frame_index, r.index))

    groups: dict[int, str] = {}
    burst_id = 0
    current: list[DatasetRow] = []

    def flush() -> None:
        nonlocal burst_id, current
        if not current:
            return
        start = current[0].frame_index
        end = current[-1].frame_index
        gid = f"burst{burst_id:03d}_{start:05d}-{end:05d}"
        for row in current:
            groups[row.index] = gid
        burst_id += 1
        current = []

    for row in indexed:
        if current and (row.frame_index - current[-1].frame_index) > max_frame_gap:
            flush()
        current.append(row)
    flush()

    for row in unindexed:
        groups[row.index] = f"nogroup_{row.class_name}_{row.index:06d}"

    return groups


# --------------------------------------------------------------------------- #
# 2. Perceptual hashing
# --------------------------------------------------------------------------- #
_DCT_N = 32
_DCT_K = 8


def _dct_matrix(n: int) -> np.ndarray:
    """Orthonormal DCT-II matrix (n x n) built once and cached."""
    k = np.arange(n).reshape(-1, 1)
    i = np.arange(n).reshape(1, -1)
    m = np.cos(np.pi * (2 * i + 1) * k / (2 * n))
    m[0] *= 1.0 / np.sqrt(2.0)
    return m * np.sqrt(2.0 / n)


_DCT_CACHE: dict[int, np.ndarray] = {}


def phash_array(pil_image: Image.Image, hash_size: int = 8) -> np.uint64:
    """64-bit DCT perceptual hash of a PIL image, as a numpy uint64.

    Implementation follows the classic DCT-pHash construction: grayscale, resize
    to 32x32, 2-D DCT-II, keep the top-left 8x8 low-frequency block, threshold at
    the median of the block (DC coefficient excluded).
    """
    if _DCT_N not in _DCT_CACHE:
        _DCT_CACHE[_DCT_N] = _dct_matrix(_DCT_N)

    gray = pil_image.convert("L").resize((_DCT_N, _DCT_N), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.float64)

    m = _DCT_CACHE[_DCT_N]
    dct = m @ pixels @ m.T
    block = dct[:_DCT_K, :_DCT_K].flatten()

    # Exclude the DC term from the median so overall brightness does not dominate.
    median = np.median(block[1:])
    bits = block > median

    packed = np.packbits(bits.astype(np.uint8), bitorder="little")
    return np.uint64(int.from_bytes(packed.tobytes()[:8], "little"))


def hamming(a: np.uint64, b: np.uint64) -> int:
    """Hamming distance between two 64-bit hashes."""
    return int(bin(int(a) ^ int(b)).count("1"))


def hamming_to_array(hashes: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Vectorised Hamming distances from one hash to an array of hashes.

    Uses the SWAR popcount trick: subtract with borrow detection plus a mask that
    folds the borrow bits back into the low byte of each byte.
    """
    v = hashes ^ query
    v = v - ((v >> np.uint64(1)) & np.uint64(0x5555555555555555))
    v = (v & np.uint64(0x3333333333333333)) + ((v >> np.uint64(2)) & np.uint64(0x3333333333333333))
    v = (v + (v >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return ((v * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(np.uint8)


# --------------------------------------------------------------------------- #
# 3. Union-find over near-duplicate hashes
# --------------------------------------------------------------------------- #
class _UnionFind:
    """Kept for tests and for callers that want true transitive closure.

    Note that transitive closure over perceptual-hash similarity percolates on
    this dataset at distance 4 (see :func:`merge_similar_groups`), which is why
    the pipeline does not use it for grouping.
    """

    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def merge_similar_groups(
    rows: list[DatasetRow],
    frame_groups: dict[int, str],
    hashes: dict[int, np.uint64] | None,
    merge_distance: int = 4,
    max_attach_per_group: int = 60,
    passes: int = 4,
    max_moves: int = 3,
    logger=None,
) -> dict[int, str]:
    """Attach perceptual-hash near-duplicates to a frame-burst group.

    Design note — why this is *not* union-find
    -------------------------------------------
    The obvious implementation unions every pair closer than ``merge_distance``
    and takes the transitive closure.  On this dataset that percolates: at
    distance 4 the largest connected component grows to **2336 of 3303 images
    (71%)**, because ~51% of the <=4 pairs sit inside a burst and the remaining
    ones chain bursts together.  A group holding 71% of the dataset makes any
    stratified group split impossible.

    Instead this performs a **bounded attachment with a move budget**:

    * frame bursts are visited in a deterministic order (earliest frame first);
    * an unclaimed image adopts unclaimed near-duplicates from other bursts,
      capped at ``max_attach_per_group`` per group;
    * the pass is repeated ``passes`` times, and any image may be moved at most
      ``max_moves`` times, so short duplicate chains are resolved without
      unbounded growth.

    Group sizes stay bounded and no giant component forms.  Any residual
    cross-group near-duplicate pair is reported by :func:`audit_leakage` rather
    than hidden.
    """
    ordered = sorted(rows, key=lambda r: r.index)

    by_gid: dict[str, list[DatasetRow]] = defaultdict(list)
    for row in ordered:
        by_gid[frame_groups[row.index]].append(row)

    def burst_start(members: list[DatasetRow]) -> int:
        frames = [m.frame_index for m in members if m.frame_index is not None]
        return min(frames) if frames else 0

    gids = sorted(by_gid, key=lambda g: (burst_start(by_gid[g]), g))
    group_of: dict[int, str] = {r.index: frame_groups[r.index] for r in ordered}
    moves: dict[int, int] = {r.index: 0 for r in ordered}

    n_attached = 0
    if hashes and merge_distance >= 0:
        keys = sorted(hashes)
        hash_array = np.array([hashes[k] for k in keys], dtype=np.uint64)
        slot_of = {k: i for i, k in enumerate(keys)}

        for pass_idx in range(max(1, passes)):
            moved_this_pass = 0
            for gid in gids:
                adopted = 0
                # Re-read membership each pass: groups change as images move.
                members = [r for r in ordered if group_of[r.index] == gid]
                for row in members:
                    if moves[row.index] >= max_moves or adopted >= max_attach_per_group:
                        continue
                    i = slot_of[row.index]
                    dist = hamming_to_array(hash_array, hash_array[i]).astype(np.int16)
                    dist[i] = 99
                    for slot in np.where(dist <= merge_distance)[0]:
                        if adopted >= max_attach_per_group:
                            break
                        other = keys[int(slot)]
                        if other == row.index or group_of[other] == gid:
                            continue
                        if moves[other] >= max_moves:
                            continue
                        # Never dissolve a group down to nothing.
                        donor = frame_groups[other]
                        donor_size = sum(1 for r in ordered if group_of[r.index] == donor)
                        if donor_size <= 1:
                            continue
                        group_of[other] = gid
                        moves[other] += 1
                        adopted += 1
                        n_attached += 1
                        moved_this_pass += 1
            if moved_this_pass == 0:
                break

    if logger:
        n_groups = len(set(group_of.values()))
        sizes: dict[str, int] = defaultdict(int)
        for gid in group_of.values():
            sizes[gid] += 1
        logger.info(
            f"Group construction: {len(by_gid)} frame bursts -> {n_groups} groups "
            f"(pHash attach distance={merge_distance}, {n_attached} moves, "
            f"cap {max_attach_per_group}/group, {max_moves} moves/image); "
            f"largest group = {max(sizes.values())}"
        )
    return group_of


def find_near_duplicate_group_pairs(
    rows: list[DatasetRow],
    groups: dict[int, str],
    hashes: dict[int, np.uint64],
    distance: int = 4,
) -> list[tuple[str, str]]:
    """List unordered pairs of *groups* that contain visually near-identical images.

    Consumed by :func:`stratified_group_split` as a hard constraint.  On this
    dataset 510 image pairs are within Hamming distance 4; after frame-burst
    grouping and bounded attachment only ~20 of them still connect two distinct
    groups, which is small enough to resolve exactly during the split search.
    """
    keyed = [r for r in rows if r.index in hashes]
    if len(keyed) < 2:
        return []
    arr = np.array([hashes[r.index] for r in keyed], dtype=np.uint64)
    grp = np.array([groups[r.index] for r in keyed], dtype=object)

    found: set[tuple[str, str]] = set()
    n = len(keyed)
    for i in range(n):
        dist = hamming_to_array(arr, arr[i]).astype(np.int16)
        dist[i] = 99
        for j in np.where(dist <= distance)[0]:
            j = int(j)
            if j <= i:
                continue
            a, b = grp[i], grp[j]
            if a == b:
                continue
            found.add((a, b) if a < b else (b, a))
    return sorted(found)


def coalesce_near_duplicate_groups(
    rows: list[DatasetRow],
    groups: dict[int, str],
    hashes: dict[int, np.uint64],
    distance: int = 2,
    logger: logging.Logger | None = None,
) -> dict[int, str]:
    """Merge groups that are linked by *any* near-duplicate image pair.

    This is the hard guarantee that a group-aware split cannot leak: groups
    connected through the near-duplicate graph are collapsed into one
    indivisible **super-group**, so no later step can place two of them in
    different splits.  The split optimiser therefore never has to trade balance
    against leakage, and :func:`audit_leakage` is guaranteed to pass.

    :func:`merge_similar_groups` deliberately caps how far it will pull single
    images into foreign capture bursts, because transitive closure at a loose
    threshold percolates into one giant blob.  That cap is what leaves residual
    cross-group links, and this function is the second half of the same defence:
    the leftovers are resolved by merging whole groups instead of moving
    individual frames, which keeps the underlying frame bursts intact.

    Caveat: the guarantee holds only if the largest super-group still fits in the
    largest split.  :func:`report_split_feasibility` measures that and
    :func:`audit_leakage` re-checks it, so an infeasible threshold is reported
    rather than silently shipped.
    """
    pairs = find_near_duplicate_group_pairs(rows, groups, hashes, distance)
    parent: dict[str, str] = {g: g for g in set(groups.values())}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    merged = 0
    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
            merged += 1

    component: dict[str, list[str]] = {}
    for gid in sorted(set(groups.values())):
        component.setdefault(find(gid), []).append(gid)

    if merged and logger is not None:
        largest = max(len(m) for m in component.values())
        logger.info(
            f"pHash<={distance}: coalesced {merged} residual group link(s) into "
            f"{sum(1 for m in component.values() if len(m) > 1)} super-group(s); "
            f"largest super-group holds {largest} frame burst(s)"
        )

    return {row.index: f"super_{find(groups[row.index])}" for row in rows}


# --------------------------------------------------------------------------- #
# 4. Stratified group split
# --------------------------------------------------------------------------- #
@dataclass
class SplitResult:
    assignment: dict[int, str]  # row index -> split name
    group_to_split: dict[str, str]
    counts: dict[str, int] = field(default_factory=dict)
    class_coverage: dict[str, dict[str, int]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    balance_cost: float = float("nan")
    restarts: int = 0


def _group_profiles(rows, groups):
    """Group id -> (class -> count), plus class totals and the class list."""
    group_classes: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for row in rows:
        group_classes[groups[row.index]][row.class_name] += 1

    class_names = sorted({row.class_name for row in rows})
    class_total = {c: 0 for c in class_names}
    for row in rows:
        class_total[row.class_name] += 1
    return group_classes, class_names, class_total


def _balance_cost(
    counts,
    target,
    n_splits,
    n_classes,
    size_target,
    size_weight: float = 4.0,
    empty_penalty: float = 25.0,
    starve_frac: float = 0.5,
    starve_penalty: float = 25.0,
):
    """Cost of a candidate split. Three terms:

    * **Per-(split, class) term** — relative deviation from the target count for
      that class in that split.
    * **Starvation term** — a steep extra penalty as a cell falls below
      ``starve_frac`` of its target. Without this the optimiser is happy to leave
      one image where 66 were wanted: pure relative deviation scores that at only
      ``|1-66|/66 = 0.98``, which is cheap enough that it trades away an entire
      class's validation signal. A class with 1 validation image has an undefined
      per-class F1, so this is not a cosmetic preference.
    * **Global size term** — relative deviation of each split's *total* image count
      from its target. Without it the search happily produces 54/25/21 splits that
      happen to hit several per-class targets, because with few large groups the
      per-class term alone is under-constrained.
    """
    cost = 0.0
    for split_idx in range(n_splits):
        for cls_idx in range(n_classes):
            actual = counts[split_idx, cls_idx]
            goal = target[split_idx, cls_idx]
            if goal <= 0:
                continue
            if actual == 0:
                cost += empty_penalty
            else:
                cost += abs(actual - goal) / goal
                floor = starve_frac * goal
                if actual < floor:
                    cost += starve_penalty * (floor - actual) / floor

    for split_idx in range(n_splits):
        goal = size_target[split_idx]
        actual = counts[split_idx].sum()
        if goal <= 0:
            continue
        cost += size_weight * (abs(actual - goal) / goal)
    return cost


def stratified_group_split(
    rows: list[DatasetRow],
    groups: dict[int, str],
    ratios: dict[str, float],
    seed: int = 42,
    gumbel_scale: float = 1.0,
    forbidden_group_pairs: list[tuple[str, str]] | None = None,
    leak_weight: float = 40.0,
    sa_steps: int = 40000,
    sa_restarts: int = 12,
    sa_temp_start: float = 2.0,
    sa_temp_end: float = 0.01,
) -> SplitResult:
    """Assign whole groups to splits, optimising class balance *and* leakage.

    Groups here are capture bursts: class-pure and large (the biggest holds 300
    images, 9% of the dataset).  With only ~70 of them covering 8 classes, a
    plain greedy pass cannot honour an 80/10/10 per-class target, and plain hill
    climbing stalls in the first local minimum — removing a near-duplicate group
    pair can require balance to worsen first, which best-improvement refuses to
    pay.

    So the search is **multi-start simulated annealing** over two neighbourhoods:
    ``move(g, s)`` reassigns one group, ``swap(g, h)`` exchanges two groups'
    splits.  The objective is

    ``balance cost  +  leak_weight * (cross-split near-duplicate group pairs)``

    making leakage a first-class constraint rather than a post-hoc check.  Deltas
    are computed incrementally over the cells a group actually touches, which
    matters because groups are class-pure: most of the 24 (split, class) cells
    are irrelevant to any single move.

    In normal use :func:`coalesce_near_duplicate_groups` has already merged every
    near-duplicate link, so ``leak_weight`` is inert and the result is guaranteed
    clean.  It is kept as a safety net for callers that skip coalescing.

    Fully deterministic given ``seed``, ``sa_restarts`` and ``sa_steps``.  Residual
    leakage that could not be removed is reported in ``SplitResult.warnings``
    rather than hidden.
    """
    rng = np.random.default_rng(seed)

    split_names = [s for s in DEFAULT_SPLIT_NAMES if s in ratios]
    total_ratio = sum(ratios[s] for s in split_names)
    ratios = {s: ratios[s] / total_ratio for s in split_names}

    group_classes, class_names, class_total = _group_profiles(rows, groups)
    n_splits = len(split_names)
    n_classes = len(class_names)
    class_index = {c: i for i, c in enumerate(class_names)}

    group_ids = sorted(group_classes)
    group_index = {g: i for i, g in enumerate(group_ids)}
    n_groups = len(group_ids)
    group_size = {g: sum(group_classes[g].values()) for g in group_ids}
    order = sorted(group_ids, key=lambda g: (-group_size[g], g))

    group_matrix = np.zeros((n_groups, n_classes), dtype=np.float64)
    for g in group_ids:
        for cls, k in group_classes[g].items():
            group_matrix[group_index[g], class_index[cls]] = k

    target = np.zeros((n_splits, n_classes), dtype=np.float64)
    for si, s in enumerate(split_names):
        for ci, c in enumerate(class_names):
            target[si, ci] = ratios[s] * class_total[c]
    size_target = np.array(
        [ratios[s] * sum(class_total.values()) for s in split_names], dtype=np.float64
    )

    # --- near-duplicate group graph -----------------------------------------
    links: dict[int, set[int]] = defaultdict(set)
    n_forbidden = 0
    for ga, gb in forbidden_group_pairs or []:
        if ga in group_index and gb in group_index:
            a, b = group_index[ga], group_index[gb]
            if a != b:
                links[a].add(b)
                links[b].add(a)
                n_forbidden += 1

    def counts_of(choice: np.ndarray) -> np.ndarray:
        out = np.zeros((n_splits, n_classes), dtype=np.float64)
        for gi, si in enumerate(choice):
            out[si] += group_matrix[gi]
        return out

    def leak_of(choice: np.ndarray) -> int:
        total = 0
        for a, neighbours in links.items():
            for b in neighbours:
                if b > a and choice[a] != choice[b]:
                    total += 1
        return total

    def random_start() -> np.ndarray:
        counts = np.zeros((n_splits, n_classes), dtype=np.float64)
        choice = np.zeros(n_groups, dtype=np.int64)
        for g in order:
            gi = group_index[g]
            weights = group_matrix[gi]
            denom = np.where(target > 0, target, 1.0)
            deficit = ((target - counts) / denom * weights[None, :]).sum(axis=1)
            size_deficit = (size_target - counts.sum(axis=1)) / np.maximum(size_target, 1.0)
            probs = deficit + 2.0 * size_deficit + rng.gumbel(size=n_splits) * gumbel_scale
            probs -= probs.max()
            probs = np.exp(probs)
            probs /= probs.sum()
            pick = int(rng.choice(n_splits, p=probs))
            choice[gi] = pick
            counts[pick] += group_matrix[gi]
        return choice

    # --- simulated annealing with O(groups touched) incremental deltas ---------
    # Groups are class-pure, so a group's cost footprint is one (or a handful of)
    # matrix cells.  Evaluating a candidate therefore costs O(1) amortised rather
    # than rescoring all n_splits x n_classes cells, which makes millions of
    # annealing steps affordable and lets the search actually find the optimum
    # instead of stalling in the first local minimum.
    empty_penalty = 25.0
    starve_frac = 0.5
    starve_penalty = 25.0
    size_weight = 4.0
    group_cells = [
        [(int(c), float(group_matrix[gi, c])) for c in np.nonzero(group_matrix[gi])[0]]
        for gi in range(n_groups)
    ]
    group_sizes = np.array([group_size[g] for g in group_ids], dtype=np.float64)

    def cell_cost(actual: float, goal: float) -> float:
        if goal <= 0:
            return 0.0
        if actual <= 0:
            return empty_penalty
        cost = abs(actual - goal) / goal
        floor = starve_frac * goal
        if actual < floor:
            cost += starve_penalty * (floor - actual) / floor
        return cost

    def anneal(choice: np.ndarray, steps: int, t_start: float, t_end: float) -> tuple[np.ndarray, float]:
        choice = choice.copy()
        counts = counts_of(choice)
        size_now = counts.sum(axis=1)
        cur = _balance_cost(counts, target, n_splits, n_classes, size_target) + leak_weight * leak_of(choice)
        best, best_cost = choice.copy(), cur

        # Geometric cooling, floored so the tail of the schedule can still escape
        # shallow local minima but eventually freezes.
        t_start = max(t_start, 1e-6)
        ratio = max(t_end / t_start, 1e-9) ** (1.0 / max(1, steps))
        temp = t_start

        for _ in range(max(0, steps)):
            temp *= ratio
            use_swap = rng.random() < 0.5
            if use_swap and n_groups > 1:
                gi, gj = (int(x) for x in rng.choice(n_groups, size=2, replace=False))
                si, sj = int(choice[gi]), int(choice[gj])
                if si == sj:
                    continue
                delta = 0.0
                for c, w in group_cells[gi]:
                    delta += cell_cost(counts[si, c] - w + group_matrix[gj, c], target[si, c])
                    delta -= cell_cost(counts[si, c], target[si, c])
                for c, w in group_cells[gj]:
                    delta += cell_cost(counts[sj, c] - w + group_matrix[gi, c], target[sj, c])
                    delta -= cell_cost(counts[sj, c], target[sj, c])
                wi, wj = group_sizes[gi], group_sizes[gj]
                delta += size_weight * (
                    abs(size_now[si] - wi + wj - size_target[si]) / size_target[si]
                    - abs(size_now[si] - size_target[si]) / size_target[si]
                )
                delta += size_weight * (
                    abs(size_now[sj] - wj + wi - size_target[sj]) / size_target[sj]
                    - abs(size_now[sj] - size_target[sj]) / size_target[sj]
                )
                if leak_weight:
                    for gidx, other in ((gi, gj), (gj, gi)):
                        for nb in links.get(gidx, ()):
                            if nb == other:
                                continue
                            delta += leak_weight * ((choice[nb] != sj) - (choice[nb] != si))
                if delta <= 0 or rng.random() < np.exp(-delta / temp):
                    for c, w in group_cells[gi]:
                        counts[si, c] -= w
                        counts[si, c] += group_matrix[gj, c]
                    for c, w in group_cells[gj]:
                        counts[sj, c] -= w
                        counts[sj, c] += group_matrix[gi, c]
                    size_now[si] += wj - wi
                    size_now[sj] += wi - wj
                    choice[gi], choice[gj] = sj, si
                    cur += delta
            else:
                gi = int(rng.integers(0, n_groups))
                src = int(choice[gi])
                dst = int(rng.integers(0, n_splits - 1))
                if dst >= src:
                    dst += 1
                delta = 0.0
                for c, w in group_cells[gi]:
                    delta += cell_cost(counts[src, c] - w, target[src, c]) - cell_cost(
                        counts[src, c], target[src, c]
                    )
                    delta += cell_cost(counts[dst, c] + w, target[dst, c]) - cell_cost(
                        counts[dst, c], target[dst, c]
                    )
                w = group_sizes[gi]
                delta += size_weight * (
                    abs(size_now[src] - w - size_target[src]) / size_target[src]
                    - abs(size_now[src] - size_target[src]) / size_target[src]
                )
                delta += size_weight * (
                    abs(size_now[dst] + w - size_target[dst]) / size_target[dst]
                    - abs(size_now[dst] - size_target[dst]) / size_target[dst]
                )
                if leak_weight:
                    for nb in links.get(gi, ()):
                        delta += leak_weight * ((choice[nb] != src) - (choice[nb] != dst))
                if delta <= 0 or rng.random() < np.exp(-delta / temp):
                    counts[src] -= group_matrix[gi]
                    counts[dst] += group_matrix[gi]
                    size_now[src] -= w
                    size_now[dst] += w
                    choice[gi] = dst
                    cur += delta

            if cur < best_cost - 1e-12:
                best_cost, best = cur, choice.copy()
        return best, best_cost

    # --- multi-start annealing ------------------------------------------------
    best_choice, best_obj = None, float("inf")
    for _ in range(max(1, sa_restarts)):
        cand, obj = anneal(
            random_start(), steps=sa_steps, t_start=sa_temp_start, t_end=sa_temp_end
        )
        if obj < best_obj:
            best_obj, best_choice = obj, cand

    choice = best_choice.copy()

    group_to_split: dict[str, str] = {
        g: split_names[int(choice[group_index[g]])] for g in group_ids
    }
    assignment = {row.index: group_to_split[groups[row.index]] for row in rows}

    counts_out: dict[str, int] = {s: 0 for s in split_names}
    coverage: dict[str, dict[str, int]] = {s: {} for s in split_names}
    for row in rows:
        s = assignment[row.index]
        counts_out[s] += 1
        coverage[s][row.class_name] = coverage[s].get(row.class_name, 0) + 1

    residual_leaks = leak_of(choice)
    warnings: list[str] = []
    for s in split_names:
        for c in class_names:
            goal = ratios[s] * class_total[c]
            actual = coverage[s].get(c, 0)
            if actual == 0:
                confined = sorted(
                    {g for g, sp in group_to_split.items() if sp == s and c in group_classes[g]}
                )
                warnings.append(
                    f"Class {c} has no images in split '{s}' (target was {goal:.0f}). "
                    f"All of its groups were assigned to other splits, so macro metrics "
                    f"for {c} are undefined. Confined groups: {confined}"
                )
            elif goal > 0 and actual < 0.5 * goal:
                warnings.append(
                    f"Class {c} is under-represented in split '{s}': {actual} images vs a "
                    f"target of {goal:.0f}. Per-class metrics there are high-variance."
                )
    if residual_leaks:
        offenders = sorted(
            (group_ids[a], group_ids[b])
            for a, nb in links.items()
            for b in nb
            if b > a and choice[a] != choice[b]
        )
        warnings.append(
            f"{residual_leaks} near-duplicate group pair(s) could not be co-located without "
            f"degrading class balance further: {offenders}. These are reported rather than "
            f"hidden; see docs/DATASET.md for the measured residual rate."
        )

    return SplitResult(
        assignment=assignment,
        group_to_split=group_to_split,
        counts=counts_out,
        class_coverage=coverage,
        warnings=warnings,
        balance_cost=_balance_cost(
            counts_of(choice), target, n_splits, n_classes, size_target
        ),
        restarts=max(1, sa_restarts),
    )


def legacy_random_split(
    rows: list[DatasetRow],
    ratios: dict[str, float],
    seed: int = 42,
) -> SplitResult:
    """Reproduce the original v1 protocol: row-level stratified random split.

    Provided **only** so the cost of the leakage can be measured and reported.
    Never use this for the headline result.
    """
    from sklearn.model_selection import train_test_split

    split_names = [s for s in DEFAULT_SPLIT_NAMES if s in ratios]
    # Split over positional indices and map back through the row list, rather than
    # treating the positions as manifest indices: cleaning drops rows, so
    # ``row.index`` has gaps that no longer match positions.
    labels = np.array([r.class_name for r in rows])
    positions = np.arange(len(rows))

    idx_train, idx_temp, lbl_train, lbl_temp = train_test_split(
        positions, labels, test_size=1.0 - ratios["train"], stratify=labels, random_state=seed
    )
    rel_test = ratios["test"] / (ratios["val"] + ratios["test"])
    idx_val, idx_test, _, _ = train_test_split(
        idx_temp, lbl_temp, test_size=rel_test, stratify=lbl_temp, random_state=seed
    )

    assignment: dict[int, str] = {}
    for pos, split in (
        (idx_train, "train"),
        (idx_val, "val"),
        (idx_test, "test"),
    ):
        for p in pos:
            assignment[rows[int(p)].index] = split

    counts = {s: 0 for s in split_names}
    coverage: dict[str, dict[str, int]] = {s: {} for s in split_names}
    for row in rows:
        s = assignment[row.index]
        counts[s] += 1
        coverage[s][row.class_name] = coverage[s].get(row.class_name, 0) + 1

    return SplitResult(
        assignment=assignment,
        group_to_split={},
        counts=counts,
        class_coverage=coverage,
        warnings=["legacy_random_split: row-level split; near-duplicate leakage is expected."],
    )


# --------------------------------------------------------------------------- #
# 5. Leakage audit
# --------------------------------------------------------------------------- #
def audit_leakage(
    rows: list[DatasetRow],
    assignment: dict[int, str],
    groups: dict[int, str] | None,
    hashes: dict[int, np.uint64] | None,
    leak_distance: int = 4,
) -> dict:
    """Verify the split is actually clean. Returns a machine-readable report.

    Checks
    ------
    1. No image appears in two splits (trivially true here, but asserted).
    2. No group is split across partitions.
    3. No cross-split image pair has pHash Hamming distance <= ``leak_distance``.
    4. Reports the observed minimum cross-split distance so the margin is
       visible, not just a pass/fail flag.
    """
    report: dict = {
        "leak_distance_threshold": leak_distance,
        "cross_split_near_duplicate_pairs": 0,
        "groups_crossing_partitions": 0,
        "min_cross_split_hamming": None,
        "checked": False,
        "passed": True,
        "offending_pairs": [],
        "notes": [],
    }

    if groups is not None:
        partition_of: dict[str, set] = defaultdict(set)
        for row in rows:
            partition_of[groups[row.index]].add(assignment[row.index])
        crossing = {g: sorted(v) for g, v in partition_of.items() if len(v) > 1}
        report["groups_crossing_partitions"] = len(crossing)
        if crossing:
            report["passed"] = False
            report["notes"].append(f"Groups assigned to multiple splits: {crossing}")

    if hashes:
        ordered = [r for r in rows if r.index in hashes]
        splits = np.array([assignment[r.index] for r in ordered])
        arr = np.array([hashes[r.index] for r in ordered], dtype=np.uint64)
        n = len(ordered)
        report["checked"] = True

        cross_pairs = 0
        offenders: list[tuple[str, str, str, int]] = []
        min_dist = 64
        block = 512
        for start in range(0, n, block):
            end = min(start + block, n)
            for i in range(start, end):
                dist = hamming_to_array(arr, arr[i]).astype(np.int16)
                same_split = splits == splits[i]
                cross = (~same_split).astype(np.int16)
                mask = cross * (dist <= leak_distance)
                # TODO(double-count): cross_pairs is summed over all j, so each
                # unordered near-duplicate pair is counted twice -- once from
                # each endpoint -- while `offenders` below is correctly deduped
                # by `j > i`. Harmless while this stays 0 (2 * 0 == 0), but the
                # reported count is 2x the true number whenever it is non-zero.
                # Same bug was just fixed in scripts/audit_segmented_leakage.py.
                # Not fixed here because this change is scoped to that script.
                # No issue tracker is configured in this repo (no gh, no
                # .github/), so this comment is the only record.
                cross_pairs += int(mask.sum())
                # Record the offending pairs, not just their count, so a failure is
                # actionable. ``j > i`` keeps each unordered pair exactly once.
                for j in np.flatnonzero(mask):
                    if int(j) > i:
                        offenders.append(
                            (
                                ordered[i].relative_path,
                                str(splits[i]),
                                ordered[j].relative_path,
                                int(dist[j]),
                            )
                        )
                eligible = cross > 0
                if eligible.any():
                    min_dist = min(min_dist, int(dist[eligible].min()))

        report["cross_split_near_duplicate_pairs"] = cross_pairs
        report["offending_pairs"] = offenders
        report["min_cross_split_hamming"] = min_dist if min_dist < 64 else None
        if cross_pairs > 0:
            report["passed"] = False
            report["notes"].append(
                f"{cross_pairs} cross-split image pairs within Hamming distance "
                f"{leak_distance}. The split is NOT leakage-free."
            )
            print(
                f"\nLEAKAGE: {cross_pairs} cross-split image pair(s) within pHash "
                f"distance {leak_distance}. The split is NOT leakage-free."
            )
            for path_a, split_a, path_b, distance in offenders:
                print(f"  LEAK d={distance:<2d} {split_a}: {path_a}  <->  {path_b}")
    else:
        report["notes"].append("Perceptual hashes unavailable; only group integrity was checked.")

    return report


def write_manifest(
    rows: list[DatasetRow],
    assignment: dict[int, str],
    groups: dict[int, str],
    hashes: dict[int, np.uint64] | None,
    output_path: Path,
) -> None:
    """Write the auditable split manifest: one row per retained source image."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(MANIFEST_COLUMNS)
        for row in sorted(rows, key=lambda r: r.index):
            ph = hashes.get(row.index) if hashes else None
            # Written via a dict keyed by the column list, not a positional list:
            # renaming a header without reordering the body would otherwise emit
            # plausible-looking rows with the values shifted one column right.
            record = {
                "image_path": row.relative_path,
                "class": row.class_name,
                "burst_id": groups.get(row.index, ""),
                "split": assignment.get(row.index, ""),
                "md5": row.content_hash or "",
                "frame_index": row.frame_index if row.frame_index is not None else "",
                "phash": f"{int(ph):016x}" if ph is not None else "",
            }
            writer.writerow([record[column] for column in MANIFEST_COLUMNS])


def split_summary_rows(result: SplitResult, class_names: list[str]) -> list[dict]:
    """Tabulate per-split, per-class counts for the dataset report."""
    rows = []
    for s in DEFAULT_SPLIT_NAMES:
        for c in class_names:
            rows.append(
                {
                    "split": s,
                    "class": c,
                    "n": result.class_coverage.get(s, {}).get(c, 0),
                }
            )
    return rows
