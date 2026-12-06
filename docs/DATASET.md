# Dataset: what this data can and cannot answer

All numbers below were measured on the source manifest at
`dataset/dataset.csv` (3376 rows) with the code in `src/hybridseednet/data/`.
Nothing here is estimated or carried over from a previous run.

## 1. The single most important fact

**Each class comes from exactly one source directory, and each directory is a
single recording.** Class label is derived from the image's parent directory, so
"one of the 8 classes" and "one of the 8 videos" are the same thing.

| source directory | class | images | frame range |
|---|---|---:|---|
| `License/Kumra/Bad` | `License_Kumra_Bad` | 153 | 2026–8436 |
| `License/Kumra/Good` | `License_Kumra_Good` | 559 | 679–8539 |
| `License/Usta/Bad` | `License_Usta_Bad` | 506 | 2809–8338 |
| `License/Usta/Good` | `License_Usta_Good` | 660 | 73–8608 |
| `Unlicense/Kumra/Bad` | `Unlicense_Kumra_Bad` | 72 | 8841–8918 |
| `Unlicense/Kumra/Good` | `Unlicense_Kumra_Good` | 664 | 1954–8830 |
| `Unlicense/Usta/Bad` | `Unlicense_Usta_Bad` | 121 | 8919–9049 |
| `Unlicense/Usta/Good` | `Unlicense_Usta_Good` | 568 | 1433–8771 |

This is checked automatically at the start of every preprocessing run
(`audit_source_structure`), and the run logs a warning when it holds.

### What follows from it

- The dataset is **3303 frames drawn from 8 videos**, not 3303 independent
  observations. The effective sample size for any claim about generalisation is
  **8**, and the per-image bootstrap confidence intervals in
  `training/metrics.py` are therefore far too narrow — they treat correlated
  frames as independent draws.
- A grouped split can only be a **within-video temporal split**. Train, val and
  test all draw from the same recording for every class. Leakage control can stop
  near-duplicate frames straddling a boundary; it cannot make the partitions
  independent, because there is no second video to draw from.
- A model can score highly by identifying the recording — background, table,
  lighting, camera angle, photographer — instead of the seed's license or quality.
  The 8 labels are perfectly predictable from the video identity.
- Therefore: **a test score on this dataset is not evidence that the model
  recognises seed quality.** It is evidence that the model discriminates frames
  within 8 known videos. Any write-up must say so.

The honest framing for the project is *"within-video discrimination on 8
recordings"*, not *"seed type and quality classification"*.

### What would fix it

A video-disjoint split needs at least two recordings per class, and ideally a
held-out recording per class that never appears in training. With the current
data that is impossible. Collecting 8–16 more videos (2–3 per class) is the
highest-value next step by a wide margin — it would change what the whole
project can claim far more than any architecture change.

## 2. Cleaning funnel

Measured end to end, reproducible with `hsn-preprocess`:

| stage | rows |
|---|---:|
| source manifest | 3376 |
| missing from disk | 3 |
| exact MD5 duplicates removed | 70 |
| **usable after cleaning** | **3303** |
| failed image conversion | 0 |
| **rows in the written manifest** | **3303** |

The 70 removed rows fall into 70 groups, and every one of those groups is a
**conflicting-label group**: identical file content appearing under two different
class labels. Dropping them is the only defensible policy, since there is no way
to tell which label is right. `outputs/reports/dedup_report.csv` lists each one.

`outputs/reports/leakage_audit.csv` records this funnel explicitly
(`rows_in_source_manifest`, `rows_usable_after_cleaning`, `rows_in_manifest`,
`rows_dropped_during_conversion`) so the audit file cannot silently disagree with
the manifest that was actually written.

## 3. Near-duplicate structure

pHash (DCT, 64-bit) pair counts over the 3303 usable images:

| Hamming distance | pairs | largest transitive block |
|---|---:|---:|
| ≤ 1 | 9 | 300 |
| ≤ 2 | 141 | 604 |
| ≤ 3 | 141 | 604 |
| ≤ 4 | 510 | 1245 |
| ≤ 5 | 510 | 1245 |

**Transitive closure percolates.** At threshold ≤ 4 the 510 pairs chain 2336 of
3303 images (71%) into a single connected block. Treating pHash ≤ 4 as a hard
"these are the same image" rule therefore does not produce groups — it produces
one giant group and no split at all.

`max_frame_gap` also percolates: at gap 1 there are 70 frame bursts, at gap 3
only 17. The dataset is five dense bursts (153–664 frames) plus a few small
ones.

### Near-duplicate auditing happens before segmentation, only

Everything above is measured on full frames. After segmentation the near-dup
check cannot be evaluated at all, and the audit reports that rather than
routing around it. Measured on all 3300 segmented images:

| hashing source | min cross-split Hamming | pairs at d≤5 |
|---|---:|---:|
| full frame, pre-segmentation (`leakage_audit.csv`) | 6 | 0 |
| tight crop (current) | 0 | 327 |
| tight crop upscaled to ≥300px | 0 | 316 |
| tight crop padded onto black to ≥300px | 0 | 707 |
| full frame AND seed mask, at 1000px | 0 | 54,801 |

The reason is that segmentation canonicalises every image to "the seed, centred,
on black", which deletes the surface, lighting gradient and framing that pHash
was measuring. The original audit passes at min distance 6 because the
background is the dominant discriminative content.

Calibrating the instrument against burst identity makes it explicit — bursts are
frames of one recording, so they are the closest pairs that exist by
construction:

| descriptor | within-burst p50 | cross-split p50 | cross-split min |
|---|---:|---:|---:|
| crop pHash (Hamming) | 26.0 | 26.0 | 0 |
| HSV colour histogram (L2) | 0.111 | 0.163 | 0.006 |
| intensity moments (L2) | 443 | 519 | 44 |

For the crop pHash the within-burst median *equals* the cross-split median, and
99.9994% of cross-split pairs are closer than the worst within-burst pair. The
descriptor is uncorrelated with burst identity, not merely noisy, so no
threshold on it can detect a leak. `separates_bursts,False` in
`outputs/reports/leakage_audit_segmented_crops.csv` records this.

Consequently:

- `outputs/reports/leakage_audit_segmented.csv` reports `split_structure_passed,True`
  (no burst crosses a partition; zero split/class drift vs the manifest) and
  `audit_passed,False`, because the pHash check is not evaluable on crops. A full
  pass is never claimed. Its funnel rows are carried forward from
  `leakage_audit.csv` and extended with `rows_dropped_during_segmentation,3`
  (3303 → 3300; those 3 remain dropped and uncounted anywhere).
- Near-duplicate auditing for this dataset is the pre-segmentation audit.
- A "both crops ≥300px" stratification of the crops shows 0 violations. That is
  a property of the subset that was selected, not evidence that small crops
  cause the collisions — upscaling them does not change the outcome.

Two caveats on what segmentation does and does not buy. It should reduce the
confound in §1, since the background cues a model could exploit to identify the
recording session are removed. It does **not** resolve the underlying problem:
the crops are still frames of 8 videos, so the limitations section must state
that regardless of what the leakage audit reports.

## 4. The legacy random split was leaky

`data.split_strategy=legacy_random` is retained **only** to measure this. It is
row-level stratified random split, the protocol behind the historical results.
Reproduced with `training.seeds[0] = 42` over the cleaned 3303 rows:

| check | result |
|---|---|
| split sizes | 2642 / 330 / 331 |
| cross-split pairs at pHash ≤ 4 | **370** |
| cross-split pairs at pHash ≤ 8 | 3230 |
| cross-split pairs at pHash ≤ 10 | 7766 |
| **minimum cross-split Hamming distance** | **0** |
| test images with a train frame at gap ≤ 1 | 317 / 331 (95.8%) |
| test images with a train frame at gap ≤ 3 | 331 / 331 (100%) |

A minimum cross-split distance of **0** means images that are visually identical
sit on opposite sides of the split. Combined with 100% of test images having a
train neighbour within 3 frames, the historical headline numbers are inflated by
an unmeasurable amount and cannot be compared against anything.

## 5. The grouped split actually used

`data.split_strategy=grouped`, threshold 4:

1. Assign frame bursts (`max_frame_gap=1`) → 70 bursts.
2. Attach images across bursts when their pHash ≤ 4 → 70 merged groups.
3. Detect residual near-duplicates across the merged groups and **coalesce whole
   groups** until no cross-group near-duplicate remains → **55 super-groups**.
   Coalescing whole groups (never clipping an edge) is what makes the audit
   provably clean.
4. Simulated annealing over group-to-split assignment, 200k steps × 20 restarts,
   with an explicit per-class starvation penalty.

Result, deterministic for a fixed seed:

| split | images | share |
|---|---:|---:|
| train | 2556 | 77.4% |
| val | 326 | 9.9% |
| test | 421 | 12.7% |

| check | result |
|---|---|
| groups crossing partitions | 0 |
| cross-split pairs at pHash ≤ 4 | 0 |
| **minimum cross-split Hamming distance** | **6** |
| classes present in all three splits | yes |

Per-class counts (`split_summary.csv`):

| class | train | val | test |
|---|---:|---:|---:|
| `License_Kumra_Bad` | 71 | 28 | 54 |
| `License_Kumra_Good` | 345 | 82 | 132 |
| `License_Usta_Bad` | 345 | 77 | 84 |
| `License_Usta_Good` | 603 | **27** | **30** |
| `Unlicense_Kumra_Bad` | 52 | 13 | 7 |
| `Unlicense_Kumra_Good` | 601 | **26** | 37 |
| `Unlicense_Usta_Bad` | 51 | 43 | 27 |
| `Unlicense_Usta_Good` | 488 | 30 | 50 |

Known weaknesses, all recorded in `split_warnings.txt`:

- `License_Usta_Good` val/test and `Unlicense_Kumra_Good` val are well under their
  10% targets. With 55 indivisible groups these cannot be fixed by resampling —
  a group is 300–600 frames and cannot be split.
- The dominant super-group is 1245 images (38% of the dataset) and must sit
  wholly in train, because it holds all six of the largest classes. This is what
  forces the exact 77.4/9.9/12.7 split instead of 80/10/10.
- A 421-image test split means **one image is 0.24%**, and `Unlicense_Kumra_Bad`
  has 7 test images. Per-class recall on that class has a standard error of
  roughly 18 percentage points. This is why the protocol uses three seeds and
  bootstrap intervals, and why differences smaller than about one std are not
  reported as wins.

## 6. Why the test split cannot be made video-disjoint

Given section 1, there is no assignment of 55 groups across 3 splits that is
video-disjoint, because all groups of a class come from the same video. The
grouped split is the strongest available control: it guarantees no near-duplicate
frames straddle a boundary. It does not, and cannot, make the partitions
independent.
