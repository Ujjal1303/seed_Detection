# Architecture as implemented (HybridSeedNet v2)

The project prompt that drove this rebuild is not in the repository. What survives
of it is quoted in `docs/DATASET.md`'s sibling history and in the opencode session
`ses_f18306c46ffeLat19Z3Q0TpWc7` ("HybridSeedNet dedup and burst-aware splits"), whose
first user message quoted items 1, 2 and 4 verbatim. Item 3 — the fusion design, the
core of the "hybrid" claim — was only ever quoted in a follow-up, and **it did not
match the code**. The reworded version below describes what the code actually does.

The original item 3 and its five conflicts are recorded at the bottom, so a reviewer
holding the original prompt can see exactly what changed and why.

Every number below is asserted by `tests/test_models.py::TestV2ForwardShapes`, so if
the implementation moves, this file fails rather than quietly going stale.

---

## Step 3 (reworded): fusion

Resample every input to the deepest tap's resolution, **7×7**, with bilinear
interpolation. There are three inputs:

| input | shape as produced | shape entering fusion |
|---|---|---|
| shallow MobileNetV2 tap (`features[13]`, stride 16) | 96 × 14 × 14 | 96 × 7 × 7 |
| deep MobileNetV2 tap (`features[18]`, stride 32) | 1280 × 7 × 7 | 1280 × 7 × 7 |
| `TexturePyramid` descriptor on the deep tap | 256-d vector | 256 × 7 × 7 |

The texture vector is broadcast back to a map by a single `Linear(256 → 256)` and
expanded across 7×7. It is a constant map, which is deliberate: the texture stream
contributes an image-level statistic, and the spatial information it would have
contributed at 14×14 was already discarded when the descriptor was pooled.

Each of the three inputs is aligned **independently** by `1×1 conv (no bias) →
BatchNorm → Mish` to a common width of `fusion_channels = 256`, giving three
256 × 7 × 7 maps. Nothing is concatenated at full width: the 1280-channel deep tap
never meets a 960-channel tensor.

The gate is **per-pixel and per-channel**, not a global multiplier:

- **Spatial gate** — `1×1 conv (768 → 64) → BN → Mish → 3×3 conv (64 → 256) → BN →
  sigmoid`, computed from the concatenation of the three aligned maps. It is applied
  *before* the summation, multiplicatively, to each map separately:

  ```
  merged = Σ_i (g_spatial ⊙ aligned_i)
  ```

  So the network learns *where* to trust shape over texture, not merely how much of
  each to trust globally.

- **Channel gate** — `1×1 conv (256 → 64) → BN → Mish → 1×1 conv (64 → 256) → BN →
  sigmoid`, applied to the merged map *after* the summation:

  ```
  out = merged × g_channel(merged)
  ```

The fused output is **256 × 7 × 7** and goes to `CBAM` (channel attention, then
spatial attention, both sigmoid-gated, shape-preserving). The head then sees
**640 = 256** (global average pool of the fused map) **+ 256** (texture) **+ 128**
(global context), followed by `BatchNorm → Dropout → 640→512 → Mish → BatchNorm →
512→classes`, with a second identical head summed in at inference in `dual` mode.

Two design points worth stating explicitly in a methodology section:

- The texture and global descriptors are **concatenated into the head, not gated**.
  After pooling they have no spatial extent left for a gate to act over, and a
  `GlobalContextBranch` costs ~0.36M parameters against the ~3.3M a full-width
  residual block at the deep tap would.
- Only the **shallow** 96-channel tap gets a residual refinement block
  (`DepthwiseSeparableBlock`, `expand_ratio=1`). A full-width block on the 1280-channel
  tap would add ~3.3M parameters that the fusion's 1×1 aligner discards immediately.

The `gated_fusion` ablation axis compares this against a **plain sum of the same
aligned maps** (`mode="sum"`), holding the aligners and every other parameter fixed.
It is not a comparison against the residual form described below.

---

## What the original Step 3 said, and where it was wrong

| Original Step 3 | The code does |
|---|---|
| Stream A: 14×14 at "~320" channels, 640-channel output | two taps: 96ch @ 14×14 (`features[13]`) and 1280ch @ 7×7 (`features[18]`) |
| Stream B: a 14×14 pre-pooling map projected to 320 channels | `TexturePyramid` reads the **7×7** deep tap and emits a **256-d vector**; no 14×14 texture map exists |
| Concat 640 + 320 → 960 channels at 14×14 | each input aligned by 1×1 conv to 256, fused at **7×7** |
| `x = x * (1 + channel_gate * spatial_gate)` | spatial gate applied **pre**-sum, channel gate **post**-sum, plain multiplication — no `1 +` residual, and not a product of the two gates (`layers.py:312-314`) |
| 960→512 classifier layer | head is **640→512** |

The one part that did match: `ChannelAttention` (`layers.py:19-42`) is exactly the
global avg+max pool → shared MLP → sigmoid pattern the original described.

Implementing the original Step 3 as written would have meant a second spatial stream
at 14×14, a 960-channel fusion, and a different gate. That changes the model, voids
the 4.87M parameter count, and desynchronises every ablation already run under
`outputs/`. `tests/test_models.py::TestFusionGateSemantics` pins the implemented form
so it cannot drift back.
