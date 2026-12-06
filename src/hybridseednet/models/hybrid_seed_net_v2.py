"""HybridSeedNet v2: multi-tap MobileNetV2 with a gated shape/texture fusion.

Motivation
----------
v1 is a MobileNetV2 backbone, one CBAM block on the final 7x7 map, and an MLP head.
Its ablation never beat the full model, which is a warning sign that the added
machinery was not pulling its weight.  v2 is a deliberate restructuring around
what this dataset actually is: **3303 images, 8 classes, 55 indivisible capture
groups**.  A dataset that small and that clustered cannot support a very deep
head, so capacity is spent on where the signal is rather than on width.

Streams
-------
1. **Shape stream** - MobileNetV2, ImageNet-initialised, tapped at two depths
   (typically 96ch@14x14 and 1280ch@7x7).  The early tap is retained because at
   7x7 a seed occupies only a few cells, so deep features have already lost the
   lesion detail that distinguishes the classes.
2. **Texture stream** - a :class:`~hybridseednet.models.layers.TexturePyramid`
   on the deep tap, producing global mean/std plus learned local statistics.
3. **Global branch** - a :class:`~hybridseednet.models.layers.GlobalContextBranch`
   bottleneck over the globally pooled deep tap, giving the head an image-level
   view (colour cast, background uniformity, seed coverage) that the local
   texture statistics do not carry.

Fusion
------
Taps are resampled to a common resolution and combined by
:class:`~hybridseednet.models.layers.GatedMultiScaleFusion`, which predicts a
per-pixel gate.  Unlike v1, the network can therefore decide *per location*
whether shape or texture is the better evidence.  The texture and global
streams are vectors and are concatenated into the head rather than gated.

Ablation switches
-----------------
Every architectural and training claim is toggleable from config, so the ablation
study is an honest measurement rather than a narrative.  The eight removal axes
are ``use_multi_tap``, ``use_texture_stream``, ``use_global_branch``,
``use_gated_fusion``, ``use_cbam``, ``use_mish``, ``use_dual_head`` and
``label_smoothing``; see ``model.v2`` in ``configs/default.yaml`` and
``hybridseednet.training.ablation``.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

from hybridseednet.models.layers import (
    CBAM,
    DepthwiseSeparableBlock,
    DualHead,
    GatedMultiScaleFusion,
    GlobalContextBranch,
    Mish,
    TexturePyramid,
)

# (feature index in mobilenet_v2.features, output channels) for the two taps used.
# Verified against torchvision's MobileNetV2 for a 224x224 input:
#   idx 13 -> 96 ch  @ 14x14 (stride 16)  — lesion detail still spatially intact
#   idx 18 -> 1280 ch @ 7x7  (stride 32)  — what v1 saw
# The shallow tap is the point of v2: at 7x7 a single seed covers only a few
# cells, so v1's features had already discarded the fine detail that separates
# these eight classes.
DEFAULT_TAPS: tuple[tuple[int, int], ...] = ((13, 96), (18, 1280))


class HybridSeedNetV2(nn.Module):
    def __init__(
        self,
        num_classes: int,
        taps: tuple[tuple[int, int], ...] = DEFAULT_TAPS,
        use_multi_tap: bool = True,
        freeze_layers: int = 10,
        use_texture_stream: bool = True,
        texture_features: int = 256,
        texture_local_channels: int = 64,
        use_global_branch: bool = True,
        global_features: int = 128,
        global_hidden: int = 256,
        use_gated_fusion: bool = True,
        fusion_mode: str | None = None,
        fusion_channels: int = 256,
        use_cbam: bool = True,
        cbam_reduction_ratio: int = 16,
        cbam_spatial_kernel: int = 7,
        use_mish: bool = True,
        use_dual_head: bool = True,
        dropout: float = 0.4,
        head_hidden: int = 512,
        pretrained: bool = True,
    ):
        super().__init__()
        if not use_multi_tap:
            # Ablation control: drop the shallow tap and keep only the deepest,
            # which is what v1 effectively saw.
            taps = (taps[-1],)
        self.taps = tuple(sorted(taps))
        self.use_texture_stream = use_texture_stream
        self.use_global_branch = use_global_branch
        self.use_cbam = use_cbam
        self.use_dual_head = use_dual_head
        if fusion_mode is not None:
            if fusion_mode != "gated":
                raise ValueError(
                    "pass use_gated_fusion=False for the sum/concat ablation controls; "
                    f"fusion_mode={fusion_mode!r} is not a valid way to request it"
                )
            use_gated_fusion = True
        self.fusion_mode = "gated" if use_gated_fusion else "sum"

        weights = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        base = mobilenet_v2(weights=weights)
        self.features = base.features

        self._validate_taps(self.features, self.taps)

        for i, layer in enumerate(self.features):
            if i < freeze_layers:
                for param in layer.parameters():
                    param.requires_grad = False

        act = Mish if use_mish else nn.ReLU

        # --- stream A: shape taps ---------------------------------------------
        # Only the *shallow* tap gets a residual refinement block. The deep tap is
        # already 1280ch and the fusion's 1x1 aligner projects it to
        # ``fusion_channels`` immediately, so a full-width block there would add
        # ~3.3M parameters that are immediately discarded by that projection. The
        # shallow tap is cheap (96ch) and is where locality actually needs help.
        self.tap_blocks = nn.ModuleList(
            [
                DepthwiseSeparableBlock(c, c, expand_ratio=1, act=act, use_residual=True)
                for _, c in self.taps[:-1]
            ]
        )
        self.tap_channels = [c for _, c in self.taps]

        # --- stream B: texture ------------------------------------------------
        deep_channels = self.taps[-1][1]
        if use_texture_stream:
            self.texture = TexturePyramid(
                deep_channels,
                out_features=texture_features,
                local_channels=texture_local_channels,
                act=act,
            )
        else:
            self.texture = None

        # --- stream C: global context ----------------------------------------
        # Sits on the deep tap alongside the texture stream: an image-level
        # descriptor for the head, not another map for the fusion to gate over.
        if use_global_branch:
            self.global_branch = GlobalContextBranch(
                deep_channels,
                out_features=global_features,
                hidden=global_hidden,
                dropout=dropout,
                use_mish=use_mish,
            )
        else:
            self.global_branch = None

        # --- fusion -----------------------------------------------------------
        if use_texture_stream:
            # The texture stream is a vector, so it is expanded back to a map at
            # the fusion resolution and concatenated as a third input.
            self.texture_expand = nn.Sequential(
                nn.Linear(texture_features, fusion_channels), act()
            )
            fusion_inputs = self.tap_channels + [fusion_channels]
            head_features = fusion_channels
        else:
            self.texture_expand = None
            fusion_inputs = list(self.tap_channels)
            head_features = fusion_channels

        self.fusion = GatedMultiScaleFusion(
            fusion_inputs, fusion_channels, mode=self.fusion_mode, act=act
        )
        if use_texture_stream:
            head_features += texture_features
        if use_global_branch:
            head_features += global_features

        if use_cbam:
            self.cbam = CBAM(
                in_channels=fusion_channels,
                reduction_ratio=cbam_reduction_ratio,
                spatial_kernel=cbam_spatial_kernel,
            )

        # --- head -------------------------------------------------------------
        self.head = DualHead(
            head_features,
            num_classes,
            hidden=head_hidden,
            dropout=dropout,
            use_mish=use_mish,
            mode="dual" if use_dual_head else "single",
        )
        self._cbam_enabled = use_cbam

    @staticmethod
    def _validate_taps(features, taps) -> None:
        """Fail loudly on tap indices/channels that do not match the backbone.

        A mismatched channel count otherwise surfaces as a confusing
        ``expected input to have N channels, but got M`` deep inside a conv.
        """
        actual: dict[int, int] = {}
        with torch.no_grad():
            probe = torch.zeros(1, 3, 224, 224)
            for i, layer in enumerate(features):
                probe = layer(probe)
                actual[i] = probe.shape[1]
        n_layers = len(features)
        for idx, channels in taps:
            if idx < 0 or idx >= n_layers:
                raise ValueError(
                    f"tap index {idx} is outside the MobileNetV2 feature list "
                    f"(0..{n_layers - 1})"
                )
            if actual[idx] != channels:
                raise ValueError(
                    f"tap {idx} is declared as {channels} channels but the backbone "
                    f"produces {actual[idx]}. Update DEFAULT_TAPS/model.v2 for this "
                    f"torchvision version."
                )

    def _forward_features(
        self, x: torch.Tensor
    ) -> tuple[list[torch.Tensor], torch.Tensor | None, torch.Tensor | None]:
        """Run the backbone, collecting the requested taps and the side streams."""
        tap_by_index = dict(self.taps)
        last_tap = self.taps[-1][0]
        collected: dict[int, torch.Tensor] = {}
        texture_vec = None
        global_vec = None
        shallow_i = 0

        for i, layer in enumerate(self.features):
            x = layer(x)
            if i in tap_by_index:
                if i == last_tap:
                    collected[i] = x
                    # Both side streams read the deep tap: it is the one tap that
                    # is always present, so neither depends on the shallow tap.
                    if self.texture is not None:
                        texture_vec = self.texture(x)
                    if self.global_branch is not None:
                        global_vec = self.global_branch(x)
                else:
                    collected[i] = self.tap_blocks[shallow_i](x)
                    shallow_i += 1

        ordered = [collected[i] for i, _ in self.taps]
        return ordered, texture_vec, global_vec

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        taps, texture_vec, global_vec = self._forward_features(x)

        # Resample every tap to the deepest tap's resolution; the deepest is
        # already correct so it is skipped to avoid a pointless interpolation.
        # Order matches the tap_blocks/align_modules built in __init__, so the
        # per-tap 1x1 aligners stay in the same order as the taps themselves.
        size = taps[-1].shape[-2:]
        feats: list[torch.Tensor] = []
        for tap in taps:
            if tuple(tap.shape[-2:]) != tuple(size):
                tap = F.interpolate(tap, size=size, mode="bilinear", align_corners=False)
            feats.append(tap)

        if self.texture is not None and texture_vec is not None:
            b = taps[-1].shape[0]
            expanded = self.texture_expand(texture_vec).view(b, -1, 1, 1)
            expanded = expanded.expand(-1, -1, size[0], size[1])
            feats.append(expanded)

        merged = self.fusion(feats)
        if self._cbam_enabled:
            merged = self.cbam(merged)

        pooled = F.adaptive_avg_pool2d(merged, 1).flatten(1)
        extras = [t for t in (texture_vec, global_vec) if t is not None]
        if extras:
            pooled = torch.cat([pooled, *extras], dim=1)
        return self.head(pooled)

    def unfreeze_all(self) -> None:
        for param in self.features.parameters():
            param.requires_grad = True

    def count_parameters(self) -> tuple[int, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable

    @classmethod
    def from_config(cls, cfg, num_classes: int) -> "HybridSeedNetV2":
        v2 = cfg.model.v2
        return cls(
            num_classes=num_classes,
            use_multi_tap=v2.use_multi_tap,
            freeze_layers=cfg.model.freeze_layers,
            use_texture_stream=v2.use_texture_stream,
            texture_features=v2.texture_features,
            texture_local_channels=v2.texture_local_channels,
            use_global_branch=v2.use_global_branch,
            global_features=v2.global_features,
            global_hidden=v2.global_hidden,
            use_gated_fusion=v2.use_gated_fusion,
            fusion_channels=v2.fusion_channels,
            use_cbam=v2.use_cbam,
            cbam_reduction_ratio=cfg.model.cbam_reduction_ratio,
            cbam_spatial_kernel=cfg.model.cbam_spatial_kernel,
            use_mish=v2.use_mish,
            use_dual_head=v2.use_dual_head,
            dropout=cfg.model.dropout1,
            head_hidden=cfg.model.head_hidden,
            pretrained=cfg.model.pretrained,
        )
