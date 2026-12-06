"""Building blocks for HybridSeedNet: Mish activation and CBAM attention."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Mish(nn.Module):
    """Mish activation: f(x) = x * tanh(softplus(x)).

    Smooth and non-monotonic, avoids the "dying neuron" issue of ReLU/ReLU6.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.tanh(F.softplus(x))


class ChannelAttention(nn.Module):
    """CBAM channel attention: learns WHICH feature channels matter.

    Input:  (B, C, H, W)
    Output: (B, C, 1, 1) channel weights in [0, 1]
    """

    def __init__(self, in_channels: int, reduction_ratio: int = 16):
        super().__init__()
        mid = max(1, in_channels // reduction_ratio)
        self.shared_mlp = nn.Sequential(
            nn.Linear(in_channels, mid),
            nn.ReLU(inplace=True),
            nn.Linear(mid, in_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        avg = x.mean(dim=[2, 3])
        mx = x.amax(dim=[2, 3])
        avg_out = self.shared_mlp(avg)
        max_out = self.shared_mlp(mx)
        mc = torch.sigmoid(avg_out + max_out)
        return mc.view(b, c, 1, 1)


class SpatialAttention(nn.Module):
    """CBAM spatial attention: learns WHERE in the feature map matters.

    Input:  (B, C, H, W) — channel-refined features
    Output: (B, 1, H, W) spatial weights in [0, 1]
    """

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = x.mean(dim=1, keepdim=True)
        mx = x.amax(dim=1, keepdim=True)
        concat = torch.cat([avg, mx], dim=1)
        return torch.sigmoid(self.conv(concat))


class CBAM(nn.Module):
    """Convolutional Block Attention Module (Woo et al., 2018).

    Applies channel attention followed by spatial attention.
    """

    def __init__(self, in_channels: int, reduction_ratio: int = 16, spatial_kernel: int = 7):
        super().__init__()
        self.channel_att = ChannelAttention(in_channels, reduction_ratio)
        self.spatial_att = SpatialAttention(spatial_kernel)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mc = self.channel_att(x)
        x_c = x * mc
        ms = self.spatial_att(x_c)
        return x_c * ms


class ConvBNAct(nn.Sequential):
    """Conv2d -> BatchNorm2d -> activation, the project's default conv unit."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        groups: int = 1,
        act: type[nn.Module] | None = Mish,
    ):
        padding = kernel_size // 2
        layers: list[nn.Module] = [
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
        ]
        if act is not None:
            layers.append(act())
        super().__init__(*layers)


class DepthwiseSeparableBlock(nn.Module):
    """Inverted-residual block: 1x1 expand -> depthwise kxk -> 1x1 project.

    This is the MobileNetV2 block.  It is reimplemented here (rather than only
    reusing the backbone) because HybridSeedNet-v2 needs residual blocks at
    *several* resolutions after the taps, not just the one resolution the
    backbone provides.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        expand_ratio: int = 4,
        use_residual: bool = True,
        act: type[nn.Module] | None = Mish,
    ):
        super().__init__()
        hidden = in_channels * expand_ratio
        self.use_residual = use_residual and stride == 1 and in_channels == out_channels

        layers: list[nn.Module] = [ConvBNAct(in_channels, hidden, 1, act=act)]
        layers.append(ConvBNAct(hidden, hidden, 3, stride=stride, groups=hidden, act=act))
        # Linear 1x1 projection: no activation, per the original inverted residual.
        layers += [
            nn.Conv2d(hidden, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        ]
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        return x + out if self.use_residual else out


class TexturePyramid(nn.Module):
    """Texture descriptor from a feature map, mixing global and local statistics.

    Seed-disease discrimination is largely a *texture* problem — lesions, speckling
    and husk patterns — so second-order statistics of the feature map carry signal
    that plain stride/pooling discards.  This block builds two descriptors and
    concatenates them:

    * **Global statistics** — channel mean and standard deviation over the whole
      map, i.e. a texture signature that a mean-pool alone cannot express.
    * **Local statistics** — a small learned conv stack applied to the map
      *concatenated with its local standard deviation*, then average-pooled.  The
      conv learns *which* local texture deviations matter, and average pooling
      keeps the result a vector so it can be concatenated with pooled shape
      features.

    Note the local branch deliberately keeps a learned spatial mix: pooling the
    local statistics straight down to a vector would make them nearly identical
    to the global ones, i.e. redundant.

    Output: (B, ``out_features``)
    """

    def __init__(
        self,
        in_channels: int,
        out_features: int = 256,
        local_channels: int = 64,
        local_window: int = 5,
        act: type[nn.Module] = Mish,
    ):
        super().__init__()
        self.local_window = local_window
        # 1x1 mix first: a 3x3 conv directly over the 2*in_channels concatenation
        # would cost ~1.5M parameters for a 1280-channel tap, which is a poor trade
        # at this dataset size. Mixing to ``local_channels`` first and then
        # refining spatially costs ~0.2M for the same receptive field.
        self.local = nn.Sequential(
            nn.Conv2d(in_channels * 2, local_channels, 1, bias=False),
            nn.BatchNorm2d(local_channels),
            act(),
            nn.Conv2d(local_channels, local_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(local_channels),
            act(),
        )
        self.project = nn.Sequential(
            nn.Linear(in_channels * 2 + local_channels, out_features),
            act(),
            nn.BatchNorm1d(out_features),
        )
        self.out_features = out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=[2, 3])
        std = torch.sqrt(x.var(dim=[2, 3], unbiased=False) + 1e-6)
        global_stats = torch.cat([mean, std], dim=1)

        pad = self.local_window // 2
        mu = F.avg_pool2d(x, self.local_window, stride=1, padding=pad, count_include_pad=False)
        mu_sq = F.avg_pool2d(
            (x * x).float(), self.local_window, stride=1, padding=pad, count_include_pad=False
        )
        local_var = (mu_sq - mu * mu).clamp_min(0.0)
        local_std = torch.sqrt(local_var + 1e-6)

        local_feat = self.local(torch.cat([x, local_std], dim=1)).mean(dim=[2, 3])
        return self.project(torch.cat([global_stats, local_feat], dim=1))


class GatedMultiScaleFusion(nn.Module):
    """Fuse feature maps of equal spatial size using learned per-pixel gates.

    The two streams of HybridSeedNet-v2 (shape from the MobileNet taps, texture
    from the pyramid) carry complementary information, but naively concatenating
    or summing them lets whichever stream has the larger activation norm dominate.
    Instead a small conv stack predicts a **spatial gate** per channel, which is
    applied multiplicatively before summation, plus a channel gate afterwards.  The
    network can therefore learn *where* to trust texture over shape rather than
    committing to one branch globally.

    Also supports a straight ``concat`` mode, which is what the ablation uses to
    show that the gate is doing real work rather than the extra parameters.
    """

    def __init__(
        self,
        in_channels: list[int],
        out_channels: int,
        mode: str = "gated",
        reduction: int = 4,
        act: type[nn.Module] = Mish,
    ):
        super().__init__()
        if mode not in ("gated", "sum", "concat"):
            raise ValueError(f"fusion mode must be gated|sum|concat, got {mode!r}")
        self.mode = mode
        self.in_channels = list(in_channels)
        total = sum(in_channels)

        self.align = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(c, out_channels, 1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    act(),
                )
                for c in in_channels
            ]
        )

        if mode == "concat":
            self.out_channels = total
            self.cbam = None
            return

        self.out_channels = out_channels
        mid = max(8, out_channels // reduction)
        if mode == "gated":
            self.spatial_gate = nn.Sequential(
                nn.Conv2d(out_channels * len(in_channels), mid, 1, bias=False),
                nn.BatchNorm2d(mid),
                act(),
                nn.Conv2d(mid, out_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.Sigmoid(),
            )
        self.channel_gate = nn.Sequential(
            nn.Conv2d(out_channels, mid, 1, bias=False),
            nn.BatchNorm2d(mid),
            act(),
            nn.Conv2d(mid, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.Sigmoid(),
        )

    def forward(self, feats: list[torch.Tensor]) -> torch.Tensor:
        if len(feats) != len(self.align):
            raise ValueError(
                f"expected {len(self.align)} feature maps, got {len(feats)}"
            )
        shapes = {tuple(f.shape[-2:]) for f in feats}
        if len(shapes) != 1:
            raise ValueError(
                "GatedMultiScaleFusion requires equal spatial sizes, got "
                f"{sorted(shapes)}. Resample before fusing."
            )
        # Check channels here so a wrong tap width reports itself as a config
        # problem instead of surfacing as a conv shape error deep in a forward.
        for i, (f, expected) in enumerate(zip(feats, self.in_channels)):
            if f.shape[1] != expected:
                raise ValueError(
                    f"feature map {i} has {f.shape[1]} channels but the fusion was "
                    f"built for {expected}. A tap's channel count in the config no "
                    "longer matches the backbone; update model.v2 for this torchvision "
                    "version."
                )

        aligned = [align(f) for align, f in zip(self.align, feats)]

        if self.mode == "concat":
            return torch.cat(aligned, dim=1)
        if self.mode == "sum":
            merged = torch.stack(aligned, dim=0).sum(dim=0)
        else:
            gate = self.spatial_gate(torch.cat(aligned, dim=1))
            merged = (gate * torch.stack(aligned, dim=0)).sum(dim=0)
        return merged * self.channel_gate(merged)


class DualHead(nn.Module):
    """Two classification heads sharing features, summed at inference.

    A plain single softmax forces one head to serve all eight classes.  Splitting
    into a ``primary`` and an ``auxiliary`` head gives the network an independent
    gradient signal per head, which is a cheap regulariser at this dataset size
    (3303 images is small for a 1280-channel MobileNet feature).

    ``forward`` returns the **sum of logits**, matching standard single-head
    behaviour at train time while keeping both heads' parameters in play.

    ``mode`` selects the ablation control:
      ``dual``   two independent heads (the proposed design)
      ``single`` one head
      ``shared`` two heads forced to identical weights, which isolates the effect
                 of *having* two heads from the effect of them being independent
    """

    def __init__(
        self,
        in_features: int,
        num_classes: int,
        hidden: int = 512,
        dropout: float = 0.4,
        use_mish: bool = True,
        mode: str = "dual",
    ):
        super().__init__()
        if mode not in ("dual", "single", "shared"):
            raise ValueError(f"head mode must be dual|single|shared, got {mode!r}")
        self.mode = mode
        act = Mish if use_mish else nn.ReLU

        def make_head() -> nn.Sequential:
            return nn.Sequential(
                nn.BatchNorm1d(in_features),
                nn.Dropout(p=dropout),
                nn.Linear(in_features, hidden),
                act(),
                nn.BatchNorm1d(hidden),
                nn.Linear(hidden, num_classes),
            )

        self.primary = make_head()
        if mode == "shared":
            # Load the same initial weights so the two heads really are identical
            # (in forward) as well as identical in shape.
            self.auxiliary = make_head()
            self.auxiliary.load_state_dict(self.primary.state_dict())
        else:
            self.auxiliary = make_head() if mode == "dual" else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.primary(x)
        if self.auxiliary is None:
            return logits
        return logits + self.auxiliary(x)


class GlobalContextBranch(nn.Module):
    """Whole-image descriptor used as a third, cheap stream beside shape and texture.

    The texture stream captures *local* second-order statistics; the head also
    needs a low-frequency, image-level signal — overall colour cast, background
    uniformity, how much of the frame the seed occupies.  A single global average
    pool followed by a bottleneck MLP is the cheapest way to give the head that
    view, and it costs ~0.36M parameters rather than the ~3.3M a full-width
    residual block at the deep tap would.

    The output is a vector, so the head concatenates it rather than treating it
    as another map to be fused (there is no spatial information left to gate on).
    """

    def __init__(
        self,
        in_channels: int,
        out_features: int = 128,
        hidden: int = 256,
        dropout: float = 0.0,
        use_mish: bool = True,
    ):
        super().__init__()
        act = Mish if use_mish else nn.ReLU
        layers: list[nn.Module] = [
            nn.Linear(in_channels, hidden),
            act(),
        ]
        if dropout > 0:
            layers.append(nn.Dropout(p=dropout))
        layers.append(nn.Linear(hidden, out_features))
        layers.append(nn.BatchNorm1d(out_features))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Accept either a 4-D feature map (N,C,H,W) or an already pooled vector.
        if x.dim() == 4:
            x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        elif x.dim() != 2:
            raise ValueError(f"expected a 2-D vector or 4-D map, got shape {tuple(x.shape)}")
        return self.mlp(x)
