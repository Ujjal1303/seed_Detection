"""HybridSeedNet: MobileNetV2 backbone + CBAM attention + Mish classifier head.

Architecture:
    Block 1 — MobileNetV2 backbone (pretrained on ImageNet)
    Block 2 — CBAM attention (channel + spatial)
    Block 3 — Mish activation throughout the classifier head
    Block 4 — Classifier head: 1280 -> 512 -> 256 -> num_classes
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

from hybridseednet.models.layers import CBAM, Mish

BACKBONE_OUT_CHANNELS = 1280


class HybridSeedNet(nn.Module):
    def __init__(
        self,
        num_classes: int,
        freeze_layers: int = 10,
        use_cbam: bool = True,
        cbam_reduction_ratio: int = 16,
        cbam_spatial_kernel: int = 7,
        use_mish: bool = True,
        dropout1: float = 0.4,
        dropout2: float = 0.2,
        pretrained: bool = True,
    ):
        super().__init__()
        self.use_cbam = use_cbam

        weights = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        base = mobilenet_v2(weights=weights)

        for i, layer in enumerate(base.features):
            if i < freeze_layers:
                for param in layer.parameters():
                    param.requires_grad = False

        self.backbone = base.features  # outputs (B, 1280, 7, 7)

        if use_cbam:
            self.cbam = CBAM(
                in_channels=BACKBONE_OUT_CHANNELS,
                reduction_ratio=cbam_reduction_ratio,
                spatial_kernel=cbam_spatial_kernel,
            )

        act = (lambda: Mish()) if use_mish else (lambda: nn.ReLU(inplace=True))

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.BatchNorm1d(BACKBONE_OUT_CHANNELS),
            nn.Dropout(p=dropout1),
            nn.Linear(BACKBONE_OUT_CHANNELS, 512),
            act(),
            nn.BatchNorm1d(512),
            nn.Dropout(p=dropout2),
            nn.Linear(512, 256),
            act(),
            nn.BatchNorm1d(256),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        if self.use_cbam:
            features = self.cbam(features)
        return self.classifier(features)

    def unfreeze_all(self) -> None:
        """Unfreeze all backbone layers for full fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True

    def count_parameters(self) -> tuple[int, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable

    @classmethod
    def from_config(cls, cfg, num_classes: int) -> "HybridSeedNet":
        m = cfg.model
        return cls(
            num_classes=num_classes,
            freeze_layers=m.freeze_layers,
            use_cbam=m.use_cbam,
            cbam_reduction_ratio=m.cbam_reduction_ratio,
            cbam_spatial_kernel=m.cbam_spatial_kernel,
            use_mish=m.use_mish,
            dropout1=m.dropout1,
            dropout2=m.dropout2,
            pretrained=m.pretrained,
        )
