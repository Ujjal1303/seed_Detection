"""Flexible model variant used for the ablation study — toggles CBAM and Mish
independently so each component's contribution can be measured in isolation."""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

from hybridseednet.models.layers import CBAM, Mish

BACKBONE_OUT_CHANNELS = 1280

ABLATION_CONFIGS = [
    {"name": "Model A: MobileNetV2 only", "use_cbam": False, "use_mish": False},
    {"name": "Model B: + Mish (no CBAM)", "use_cbam": False, "use_mish": True},
    {"name": "Model C: + CBAM (no Mish)", "use_cbam": True, "use_mish": False},
    {"name": "Model D: Full HybridSeedNet", "use_cbam": True, "use_mish": True},
]


class AblationModel(nn.Module):
    def __init__(
        self,
        num_classes: int,
        use_cbam: bool = True,
        use_mish: bool = True,
        dropout1: float = 0.4,
        dropout2: float = 0.2,
    ):
        super().__init__()
        base = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
        self.backbone = base.features
        self.use_cbam = use_cbam

        if use_cbam:
            self.cbam = CBAM(BACKBONE_OUT_CHANNELS)

        act = (lambda: Mish()) if use_mish else (lambda: nn.ReLU(inplace=True))

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.BatchNorm1d(BACKBONE_OUT_CHANNELS),
            nn.Dropout(dropout1),
            nn.Linear(BACKBONE_OUT_CHANNELS, 512),
            act(),
            nn.BatchNorm1d(512),
            nn.Dropout(dropout2),
            nn.Linear(512, 256),
            act(),
            nn.BatchNorm1d(256),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.backbone(x)
        if self.use_cbam:
            f = self.cbam(f)
        return self.classifier(f)
