"""Standard pretrained baseline architectures, for fair comparison against HybridSeedNet."""
from __future__ import annotations

import torch.nn as nn
from torchvision.models import (
    EfficientNet_B0_Weights,
    MobileNet_V2_Weights,
    MobileNet_V3_Small_Weights,
    ResNet50_Weights,
    ResNeXt50_32X4D_Weights,
    efficientnet_b0,
    mobilenet_v2,
    mobilenet_v3_small,
    resnet50,
    resnext50_32x4d,
)

BASELINE_NAMES = ["mobilenet_v2", "mobilenet_v3_small", "resnet50", "resnext50", "efficientnet_b0"]


def build_baseline(model_name: str, num_classes: int) -> nn.Module:
    """Build a standard pretrained baseline model with a replaced classifier head."""
    if model_name == "mobilenet_v2":
        m = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
        m.classifier[1] = nn.Linear(m.last_channel, num_classes)
    elif model_name == "mobilenet_v3_small":
        m = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
    elif model_name == "resnet50":
        m = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif model_name == "resnext50":
        m = resnext50_32x4d(weights=ResNeXt50_32X4D_Weights.IMAGENET1K_V1)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif model_name == "efficientnet_b0":
        m = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
    else:
        raise ValueError(f"Unknown baseline model: {model_name}")
    return m
