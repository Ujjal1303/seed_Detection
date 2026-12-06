"""Single entry point for building every model in the comparison.

Why a factory
-------------
The original project built HybridSeedNet and its baselines from two different code
paths (``models/hybrid_seed_net.py`` and ``models/baselines.py``), and
``training/baselines.py`` then applied its *own* training settings on top.  That is
why the published baseline numbers were not comparable with the HybridSeedNet
numbers: different protocol, not just different architecture.

Everything now goes through :func:`build_model`, so a run is described entirely by
a config plus a model name.  ``training/experiment.py`` calls only this function,
which is what makes the comparison fair.

Registry
--------
``hybridseednet_v2``  proposed multi-tap model (the headline)
``hybridseednet_v1``  original model, kept for continuity
``mobilenet_v2``, ``mobilenet_v3_small``, ``resnet50``, ``resnext50``,
``efficientnet_b0``, ``swin_t``, ``maxvit_t``  baselines

``swin_t`` and ``maxvit_t`` are the transformer baselines. Both are registered
but neither fits the shared ``dataloader.batch_size=32`` on the 8 GB card this
was developed on: Swin-T peaks at ~3.6 GB, MaxViT-T at ~9.6 GB and OOMs. See
the memory note on :func:`build_baseline` before adding either to a suite run.

All ImageNet baselines accept ``pretrained`` from config, so a no-pretraining
ablation is possible without a second code path.
"""
from __future__ import annotations

import copy

import torch.nn as nn
from torchvision.models import (
    EfficientNet_B0_Weights,
    MaxVit_T_Weights,
    MobileNet_V2_Weights,
    MobileNet_V3_Small_Weights,
    ResNet50_Weights,
    ResNeXt50_32X4D_Weights,
    Swin_T_Weights,
    efficientnet_b0,
    maxvit_t,
    mobilenet_v2,
    mobilenet_v3_small,
    resnet50,
    resnext50_32x4d,
    swin_t,
)

from hybridseednet.models.hybrid_seed_net import HybridSeedNet
from hybridseednet.models.hybrid_seed_net_v2 import HybridSeedNetV2
from hybridseednet.utils.config import Config

V1_NAME = "hybridseednet_v1"
V2_NAME = "hybridseednet_v2"

BASELINE_NAMES = [
    "mobilenet_v2",
    "mobilenet_v3_small",
    "resnet50",
    "resnext50",
    "efficientnet_b0",
    "swin_t",
    "maxvit_t",
]

MODEL_NAMES = [V2_NAME, V1_NAME, *BASELINE_NAMES]


def _weights(enum, pretrained: bool):
    return enum if pretrained else None


def build_baseline(model_name: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    """Build an ImageNet baseline with its classifier head replaced.

    The replaced head is always the *last* linear layer, whatever the family's
    naming convention, and the final linear layer is looked up via
    ``in_features`` so a torchvision change surfaces as a clear error rather than
    a silent shape mismatch at the first batch.

    The transformers need two exceptions that a "last linear" rule does not cover:

    * **Swin-T** exposes the head as ``m.head`` (a bare ``Linear(768, 1000)``),
      not inside a ``classifier`` Sequential.
    * **MaxViT-T**'s ``classifier`` is a 6-block Sequential ending in
      ``Linear(512, 1000, bias=False)``. Indexing ``classifier[1]`` would replace
      the ``Flatten`` and produce ``mat1 and mat2 shapes cannot be multiplied
      (114688x7 and 512x8)`` at the first batch, so the last element is
      replaced and ``bias=False`` is preserved to match the pretrained layout.

    Memory note: at ``dataloader.batch_size=32`` / 224px the binding constraint
    is MaxViT-T, which peaks at 9.58 GB in fp32 and does not fit an 8 GB card.
    Under ``training.precision="bf16"`` the same configuration peaks at 5.62 GB,
    so batch 32 is usable for every model in the registry and the batch size
    stays uniform across the table. Measure before adding a larger variant.
    """
    if model_name == "mobilenet_v2":
        m = mobilenet_v2(weights=_weights(MobileNet_V2_Weights, pretrained))
        head = nn.Linear(m.last_channel, num_classes)
        m.classifier[1] = head
    elif model_name == "mobilenet_v3_small":
        m = mobilenet_v3_small(weights=_weights(MobileNet_V3_Small_Weights, pretrained))
        head = nn.Linear(m.classifier[-1].in_features, num_classes)
        m.classifier[-1] = head
    elif model_name == "resnet50":
        m = resnet50(weights=_weights(ResNet50_Weights, pretrained))
        head = nn.Linear(m.fc.in_features, num_classes)
        m.fc = head
    elif model_name == "resnext50":
        m = resnext50_32x4d(weights=_weights(ResNeXt50_32X4D_Weights, pretrained))
        head = nn.Linear(m.fc.in_features, num_classes)
        m.fc = head
    elif model_name == "efficientnet_b0":
        m = efficientnet_b0(weights=_weights(EfficientNet_B0_Weights, pretrained))
        head = nn.Linear(m.classifier[-1].in_features, num_classes)
        m.classifier[-1] = head
    elif model_name == "swin_t":
        m = swin_t(weights=_weights(Swin_T_Weights, pretrained))
        head = nn.Linear(m.head.in_features, num_classes)
        m.head = head
    elif model_name == "maxvit_t":
        m = maxvit_t(weights=_weights(MaxVit_T_Weights, pretrained))
        head = nn.Linear(m.classifier[-1].in_features, num_classes, bias=False)
        m.classifier[-1] = head
    else:
        raise ValueError(
            f"Unknown baseline {model_name!r}. Known baselines: {BASELINE_NAMES}"
        )
    _freeze_backbone_keep_head(m, head)
    return m


def _freeze_backbone_keep_head(model: nn.Module, head: nn.Module) -> None:
    """Phase 1 of the shared protocol: train the head alone on fixed features.

    ``training.unfreeze_epoch`` expects every model to spend its first ten
    epochs fitting the head before the backbone is unfrozen. The HybridSeedNet
    models already did this via ``cfg.model.freeze_layers``, but the torchvision
    baselines froze nothing, so they optimised their full parameter count from
    epoch 1 and received a larger budget than the models they were compared
    against — while the epoch-11 log line claimed their backbone had been
    unfrozen when it had never been frozen.

    Freezing here rather than in the trainer keeps the head lookup in one place:
    every branch above already identifies the layer it just replaced.
    :func:`unfreeze_all` releases all of it at the unfreeze epoch.

    ``requires_grad`` is not part of a state_dict, so checkpoints written during
    phase 1 are unaffected, and the inference paths (``evaluate.py``,
    ``predict.py``) run under ``no_grad`` and never observe it.
    """
    for param in model.parameters():
        param.requires_grad = False
    for param in head.parameters():
        param.requires_grad = True


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """(total, trainable) parameter counts, safe for models without the helper."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def build_model(cfg, num_classes: int, model_name: str | None = None) -> nn.Module:
    """Build a model by name, defaulting to ``cfg.model.name``.

    ``model_name`` exists so checkpoint-loading code can rebuild the architecture
    a checkpoint was actually trained with instead of whatever the current config
    happens to name; passing it explicitly avoids mutating a config to load a file.

    Dispatches through exactly one code path per family so that no model can
    silently pick up different defaults from another.
    """
    name = model_name or cfg.model.name
    if name == V2_NAME:
        if model_name is not None:
            cfg = _config_with_model(cfg, name)
        return HybridSeedNetV2.from_config(cfg, num_classes)
    if name == V1_NAME:
        if model_name is not None:
            cfg = _config_with_model(cfg, name)
        return HybridSeedNet.from_config(cfg, num_classes)
    if name in BASELINE_NAMES:
        return build_baseline(name, num_classes, pretrained=cfg.model.pretrained)
    raise ValueError(f"Unknown model {name!r}. Known models: {MODEL_NAMES}")


def _config_with_model(cfg, model_name: str):
    """Copy of ``cfg`` with ``model.name`` replaced."""
    clone = copy.deepcopy(dict(cfg))
    clone["model"] = copy.deepcopy(dict(cfg.model))
    clone["model"]["name"] = model_name
    return Config(clone)


def unfreeze_all(model: nn.Module) -> None:
    """Unfreeze every parameter, for the second phase of fine-tuning.

    Baselines expose their feature extractor under different attribute names, so
    this unfreezes the whole module rather than guessing.
    """
    for param in model.parameters():
        param.requires_grad = True
