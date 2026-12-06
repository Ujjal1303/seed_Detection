"""ImageFolder-based dataset loading, augmentation transforms, dataloaders,
and class-imbalance weight computation."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def denormalize(tensor: torch.Tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD) -> torch.Tensor:
    """Reverse ImageNet normalization for visualization purposes."""
    t = tensor.clone()
    for c, m, s in zip(range(3), mean, std):
        t[c] = t[c] * s + m
    return t.clamp(0, 1)


def build_transforms(cfg):
    aug = cfg.augmentation
    img_size = cfg.data.img_size

    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=aug.horizontal_flip_p),
        transforms.RandomVerticalFlip(p=aug.vertical_flip_p),
        transforms.RandomRotation(degrees=aug.rotation_degrees),
        transforms.ColorJitter(
            brightness=aug.color_jitter.brightness,
            contrast=aug.color_jitter.contrast,
            saturation=aug.color_jitter.saturation,
            hue=aug.color_jitter.hue,
        ),
        transforms.RandomGrayscale(p=aug.grayscale_p),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    val_test_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    return train_transform, val_test_transform


def build_datasets(cfg):
    train_transform, val_test_transform = build_transforms(cfg)
    data_dir = cfg.data.processed_dir

    train_dataset = datasets.ImageFolder(root=f"{data_dir}/train", transform=train_transform)
    val_dataset = datasets.ImageFolder(root=f"{data_dir}/val", transform=val_test_transform)
    test_dataset = datasets.ImageFolder(root=f"{data_dir}/test", transform=val_test_transform)

    return train_dataset, val_dataset, test_dataset


def build_dataloaders(cfg, train_dataset, val_dataset, test_dataset):
    dl_cfg = cfg.dataloader
    # A fresh iterator rebuilds its worker processes, and on Windows that means
    # re-importing torch in every one before the first batch arrives: ~45s of an
    # epoch spent at 0/80 (train) and again at 0/11 (val), GPU idle. Keeping the
    # workers alive pays that once per loader instead. ``num_workers=0`` has no
    # workers to keep and DataLoader rejects the option outright, so it is
    # ignored there rather than raising on a legitimate single-process config.
    persistent = bool(dl_cfg.num_workers) and bool(
        getattr(dl_cfg, "persistent_workers", False)
    )

    train_loader = DataLoader(
        train_dataset, batch_size=dl_cfg.batch_size, shuffle=True,
        num_workers=dl_cfg.num_workers, pin_memory=dl_cfg.pin_memory,
        persistent_workers=persistent,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=dl_cfg.batch_size, shuffle=False,
        num_workers=dl_cfg.num_workers, pin_memory=dl_cfg.pin_memory,
        persistent_workers=persistent,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=dl_cfg.batch_size, shuffle=False,
        num_workers=dl_cfg.num_workers, pin_memory=dl_cfg.pin_memory,
        persistent_workers=persistent,
    )
    return train_loader, val_loader, test_loader


def compute_class_weights(train_dataset, device: torch.device, logger=None) -> torch.Tensor:
    """Normalized inverse-frequency class weights for CrossEntropyLoss."""
    targets = np.array(train_dataset.targets)
    class_counts = np.bincount(targets)

    if logger:
        logger.info("Samples per class (train):")
        for i, (cls, cnt) in enumerate(zip(train_dataset.classes, class_counts)):
            logger.info(f"  Class {i} [{cls}]: {cnt} images")

    class_weights = 1.0 / class_counts.astype(np.float32)
    class_weights = class_weights / class_weights.sum()

    if logger:
        logger.info("Class weights (normalized inverse frequency):")
        for i, (cls, w) in enumerate(zip(train_dataset.classes, class_weights)):
            logger.info(f"  Class {i} [{cls}]: {w:.4f}")

    return torch.tensor(class_weights, dtype=torch.float32).to(device)
