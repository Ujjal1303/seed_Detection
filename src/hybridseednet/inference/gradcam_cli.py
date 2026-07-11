"""Generate Grad-CAM visualizations for one sample per class from the test set,
or for a single user-supplied image.

Run via:
    hsn-gradcam --config configs/default.yaml --checkpoint outputs/checkpoints/best_hybridseednet.pth
    hsn-gradcam --config configs/default.yaml --checkpoint ...pth --image path/to/seed.jpg
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from hybridseednet.data.datasets import build_datasets, build_transforms, denormalize
from hybridseednet.inference.gradcam import GradCAM, get_target_layer, overlay_heatmap
from hybridseednet.models.hybrid_seed_net import HybridSeedNet
from hybridseednet.utils.config import load_config
from hybridseednet.utils.logging_setup import setup_logging
from hybridseednet.utils.seed import get_device, set_seed


def _load_model(cfg, checkpoint_path, num_classes, device):
    model = HybridSeedNet.from_config(cfg, num_classes=num_classes).to(device)
    state_dict = torch.load(checkpoint_path, map_location=device)
    if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
        state_dict = state_dict["model_state_dict"]
    model.load_state_dict(state_dict)
    return model


def _render(img_display, cam, pred_class, class_names, true_label, save_path, alpha):
    heatmap, overlay = overlay_heatmap(img_display, cam, alpha=alpha)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    titles = ["Original Image", "Grad-CAM Heatmap", "Overlay"]
    images_to_show = [img_display, heatmap, overlay]

    for ax, img, title in zip(axes, images_to_show, titles):
        ax.imshow(img)
        ax.set_title(title)
        ax.axis("off")

    pred_name = class_names[pred_class]
    if true_label is not None:
        true_name = class_names[true_label]
        correct = "correct" if true_label == pred_class else "incorrect"
        fig.suptitle(f"True: {true_name}  |  Predicted: {pred_name}  ({correct})", fontsize=12, fontweight="bold")
    else:
        fig.suptitle(f"Predicted: {pred_name}", fontsize=12, fontweight="bold")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_gradcam_on_dataset(cfg, checkpoint_path: str):
    """One Grad-CAM visualization per class, sampled from the test set."""
    logger = setup_logging(cfg.logging.output_dir, name="gradcam")
    set_seed(cfg.seed)
    device = get_device(cfg.training.device)

    train_dataset, _, test_dataset = build_datasets(cfg)
    class_names = train_dataset.classes
    num_classes = len(class_names)

    model = _load_model(cfg, checkpoint_path, num_classes, device)
    target_layer = get_target_layer(model, cfg.gradcam.target_layer)
    grad_cam = GradCAM(model, target_layer)

    class_indices = {}
    for i, (_, label) in enumerate(test_dataset):
        if label not in class_indices:
            class_indices[label] = i
        if len(class_indices) == num_classes:
            break

    output_dir = Path(cfg.logging.output_dir) / "gradcam"
    output_dir.mkdir(parents=True, exist_ok=True)

    for cls_idx, img_idx in sorted(class_indices.items()):
        logger.info(f"Class {cls_idx}: {class_names[cls_idx]}")
        img_tensor, true_label = test_dataset[img_idx]
        input_tensor = img_tensor.unsqueeze(0).to(device)

        cam, pred_class = grad_cam.generate(input_tensor, target_class=None)

        img_display = denormalize(img_tensor).permute(1, 2, 0).numpy()
        img_display = (img_display * 255).astype(np.uint8)

        save_path = output_dir / f"gradcam_class_{cls_idx}.png"
        _render(img_display, cam, pred_class, class_names, true_label, save_path, cfg.gradcam.overlay_alpha)

    logger.info(f"Grad-CAM images saved to {output_dir}")


def run_gradcam_on_image(cfg, checkpoint_path: str, image_path: str):
    """Grad-CAM visualization for a single arbitrary image file."""
    logger = setup_logging(cfg.logging.output_dir, name="gradcam")
    set_seed(cfg.seed)
    device = get_device(cfg.training.device)

    train_dataset, _, _ = build_datasets(cfg)
    class_names = train_dataset.classes
    num_classes = len(class_names)

    model = _load_model(cfg, checkpoint_path, num_classes, device)
    target_layer = get_target_layer(model, cfg.gradcam.target_layer)
    grad_cam = GradCAM(model, target_layer)

    _, val_test_transform = build_transforms(cfg)
    img = Image.open(image_path).convert("RGB")
    img_tensor = val_test_transform(img)
    input_tensor = img_tensor.unsqueeze(0).to(device)

    cam, pred_class = grad_cam.generate(input_tensor, target_class=None)

    img_display = denormalize(img_tensor).permute(1, 2, 0).numpy()
    img_display = (img_display * 255).astype(np.uint8)

    output_dir = Path(cfg.logging.output_dir) / "gradcam"
    output_dir.mkdir(parents=True, exist_ok=True)
    save_path = output_dir / f"gradcam_{Path(image_path).stem}.png"

    _render(img_display, cam, pred_class, class_names, None, save_path, cfg.gradcam.overlay_alpha)
    logger.info(f"Predicted: {class_names[pred_class]}")
    logger.info(f"Grad-CAM saved to {save_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Grad-CAM visualizations for HybridSeedNet")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model weights (.pth)")
    parser.add_argument("--image", type=str, default=None, help="Single image to explain (optional)")
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    args = parser.parse_args()

    cfg = load_config(args.config, overrides=args.overrides)

    if args.image:
        run_gradcam_on_image(cfg, args.checkpoint, args.image)
    else:
        run_gradcam_on_dataset(cfg, args.checkpoint)


if __name__ == "__main__":
    main()
