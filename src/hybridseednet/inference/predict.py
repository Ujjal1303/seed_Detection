"""Predict seed type and quality for a single image.

Run via:
    hsn-predict --config configs/default.yaml --checkpoint outputs/checkpoints/best_hybridseednet.pth --image path/to/seed.jpg
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from PIL import Image

from hybridseednet.data.datasets import build_transforms
from hybridseednet.models.factory import build_model
from hybridseednet.utils.config import load_config
from hybridseednet.utils.logging_setup import setup_logging
from hybridseednet.utils.seed import get_device


def predict_image(cfg, checkpoint_path: str, image_path: str, class_names: list[str] | None = None,
                   save_plot: str | Path | None = None):
    logger = setup_logging(cfg.logging.output_dir, name="predict")
    device = get_device(cfg.training.device)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    if isinstance(checkpoint, dict) and "class_names" in checkpoint:
        class_names = class_names or checkpoint["class_names"]
        state_dict = checkpoint["model_state_dict"]
        # A checkpoint written by the shared protocol records which model produced
        # it, so prediction does not silently depend on the config's model.name
        # matching. Without it, fall back to the config.
        model_name = checkpoint.get("model_name") or cfg.model.name
    else:
        state_dict = checkpoint
        model_name = cfg.model.name

    if class_names is None:
        class_names = list(cfg.data.class_names) or None
    if not class_names:
        raise ValueError(
            "No class names available. Provide a full checkpoint (with class_names), "
            "or set data.class_names in the config."
        )

    model = build_model(cfg, num_classes=len(class_names), model_name=model_name)
    # Checkpoints are plain state dicts; strict loading means a config/architecture
    # mismatch is reported here instead of producing confident nonsense later.
    model.load_state_dict(state_dict, strict=True)
    model = model.to(device)
    model.eval()

    _, val_test_transform = build_transforms(cfg)
    img = Image.open(image_path).convert("RGB")
    tensor = val_test_transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1).cpu().numpy()[0]
        pred = probs.argmax()

    logger.info(f"Model           : {model_name}")
    logger.info(f"Predicted Class : {class_names[pred]}")
    logger.info(f"Confidence      : {probs[pred]*100:.2f}%")
    for name, p in sorted(zip(class_names, probs), key=lambda x: -x[1]):
        logger.info(f"  {name:35s}: {p*100:5.2f}%")

    if save_plot:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].imshow(img)
        axes[0].set_title("Input Image", fontsize=11)
        axes[0].axis("off")

        colors = ["#EF5350" if i == pred else "#90CAF9" for i in range(len(class_names))]
        bars = axes[1].barh(class_names, probs * 100, color=colors)
        for bar, prob in zip(bars, probs):
            axes[1].text(prob * 100 + 0.5, bar.get_y() + bar.get_height() / 2, f"{prob*100:.1f}%", va="center", fontsize=10)
        axes[1].set_xlabel("Probability (%)")
        axes[1].set_xlim(0, 110)
        axes[1].set_title(f"Prediction: {class_names[pred]} ({probs[pred]*100:.1f}%)",
                           fontsize=11, fontweight="bold", color="#C62828")
        axes[1].grid(axis="x", alpha=0.3)

        plt.tight_layout()
        plt.savefig(save_plot, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"Prediction chart saved to {save_plot}")

    return class_names[pred], probs


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict seed type/quality for a single image")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model weights (.pth)")
    parser.add_argument("--image", type=str, required=True, help="Path to the image to classify")
    parser.add_argument("--save-plot", type=str, default=None, help="Optional path to save a prediction chart")
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    args = parser.parse_args()

    cfg = load_config(args.config, overrides=args.overrides)
    predict_image(cfg, args.checkpoint, args.image, save_plot=args.save_plot)


if __name__ == "__main__":
    main()
