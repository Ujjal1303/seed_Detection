"""Grad-CAM (Selvaraju et al., 2017): gradient-based class activation mapping
for visual explainability of HybridSeedNet's predictions."""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F


class GradCAM:
    """Hooks a target conv layer and produces a heatmap of where the model
    looked to make its prediction for a given class."""

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self) -> None:
        def forward_hook(module, inputs, output):
            self.activations = output.detach()

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate(self, input_tensor: torch.Tensor, target_class: int | None = None):
        """Returns (heatmap in [0,1] as HxW numpy array, target_class used)."""
        self.model.eval()
        self.model.zero_grad()

        output = self.model(input_tensor)
        if target_class is None:
            target_class = output.argmax(dim=1).item()

        class_score = output[0, target_class]
        class_score.backward()

        weights = self.gradients.mean(dim=[2, 3], keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(
            cam, size=(input_tensor.shape[2], input_tensor.shape[3]), mode="bilinear", align_corners=False
        )

        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        return cam, target_class


def get_target_layer(model, dotted_path: str):
    """Resolve a target layer from a dotted path like 'backbone.-1.0.conv',
    where -1 means "last element" of a Sequential/ModuleList."""
    obj = model
    for part in dotted_path.split("."):
        if part.lstrip("-").isdigit():
            obj = obj[int(part)]
        else:
            obj = getattr(obj, part)
    return obj


def overlay_heatmap(img_display: np.ndarray, cam: np.ndarray, alpha: float = 0.6) -> np.ndarray:
    """img_display: HxWx3 uint8 RGB image. cam: HxW float in [0,1]. Returns RGB overlay."""
    heatmap = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay = (alpha * img_display + (1 - alpha) * heatmap).astype(np.uint8)
    return heatmap, overlay
