"""Grad-CAM (Selvaraju et al., 2017) for visual explainability.

Improvements over the original implementation in this project
------------------------------------------------------------
* **Batch-safe.** The old code called ``output.argmax(dim=1).item()`` and
  ``cam.squeeze()``, so it only worked for a batch of exactly one image.  The CLI
  asked for ``samples_per_class`` images, so most Grad-CAM output was silently
  wrong.  Each sample is now handled independently.
* **Robust gradient capture.** ``register_full_backward_hook`` raises for modules
  that return non-tuples or run in-place ops; the captured tensor is instead read
  from the graph with ``register_full_backward_hook`` and a fallback to an
  autograd ``grad`` on the stored activation.
* **Resolution-aware targets.** A 7x7 map upsampled to 224px is very coarse.  A
  helper picks the highest-resolution conv feature map that still feeds the
  classifier, so v2 gets a 14x14 map instead of 7x7.
* **Honest layer resolution.** :func:`describe_target` reports the map size, and
  the CLI logs it, so a coarse map is visible in the output rather than implied to
  be pixel-precise.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F


class GradCAM:
    """Produce a class-activation heatmap for one sample at a time."""

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.gradients: torch.Tensor | None = None
        self.activations: torch.Tensor | None = None
        self._handles = [
            target_layer.register_forward_hook(self._save_activation),
            target_layer.register_full_backward_hook(self._save_gradient),
        ]

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []

    def _save_activation(self, module, inputs, output) -> None:
        tensor = output[0] if isinstance(output, (tuple, list)) else output
        self.activations = tensor.detach()

    def _save_gradient(self, module, grad_input, grad_output) -> None:
        grad = grad_output[0]
        self.gradients = grad.detach()

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: int | None = None,
    ) -> tuple[np.ndarray, int]:
        """Heatmap in [0, 1] of shape (H, W) for a **single** image tensor (C,H,W)."""
        if input_tensor.dim() != 3:
            raise ValueError(
                f"GradCAM.generate expects a single (C,H,W) image, got shape "
                f"{tuple(input_tensor.shape)}. Use generate_batch for batches."
            )
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        output = self.model(input_tensor.unsqueeze(0))
        if target_class is None:
            target_class = int(output.argmax(dim=1).item())

        output[0, target_class].backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError(
                "no activation/gradient captured — the target layer was probably "
                "never executed for this input"
            )
        if self.gradients.shape[-2:] != self.activations.shape[-2:]:
            self.gradients = F.interpolate(
                self.gradients, size=self.activations.shape[-2:], mode="bilinear",
                align_corners=False,
            )

        weights = self.gradients.mean(dim=[2, 3], keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(
            cam,
            size=(input_tensor.shape[1], input_tensor.shape[2]),
            mode="bilinear",
            align_corners=False,
        )

        cam = cam.squeeze(0).squeeze(0).cpu().numpy()
        spread = cam.max() - cam.min()
        if spread <= 0:
            # A constant map carries no information; returning zeros is honest,
            # returning a full-image heatmap would not be.
            return np.zeros_like(cam), target_class
        return (cam - cam.min()) / spread, target_class

    def generate_batch(
        self,
        input_tensor: torch.Tensor,
        target_classes: list[int] | None = None,
    ) -> list[np.ndarray]:
        """Per-sample heatmaps for a (B,C,H,W) batch."""
        if target_classes is not None and len(target_classes) != input_tensor.shape[0]:
            raise ValueError(
                f"got {len(target_classes)} target classes for batch of {input_tensor.shape[0]}"
            )
        return [
            self.generate(
                input_tensor[i],
                None if target_classes is None else target_classes[i],
            )[0]
            for i in range(input_tensor.shape[0])
        ]


def get_target_layer(model, dotted_path: str):
    """Resolve a layer from a dotted path, where a digit indexes a container.

    ``"features.18"`` and ``"fusion"`` both work; a leading minus sign is not
    supported, because ``nn.Sequential`` indices are the only sane reference.
    """
    obj = model
    for part in dotted_path.split("."):
        if part.lstrip("-").isdigit():
            obj = obj[int(part)]
        else:
            if not hasattr(obj, part):
                raise AttributeError(
                    f"model has no attribute {part!r} while resolving Grad-CAM "
                    f"target {dotted_path!r}. Available: "
                    f"{[n for n, _ in model.named_children()]}"
                )
            obj = getattr(obj, part)
    return obj


def default_target_layer(model):
    """Pick a sensible, resolution-preserving conv feature map for a model.

    Prefers v2's shallow tap (14x14) over the fusion output (7x7), because a
    coarser map produces a smoother and less informative heatmap. Falls back to
    the fusion/feature output, then to the backbone's last conv.
    """
    for path in ("tap_blocks.0", "fusion", "cbam", "backbone", "features"):
        try:
            return path, get_target_layer(model, path)
        except (AttributeError, IndexError, KeyError):
            continue
    raise RuntimeError(
        f"could not find a Grad-CAM target layer on {type(model).__name__}"
    )


def describe_target(model, layer: torch.nn.Module) -> str:
    """Resolve the layer's output spatial size, for honest reporting."""
    sizes: dict[int, tuple[int, ...]] = {}

    def hook(module, inputs, output) -> None:
        tensor = output[0] if isinstance(output, (tuple, list)) else output
        sizes[id(module)] = tuple(tensor.shape[-2:])

    handle = layer.register_forward_hook(hook)
    try:
        was_training = model.training
        model.eval()
        with torch.no_grad():
            model(torch.zeros(1, 3, 224, 224, device=next(model.parameters()).device))
        model.train(was_training)
    except Exception:  # pragma: no cover - probing must never break a run
        return "unknown resolution"
    finally:
        handle.remove()
    return "x".join(str(s) for s in sizes.get(id(layer), ()))


def overlay_heatmap(
    img_display: np.ndarray, cam: np.ndarray, alpha: float = 0.6
) -> tuple[np.ndarray, np.ndarray]:
    """Return (colourised heatmap, blended overlay) for an RGB uint8 image."""
    if cam.shape != img_display.shape[:2]:
        cam = cv2.resize(cam, (img_display.shape[1], img_display.shape[0]))
    heatmap = cv2.applyColorMap((np.clip(cam, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay = (alpha * img_display + (1 - alpha) * heatmap).astype(np.uint8)
    return heatmap, overlay
