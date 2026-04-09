# src/gradcam.py — Grad-CAM heatmap generation for Vision-XAI

import os
import sys
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

import torch
import torch.nn.functional as F
from torchvision import transforms


# ─── Grad-CAM implementation (no extra library needed) ────────────────────────

class GradCAM:
    """
    Pure-PyTorch Grad-CAM implementation.
    Works on ResNet-50's layer4 by default.
    """

    def __init__(self, model: torch.nn.Module, target_layer: str = config.GRADCAM_LAYER):
        self.model        = model
        self.target_layer = target_layer
        self.gradients    = None
        self.activations  = None
        self._hooks       = []
        self._register_hooks()

    def _register_hooks(self):
        target = dict(self.model.named_modules()).get(self.target_layer)
        if target is None:
            raise ValueError(f"Layer '{self.target_layer}' not found in model. "
                             f"Available: {list(dict(self.model.named_modules()).keys())}")

        def fwd_hook(module, input, output):
            self.activations = output.detach()

        def bwd_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        self._hooks.append(target.register_forward_hook(fwd_hook))
        self._hooks.append(target.register_full_backward_hook(bwd_hook))

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()

    def generate(self, input_tensor: torch.Tensor, class_idx: int = None):
        """
        Parameters
        ----------
        input_tensor : (1, 3, H, W) tensor
        class_idx    : target class (None = predicted class)

        Returns
        -------
        cam : (H, W) numpy array  [0, 1]
        pred_class : int
        confidence : float
        """
        self.model.eval()
        self.model.zero_grad()

        output = self.model(input_tensor)
        probs  = torch.softmax(output, dim=1)

        if class_idx is None:
            class_idx = output.argmax(dim=1).item()
        confidence = probs[0, class_idx].item()

        # Backward pass for target class
        one_hot = torch.zeros_like(output)
        one_hot[0, class_idx] = 1.0
        output.backward(gradient=one_hot, retain_graph=False)

        # Global average pooling of gradients
        pooled_grads = self.gradients.mean(dim=[2, 3], keepdim=True)  # (1, C, 1, 1)

        # Weight activations
        cam = (pooled_grads * self.activations).sum(dim=1, keepdim=True)  # (1, 1, h, w)
        cam = F.relu(cam)
        cam = cam.squeeze().cpu().numpy()   # (h, w)

        # Normalize to [0, 1]
        cam -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()

        return cam, class_idx, confidence


# ─── Overlay helpers ──────────────────────────────────────────────────────────

def overlay_heatmap(cam: np.ndarray,
                    original_img: np.ndarray,
                    alpha: float = config.GRADCAM_ALPHA) -> np.ndarray:
    """
    Resize CAM to match original_img, apply JET colormap, blend.

    Parameters
    ----------
    cam          : (h, w) numpy float [0, 1]
    original_img : (H, W, 3) uint8 RGB
    alpha        : heatmap opacity

    Returns
    -------
    overlay : (H, W, 3) uint8 RGB
    """
    H, W = original_img.shape[:2]
    cam_resized = cv2.resize(cam, (W, H))
    heatmap_bgr = cv2.applyColorMap(
        np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    overlay = (alpha * heatmap_rgb + (1 - alpha) * original_img).astype(np.uint8)
    return overlay, heatmap_rgb


def get_inference_transform():
    return transforms.Compose([
        transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])


# ─── Single image inference + Grad-CAM ───────────────────────────────────────

def predict_with_gradcam(model: torch.nn.Module,
                          image_path: str,
                          device: str = "cpu",
                          save_dir: str = config.GRADCAM_DIR):
    """
    Full pipeline: load image → infer → generate Grad-CAM → save figure.

    Returns
    -------
    dict with keys: pred_label, pred_class, confidence, cam, overlay, heatmap
    """
    os.makedirs(save_dir, exist_ok=True)
    model.to(device)

    # Load image
    orig_img   = np.array(Image.open(image_path).convert("RGB").resize(
                     (config.IMG_SIZE, config.IMG_SIZE)))
    transform  = get_inference_transform()
    inp_tensor = transform(Image.open(image_path).convert("RGB")).unsqueeze(0).to(device)
    inp_tensor.requires_grad_(True)

    gradcam = GradCAM(model)
    cam, pred_class, confidence = gradcam.generate(inp_tensor)
    gradcam.remove_hooks()

    overlay, heatmap = overlay_heatmap(cam, orig_img)

    # Save composite figure
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(orig_img);       axes[0].set_title("Original X-ray");  axes[0].axis("off")
    axes[1].imshow(heatmap);        axes[1].set_title("Grad-CAM Heatmap"); axes[1].axis("off")
    axes[2].imshow(overlay);        axes[2].set_title(
        f"Overlay\n{config.CLASS_NAMES[pred_class]}  ({confidence*100:.1f}%)")
    axes[2].axis("off")
    plt.tight_layout()

    basename = os.path.splitext(os.path.basename(image_path))[0]
    save_path = os.path.join(save_dir, f"{basename}_gradcam.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()

    result = {
        "pred_class":  pred_class,
        "pred_label":  config.CLASS_NAMES[pred_class],
        "confidence":  confidence,
        "cam":         cam,
        "overlay":     overlay,
        "heatmap":     heatmap,
        "original":    orig_img,
        "save_path":   save_path,
    }
    print(f"[GradCAM] {os.path.basename(image_path)} → "
          f"{result['pred_label']} ({confidence*100:.1f}%)  saved: {save_path}")
    return result


# ─── Batch Grad-CAM for test set ──────────────────────────────────────────────

def run_gradcam_on_test(model, test_loader, device="cpu", n_samples=10):
    """Generate Grad-CAM for n_samples from the test set."""
    model.eval()
    count = 0
    for imgs, labels, paths in test_loader:
        for i in range(len(paths)):
            if count >= n_samples:
                return
            predict_with_gradcam(model, paths[i], device=device)
            count += 1
