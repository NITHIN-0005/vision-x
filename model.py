# src/model.py — ResNet-50 Transfer Learning model for TB detection

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

import torch
import torch.nn as nn
from torchvision import models


# ─── Model factory ────────────────────────────────────────────────────────────

def build_model(num_classes: int = config.NUM_CLASSES,
                pretrained: bool = config.PRETRAINED,
                freeze_backbone: bool = True) -> nn.Module:
    """
    Builds a ResNet-50 model adapted for binary TB classification.

    Strategy (CPU-friendly transfer learning):
      1. Load ImageNet pre-trained ResNet-50.
      2. Freeze all layers except the final FC block — this makes early
         epochs VERY fast on CPU because no gradients flow through ~23M params.
      3. Replace the final fully-connected layer with a custom head:
            GlobalAvgPool → Dropout(0.4) → Linear(2048→512) → ReLU → Dropout(0.3) → Linear(512→2)
      4. After a few epochs (see trainer.py), optionally unfreeze layer4 for
         fine-tuning (the trainer handles this automatically).
    """
    weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    model   = models.resnet50(weights=weights)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    # Custom classification head
    in_features = model.fc.in_features   # 2048 for ResNet-50
    model.fc = nn.Sequential(
        nn.Linear(in_features, 512),
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.4),
        nn.Linear(512, num_classes),
    )

    # The new head always has requires_grad=True
    for param in model.fc.parameters():
        param.requires_grad = True

    return model


def unfreeze_layer4(model: nn.Module) -> None:
    """Unfreeze ResNet-50 layer4 for fine-tuning after warm-up epochs."""
    for param in model.layer4.parameters():
        param.requires_grad = True
    print("[Model] layer4 unfrozen for fine-tuning.")


def unfreeze_all(model: nn.Module) -> None:
    """Unfreeze entire model (use only if you have enough time/compute)."""
    for param in model.parameters():
        param.requires_grad = True
    print("[Model] All layers unfrozen.")


def count_parameters(model: nn.Module) -> dict:
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "frozen": total - trainable}


def save_model(model: nn.Module, path: str, extra: dict = None) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {"model_state_dict": model.state_dict()}
    if extra:
        payload.update(extra)
    torch.save(payload, path)
    print(f"[Model] Saved → {path}")


def load_model(path: str,
               num_classes: int = config.NUM_CLASSES,
               device: str = "cpu") -> nn.Module:
    """Load a saved model from disk."""
    model = build_model(num_classes=num_classes, pretrained=False, freeze_backbone=False)
    checkpoint = torch.load(path, map_location=device)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    print(f"[Model] Loaded ← {path}  (device={device})")
    return model


# ─── Quick sanity ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    m = build_model()
    info = count_parameters(m)
    print(f"Total params    : {info['total']:,}")
    print(f"Trainable params: {info['trainable']:,}")
    print(f"Frozen params   : {info['frozen']:,}")
    dummy = torch.randn(2, 3, 224, 224)
    out   = m(dummy)
    print(f"Output shape    : {out.shape}")    # (2, 2)
