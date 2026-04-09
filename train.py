#!/usr/bin/env python3
# train.py — Run this to train Vision-XAI from scratch

import os
import sys
import random
import numpy as np
import torch

# Make sure project root is in path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from src.dataset import parse_shenzhen_labels, split_dataframe, get_dataloaders
from src.model   import build_model, count_parameters
from src.trainer import train, evaluate
from src.gradcam import run_gradcam_on_test


def set_seed(seed: int = config.SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main():
    set_seed()

    # ── Device ────────────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Main] Using device: {device}")
    if device.type == "cpu":
        print("  → CPU training detected. This will take ~30-90 min per epoch.")
        print("  → Tip: Run with small BATCH_SIZE=8 (already set in config.py).\n")

    # ── Check dataset exists ──────────────────────────────────────────────────
    if not os.path.isdir(config.SHENZHEN_IMG_DIR):
        print(f"\n[ERROR] Dataset not found at: {config.SHENZHEN_IMG_DIR}")
        print("Please follow these steps:")
        print("  1. Download from: https://www.kaggle.com/datasets/raddar/tuberculosis-chest-xrays-shenzhen")
        print("  2. Extract into:  data/raw/")
        print("     Expected layout:")
        print("       data/raw/CXR_png/          ← X-ray PNG images")
        print("       data/raw/ClinicalReadings/  ← label .txt files")
        sys.exit(1)

    # ── Data ──────────────────────────────────────────────────────────────────
    df = parse_shenzhen_labels(config.SHENZHEN_IMG_DIR, config.SHENZHEN_LABEL_DIR)
    train_df, val_df, test_df = split_dataframe(df)
    train_loader, val_loader, test_loader = get_dataloaders(train_df, val_df, test_df)

    # ── Model ─────────────────────────────────────────────────────────────────
    model = build_model(pretrained=config.PRETRAINED, freeze_backbone=True)
    model.to(device)
    info = count_parameters(model)
    print(f"[Model] Trainable params : {info['trainable']:,}  "
          f"(Frozen: {info['frozen']:,})")

    # ── Train ─────────────────────────────────────────────────────────────────
    model, history = train(model, train_loader, val_loader, device=device)

    # ── Test ──────────────────────────────────────────────────────────────────
    results = evaluate(model, test_loader, device=device)

    # ── Grad-CAM on a few test samples ────────────────────────────────────────
    print("\n[GradCAM] Generating Grad-CAM for 10 test images …")
    run_gradcam_on_test(model, test_loader, device=device, n_samples=10)

    print("\n✅ All done! Find your outputs in:")
    print(f"   Models      → {config.MODELS_DIR}/")
    print(f"   Grad-CAMs   → {config.GRADCAM_DIR}/")
    print(f"   Plots       → {config.OUTPUTS_DIR}/")
    print("\nTo launch the Streamlit UI:")
    print("   streamlit run app.py")


if __name__ == "__main__":
    main()
