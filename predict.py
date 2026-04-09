#!/usr/bin/env python3
# predict.py — Run inference on a single image from the command line
# Usage:  python predict.py --image path/to/xray.png

import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from src.model   import load_model
from src.gradcam import predict_with_gradcam


def main():
    parser = argparse.ArgumentParser(description="Vision-XAI — Single image inference")
    parser.add_argument("--image",  required=True,                help="Path to chest X-ray image")
    parser.add_argument("--model",  default=config.MODEL_SAVE_PATH, help="Path to saved model (.pth)")
    parser.add_argument("--outdir", default=config.GRADCAM_DIR,   help="Where to save Grad-CAM output")
    parser.add_argument("--device", default="cpu",                help="cpu or cuda")
    args = parser.parse_args()

    # Validate
    if not os.path.exists(args.image):
        print(f"[ERROR] Image not found: {args.image}")
        sys.exit(1)
    if not os.path.exists(args.model):
        print(f"[ERROR] Model not found: {args.model}")
        print("Please run  python train.py  first.")
        sys.exit(1)

    # Load model
    print(f"Loading model from: {args.model}")
    model = load_model(args.model, device=args.device)

    # Predict
    result = predict_with_gradcam(
        model,
        image_path=args.image,
        device=args.device,
        save_dir=args.outdir)

    print(f"\n{'='*45}")
    print(f"  Prediction  : {result['pred_label']}")
    print(f"  Confidence  : {result['confidence']*100:.1f}%")
    print(f"  Grad-CAM    : {result['save_path']}")
    print(f"{'='*45}")


if __name__ == "__main__":
    main()
