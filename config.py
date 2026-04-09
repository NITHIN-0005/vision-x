# config.py — Central configuration for Vision-XAI

import os

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
DATA_DIR        = os.path.join(BASE_DIR, "data")
RAW_DIR         = os.path.join(DATA_DIR, "raw")
PROCESSED_DIR   = os.path.join(DATA_DIR, "processed")
MODELS_DIR      = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR     = os.path.join(BASE_DIR, "outputs")
GRADCAM_DIR     = os.path.join(OUTPUTS_DIR, "gradcam")
PREDICTIONS_DIR = os.path.join(OUTPUTS_DIR, "predictions")

# Expected dataset folder layout (after manual download & extract):
# data/raw/
#   CXR_png/          ← Shenzhen X-ray PNGs
#   ClinicalReadings/ ← Shenzhen clinical labels
#   MontgomerySet/    ← (optional) Montgomery dataset
SHENZHEN_IMG_DIR   = os.path.join(RAW_DIR, "CXR_png")
SHENZHEN_LABEL_DIR = os.path.join(RAW_DIR, "ClinicalReadings")

# ─── Model ────────────────────────────────────────────────────────────────────
MODEL_NAME      = "resnet50"
NUM_CLASSES     = 2          # 0 = Normal, 1 = Tuberculosis
PRETRAINED      = True       # Use ImageNet weights
MODEL_SAVE_PATH = os.path.join(MODELS_DIR, "vision_xai_best.pth")
LAST_SAVE_PATH  = os.path.join(MODELS_DIR, "vision_xai_last.pth")

# ─── Training ─────────────────────────────────────────────────────────────────
SEED            = 42
BATCH_SIZE      = 8          # Safe for i3 + 8 GB RAM (CPU training)
NUM_EPOCHS      = 20         # Sufficient with transfer learning
LEARNING_RATE   = 1e-4
WEIGHT_DECAY    = 1e-5
EARLY_STOP_PAT  = 5          # Patience for early stopping
SCHEDULER_STEP  = 7          # StepLR step size
SCHEDULER_GAMMA = 0.1

# ─── Data ─────────────────────────────────────────────────────────────────────
IMG_SIZE        = 224        # ResNet-50 input size
TRAIN_SPLIT     = 0.70
VAL_SPLIT       = 0.15
TEST_SPLIT      = 0.15
NUM_WORKERS     = 0          # 0 = main thread (safest on Windows / low-core CPU)

# ─── Class labels ─────────────────────────────────────────────────────────────
CLASS_NAMES     = ["Normal", "Tuberculosis"]
CLASS_WEIGHTS   = None       # Computed dynamically in trainer if None

# ─── Grad-CAM ─────────────────────────────────────────────────────────────────
GRADCAM_LAYER   = "layer4"   # Target layer in ResNet-50
GRADCAM_ALPHA   = 0.5        # Heatmap overlay transparency
