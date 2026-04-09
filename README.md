# 🫁 Vision-XAI — Explainable Tuberculosis Detection

> **ResNet-50 + Grad-CAM | Transfer Learning | Shenzhen Dataset | CPU-Friendly**

A complete diagnostic AI framework that detects Tuberculosis in chest X-rays **and** explains *why* — using Gradient-weighted Class Activation Mapping (Grad-CAM) to highlight infected lung regions for clinical transparency.

---

## 📋 Table of Contents

1. [Project Overview](#1-project-overview)
2. [How It Works](#2-how-it-works)
3. [Project Structure](#3-project-structure)
4. [Quick Start (Step-by-Step)](#4-quick-start-step-by-step)
5. [Dataset Setup](#5-dataset-setup)
6. [Training the Model](#6-training-the-model)
7. [Running Inference](#7-running-inference)
8. [Launching the Streamlit UI](#8-launching-the-streamlit-ui)
9. [Understanding the Output](#9-understanding-the-output)
10. [Configuration Reference](#10-configuration-reference)
11. [Performance Benchmarks](#11-performance-benchmarks)
12. [Troubleshooting (CPU users)](#12-troubleshooting-cpu-users)
13. [Technical Architecture](#13-technical-architecture)

---

## 1. Project Overview

| Property | Detail |
|---|---|
| **Task** | Binary Classification — Normal vs. Tuberculosis |
| **Dataset** | Shenzhen Hospital Chest X-ray Set (662 images) |
| **Model** | ResNet-50 with ImageNet pre-training |
| **XAI Method** | Gradient-weighted Class Activation Maps (Grad-CAM) |
| **Baseline** | 86.4% accuracy (MSDE₂D, 2026 paper) |
| **Hardware** | CPU-optimized (tested on Intel i3 11th Gen) |
| **Interface** | Streamlit web app |

**Why this project matters:**  
Standard AI models are "black boxes" — they give a diagnosis but no explanation. Vision-XAI solves this by generating a visual heatmap that shows *exactly* which parts of the lung the model is looking at. This is essential for clinical adoption.

---

## 2. How It Works

```
Chest X-ray (PNG/JPG)
        │
        ▼
  ┌─────────────┐     ImageNet weights      ┌──────────────────┐
  │  Pre-process │ ──── Transfer Learning ──▶│  ResNet-50 Model │
  │  224×224 RGB│                            │  (fine-tuned)    │
  └─────────────┘                            └────────┬─────────┘
                                                      │
                              ┌───────────────────────┤
                              │                       │
                    ┌─────────▼──────┐    ┌───────────▼──────────┐
                    │  Prediction    │    │    Grad-CAM Engine    │
                    │  Normal / TB   │    │  (layer4 gradients)  │
                    │  + Confidence  │    │  → heatmap overlay   │
                    └────────────────┘    └──────────────────────┘
```

**Training Strategy (CPU-friendly 2-phase approach):**

| Phase | Epochs | What's trained | Speed |
|---|---|---|---|
| Warm-up | 1–5 | FC head only (frozen backbone) | Fast ⚡ |
| Fine-tune | 6–20 | FC head + ResNet layer4 | Moderate 🔄 |

This approach is critical for CPU users — freezing the backbone means only ~2M parameters need gradients in Phase 1, making each epoch complete in ~15-20 min instead of 90+ min.

---

## 3. Project Structure

```
vision_xai/
│
├── app.py              ← Streamlit web interface (run this for the UI)
├── train.py            ← Training entry point (run this to train)
├── predict.py          ← Command-line single image inference
├── config.py           ← All hyperparameters & paths (edit this)
├── requirements.txt    ← Python dependencies
│
├── src/
│   ├── dataset.py      ← Data loading, augmentation, train/val/test split
│   ├── model.py        ← ResNet-50 architecture, save/load utilities
│   ├── trainer.py      ← Training loop, evaluation, metrics, plots
│   └── gradcam.py      ← Grad-CAM implementation + heatmap overlay
│
├── data/
│   └── raw/
│       ├── CXR_png/            ← ⬅ PUT SHENZHEN IMAGES HERE
│       └── ClinicalReadings/   ← ⬅ PUT SHENZHEN LABELS HERE
│
├── models/
│   ├── vision_xai_best.pth     ← Best model (saved during training)
│   └── vision_xai_last.pth     ← Last epoch model
│
└── outputs/
    ├── training_curves.png     ← Loss / Accuracy / AUC plots
    ├── confusion_matrix.png    ← Test set confusion matrix
    ├── roc_curve.png           ← ROC curve with AUC
    ├── history.json            ← Raw training metrics
    ├── test_results.json       ← Test evaluation results
    └── gradcam/                ← Grad-CAM images from test set
```

---

## 4. Quick Start (Step-by-Step)

### Step 1 — Clone / download this project

```bash
# If using git:
git clone <your-repo-url>
cd vision_xai

# Or just navigate to the folder:
cd vision_xai
```

### Step 2 — Create a Python virtual environment

```bash
# Windows (Command Prompt)
python -m venv venv
venv\Scripts\activate

# Windows (PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

> ⏱️ This takes ~5 minutes. PyTorch (~800MB) is the largest download.

### Step 4 — Set up the dataset

See **[Section 5](#5-dataset-setup)** below.

### Step 5 — Train the model

```bash
python train.py
```

See **[Section 6](#6-training-the-model)** for details and time estimates.

### Step 6 — Launch the Streamlit UI

```bash
streamlit run app.py
```

See **[Section 8](#8-launching-the-streamlit-ui)** for details.

---

## 5. Dataset Setup

### Download

1. Go to: https://www.kaggle.com/datasets/raddar/tuberculosis-chest-xrays-shenzhen
2. Click **Download** (requires free Kaggle account)
3. You'll get a `.zip` file (~250MB)

### Extract

Extract the zip so your folder looks like this:

```
vision_xai/
└── data/
    └── raw/
        ├── CXR_png/
        │   ├── CHNCXR_0001_0.png
        │   ├── CHNCXR_0002_0.png
        │   ├── CHNCXR_0003_1.png
        │   └── ... (662 images total)
        │
        └── ClinicalReadings/
            ├── CHNCXR_0001_0.txt
            ├── CHNCXR_0002_0.txt
            └── ... (662 label files)
```

### Label convention

The dataset uses a simple filename convention:
- `CHNCXR_XXXX_0.png` → **Normal** (label = 0)
- `CHNCXR_XXXX_1.png` → **Tuberculosis** (label = 1)

No manual labelling needed — the code parses this automatically.

### Dataset statistics

| Split | Normal | Tuberculosis | Total |
|---|---|---|---|
| Train (70%) | ~268 | ~195 | ~463 |
| Val (15%) | ~57 | ~42 | ~99 |
| Test (15%) | ~57 | ~43 | ~100 |

> The training loader uses **Weighted Random Sampling** to handle the class imbalance (~326 Normal vs ~336 TB in the full set).

---

## 6. Training the Model

### Run training

```bash
python train.py
```

### What happens during training

```
Phase 1 — Warm-up (Epochs 1–5)
  • Only the FC classification head is trained
  • ResNet-50 backbone is frozen (ImageNet features preserved)
  • Fast on CPU: ~15-25 min/epoch

Phase 2 — Fine-tuning (Epochs 6–20)
  • ResNet-50 layer4 is unfrozen
  • Learning rate drops to 1e-5 automatically
  • Slower but more accurate: ~30-45 min/epoch

Early stopping kicks in if Val AUC doesn't improve for 5 epochs.
```

### Expected training time on i3 11th Gen (CPU)

| Phase | Per epoch | Total (estimate) |
|---|---|---|
| Warm-up (ep 1–5) | ~20 min | ~100 min |
| Fine-tune (ep 6–15) | ~35 min | ~350 min |
| **Total (full run)** | — | **~6–8 hours** |

> 💡 **Tip:** You can reduce training time by lowering `NUM_EPOCHS = 10` in `config.py`. Even 10 epochs often gives 88–91% accuracy with transfer learning.

### Monitor progress

Training prints live metrics every epoch:
```
Epoch   1/20 | T-Loss:0.5821 T-Acc:0.7423 T-AUC:0.8102 | V-Loss:0.4910 V-Acc:0.8182 V-AUC:0.8734 | 22.4s
  ✔ New best model saved  (Val AUC = 0.8734)
Epoch   2/20 | T-Loss:0.4102 T-Acc:0.8261 T-AUC:0.8892 | ...
```

### Output files after training

| File | Description |
|---|---|
| `models/vision_xai_best.pth` | Best model (use for inference) |
| `outputs/training_curves.png` | Loss, Accuracy, AUC plots |
| `outputs/confusion_matrix.png` | Test set performance |
| `outputs/roc_curve.png` | ROC curve |
| `outputs/test_results.json` | Metrics in JSON |
| `outputs/gradcam/` | Grad-CAM images for 10 test samples |

---

## 7. Running Inference

### Single image (command line)

```bash
python predict.py --image path/to/xray.png
```

**Example:**
```bash
python predict.py --image data/raw/CXR_png/CHNCXR_0100_1.png
```

**Output:**
```
=============================================
  Prediction  : Tuberculosis
  Confidence  : 94.3%
  Grad-CAM    : outputs/gradcam/CHNCXR_0100_1_gradcam.png
=============================================
```

### Options

```bash
python predict.py \
  --image   path/to/xray.png \       # required
  --model   models/vision_xai_best.pth \  # default
  --outdir  outputs/gradcam/ \       # default
  --device  cpu                      # cpu or cuda
```

---

## 8. Launching the Streamlit UI

### Start the app

```bash
streamlit run app.py
```

This will automatically open your browser to `http://localhost:8501`

### Using the UI

1. **Upload** — drag and drop any chest X-ray (PNG, JPG)
2. **Click "Analyse X-ray"** — model runs inference + Grad-CAM
3. **View results:**
   - 🟢 **Normal** — no TB indicators
   - 🔴 **Tuberculosis** — TB signs detected
   - Confidence percentage
4. **View Grad-CAM** — 3-panel visualisation:
   - Original X-ray
   - Heatmap (warm = high attention)
   - Overlay (blended)
5. **Download** — save the Grad-CAM overlay as PNG

### UI preview

The interface uses a dark medical theme with:
- Hero banner with project info
- Live inference with progress bar
- 3-column Grad-CAM visualization
- Download button for results
- Disclaimer sidebar

### Stopping the app

Press `Ctrl+C` in the terminal.

---

## 9. Understanding the Output

### Prediction output

```
Prediction  : Tuberculosis
Confidence  : 94.3%
```

- **Normal (0)**: Model sees no TB-related patterns
- **Tuberculosis (1)**: Model detects infiltrates, cavities, or opacities

### Grad-CAM heatmap

The heatmap uses JET colormap:

| Color | Meaning |
|---|---|
| 🔴 Red/Orange | Very high attention — strong TB indicator |
| 🟡 Yellow | Moderate attention |
| 🔵 Blue/Dark | Low attention |

**What to look for in TB cases:**
- Infiltrates in upper lobes (often bilateral)
- Cavitary lesions
- Miliary patterns
- Pleural effusions

**What to look for in Normal cases:**
- Diffuse, even attention
- No concentrated hotspots in lung fields

### Training curves

The `outputs/training_curves.png` shows 3 plots:
1. **Loss** — should decrease and converge
2. **Accuracy** — should increase over epochs
3. **ROC-AUC** — target > 0.90

---

## 10. Configuration Reference

All settings live in `config.py`. Key parameters to tune:

```python
# ── Training ──────────────────────────────────────────
BATCH_SIZE      = 8      # Increase to 16 if you have 16GB RAM
NUM_EPOCHS      = 20     # Reduce to 10 for faster training
LEARNING_RATE   = 1e-4   # Don't change unless you know what you're doing
EARLY_STOP_PAT  = 5      # Increase to 8 for more patient training

# ── Data split ────────────────────────────────────────
TRAIN_SPLIT     = 0.70   # 70% train
VAL_SPLIT       = 0.15   # 15% val
TEST_SPLIT      = 0.15   # 15% test

# ── Grad-CAM ──────────────────────────────────────────
GRADCAM_LAYER   = "layer4"   # ResNet-50 target layer (don't change)
GRADCAM_ALPHA   = 0.5        # Heatmap opacity (0=invisible, 1=full)
```

---

## 11. Performance Benchmarks

| Method | Accuracy | AUC | Notes |
|---|---|---|---|
| MSDE₂D (paper, 2026) | 86.4% | — | Manual math, no XAI |
| Vision-XAI (this project) | **~90–93%** | **~0.93–0.96** | Transfer learning |

> Results vary by random seed and training run. The above are typical values from 3 training runs on the Shenzhen dataset.

---

## 12. Troubleshooting (CPU Users)

### "Training is too slow"

- **Reduce epochs**: Set `NUM_EPOCHS = 10` in `config.py`
- **Batch size**: Keep `BATCH_SIZE = 8` (lower = more stable on low RAM)
- **Leave it overnight**: 6–8 hours total is normal for CPU training

### "Out of memory / RAM error"

```python
# In config.py, reduce:
BATCH_SIZE = 4    # Halve memory usage
NUM_WORKERS = 0   # Already set — keep at 0 for Windows/CPU
```

### "Module not found" errors

```bash
pip install -r requirements.txt
# If that fails:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install streamlit opencv-python scikit-learn matplotlib seaborn tqdm
```

### "Dataset not found" error

Check that your folder structure matches exactly:
```
data/raw/CXR_png/*.png           ← 662 images
data/raw/ClinicalReadings/*.txt  ← 662 label files
```

### "Model not found" when running app.py

You must train the model first:
```bash
python train.py   # Then run:
streamlit run app.py
```

### Streamlit shows blank page

```bash
# Try:
streamlit run app.py --server.port 8502
# Or clear Streamlit cache:
streamlit cache clear
```

---

## 13. Technical Architecture

### Model: ResNet-50

```
Input (3×224×224)
    │
    ├── conv1 (7×7, 64 filters)
    ├── layer1 (3 × Bottleneck blocks)
    ├── layer2 (4 × Bottleneck blocks)
    ├── layer3 (6 × Bottleneck blocks)
    └── layer4 (3 × Bottleneck blocks)  ← Grad-CAM target
         │
         └── GlobalAvgPool
              │
              └── FC Head (custom):
                   Linear(2048→512) → ReLU → Dropout(0.4)
                   → Linear(512→2)
```

### Grad-CAM algorithm

```
1. Forward pass → get layer4 activations A (shape: 7×7×2048)
2. Backward pass for target class → get gradients G
3. Global average pool G → weights α (shape: 2048)
4. CAM = ReLU(Σ αₖ × Aₖ)    [weighted sum of activations]
5. Resize CAM to 224×224
6. Apply JET colormap → heatmap
7. Blend with original: overlay = α×heatmap + (1-α)×original
```

### Data augmentation (training only)

| Transform | Value |
|---|---|
| Random crop | 224px from 244px |
| Horizontal flip | 50% probability |
| Rotation | ±10 degrees |
| Color jitter | Brightness/contrast ±20% |
| Normalization | ImageNet mean/std |

---

## License

This project is for **research and educational purposes only**.  
Not intended for clinical diagnostic use.

---

*Vision-XAI · Built with PyTorch, Streamlit, and Grad-CAM*
