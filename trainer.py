# src/trainer.py — Full training pipeline for Vision-XAI

import os
import sys
import time
import json
import copy
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
from sklearn.metrics import (accuracy_score, roc_auc_score,
                             classification_report, confusion_matrix)
from tqdm import tqdm


# ─── Helper: one epoch ────────────────────────────────────────────────────────

def run_epoch(model, loader, criterion, optimizer, device, train=True):
    model.train() if train else model.eval()
    total_loss, all_preds, all_labels, all_probs = 0.0, [], [], []

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for imgs, labels, _ in tqdm(loader, desc="Train" if train else "Val  ", leave=False):
            imgs, labels = imgs.to(device), labels.to(device)
            if train:
                optimizer.zero_grad()
            outputs = model(imgs)
            loss    = criterion(outputs, labels)
            if train:
                loss.backward()
                optimizer.step()

            probs = torch.softmax(outputs, dim=1)[:, 1].detach().cpu().numpy()
            preds = outputs.argmax(dim=1).detach().cpu().numpy()
            total_loss += loss.item() * imgs.size(0)
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs)

    n    = len(all_labels)
    loss = total_loss / n
    acc  = accuracy_score(all_labels, all_preds)
    try:
        auc = roc_auc_score(all_labels, all_probs)
    except ValueError:
        auc = 0.0
    return loss, acc, auc


# ─── Main trainer ─────────────────────────────────────────────────────────────

def train(model, train_loader, val_loader, device="cpu"):
    """
    Full training loop with:
      • Warm-up phase (FC only, frozen backbone)
      • Fine-tune phase (layer4 unfrozen after FINE_TUNE_EPOCH)
      • Early stopping
      • Best-model checkpoint
      • Training curves saved to outputs/
    """
    from src.model import unfreeze_layer4, save_model

    os.makedirs(config.MODELS_DIR, exist_ok=True)
    os.makedirs(config.OUTPUTS_DIR, exist_ok=True)

    FINE_TUNE_EPOCH = 5   # unfreeze layer4 after this many warm-up epochs

    # Compute class weights for imbalanced data
    all_labels = [label for _, label, _ in train_loader.dataset]
    class_counts = np.bincount(all_labels)
    class_weights = torch.tensor(
        1.0 / class_counts, dtype=torch.float).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY)
    scheduler = StepLR(optimizer,
                       step_size=config.SCHEDULER_STEP,
                       gamma=config.SCHEDULER_GAMMA)

    history = {"train_loss": [], "val_loss": [],
               "train_acc": [],  "val_acc": [],
               "train_auc": [],  "val_auc": []}

    best_val_auc   = 0.0
    best_model_wts = copy.deepcopy(model.state_dict())
    patience_ctr   = 0

    print(f"\n{'='*60}")
    print(f"  Training Vision-XAI  |  Device: {str(device).upper()}")
    print(f"  Epochs: {config.NUM_EPOCHS}  |  Batch: {config.BATCH_SIZE}")
    print(f"  Fine-tune layer4 after epoch {FINE_TUNE_EPOCH}")
    print(f"{'='*60}\n")

    for epoch in range(1, config.NUM_EPOCHS + 1):
        t0 = time.time()

        # Unfreeze layer4 at the fine-tune epoch
        if epoch == FINE_TUNE_EPOCH + 1:
            unfreeze_layer4(model)
            # Re-create optimizer to include newly unfrozen params
            optimizer = optim.Adam(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=config.LEARNING_RATE * 0.1,
                weight_decay=config.WEIGHT_DECAY)
            scheduler = StepLR(optimizer,
                               step_size=config.SCHEDULER_STEP,
                               gamma=config.SCHEDULER_GAMMA)

        tr_loss, tr_acc, tr_auc = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        vl_loss, vl_acc, vl_auc = run_epoch(model, val_loader,   criterion, optimizer, device, train=False)
        scheduler.step()

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(vl_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(vl_acc)
        history["train_auc"].append(tr_auc)
        history["val_auc"].append(vl_auc)

        elapsed = time.time() - t0
        print(f"Epoch {epoch:>3}/{config.NUM_EPOCHS} "
              f"| T-Loss:{tr_loss:.4f} T-Acc:{tr_acc:.4f} T-AUC:{tr_auc:.4f} "
              f"| V-Loss:{vl_loss:.4f} V-Acc:{vl_acc:.4f} V-AUC:{vl_auc:.4f} "
              f"| {elapsed:.1f}s")

        # Save best model
        if vl_auc > best_val_auc:
            best_val_auc   = vl_auc
            best_model_wts = copy.deepcopy(model.state_dict())
            save_model(model, config.MODEL_SAVE_PATH,
                       extra={"epoch": epoch, "val_auc": vl_auc, "val_acc": vl_acc})
            patience_ctr = 0
            print(f"  ✔ New best model saved  (Val AUC = {vl_auc:.4f})")
        else:
            patience_ctr += 1
            if patience_ctr >= config.EARLY_STOP_PAT:
                print(f"\nEarly stopping triggered after {epoch} epochs.")
                break

    # Save last checkpoint & history
    save_model(model, config.LAST_SAVE_PATH)
    with open(os.path.join(config.OUTPUTS_DIR, "history.json"), "w") as f:
        json.dump(history, f, indent=2)

    # Restore best weights
    model.load_state_dict(best_model_wts)
    print(f"\nTraining complete. Best Val AUC = {best_val_auc:.4f}")
    _plot_curves(history)
    return model, history


# ─── Evaluation on test set ───────────────────────────────────────────────────

def evaluate(model, test_loader, device="cpu"):
    model.eval()
    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for imgs, labels, _ in tqdm(test_loader, desc="Test "):
            imgs = imgs.to(device)
            out  = model(imgs)
            prob = torch.softmax(out, dim=1)[:, 1].cpu().numpy()
            pred = out.argmax(dim=1).cpu().numpy()
            all_preds.extend(pred)
            all_labels.extend(labels.numpy())
            all_probs.extend(prob)

    acc = accuracy_score(all_labels, all_preds)
    try:
        auc = roc_auc_score(all_labels, all_probs)
    except ValueError:
        auc = 0.0
    cm  = confusion_matrix(all_labels, all_preds)
    cr  = classification_report(all_labels, all_preds,
                                 target_names=config.CLASS_NAMES)

    print(f"\n{'='*50}")
    print(f"  TEST RESULTS")
    print(f"  Accuracy : {acc:.4f}")
    print(f"  ROC-AUC  : {auc:.4f}")
    print(f"\nClassification Report:\n{cr}")
    print(f"Confusion Matrix:\n{cm}")
    print(f"{'='*50}\n")

    # Save confusion matrix plot
    _plot_confusion_matrix(cm)
    # Save ROC curve
    _plot_roc(all_labels, all_probs)

    results = {"accuracy": acc, "roc_auc": auc,
               "confusion_matrix": cm.tolist(),
               "report": cr}
    with open(os.path.join(config.OUTPUTS_DIR, "test_results.json"), "w") as f:
        json.dump({"accuracy": acc, "roc_auc": auc,
                   "confusion_matrix": cm.tolist()}, f, indent=2)
    return results


# ─── Plotting helpers ─────────────────────────────────────────────────────────

def _plot_curves(history):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    epochs = range(1, len(history["train_loss"]) + 1)

    axes[0].plot(epochs, history["train_loss"], label="Train")
    axes[0].plot(epochs, history["val_loss"],   label="Val")
    axes[0].set_title("Loss"); axes[0].legend()

    axes[1].plot(epochs, history["train_acc"],  label="Train")
    axes[1].plot(epochs, history["val_acc"],    label="Val")
    axes[1].set_title("Accuracy"); axes[1].legend()

    axes[2].plot(epochs, history["train_auc"],  label="Train")
    axes[2].plot(epochs, history["val_auc"],    label="Val")
    axes[2].set_title("ROC-AUC"); axes[2].legend()

    plt.tight_layout()
    out = os.path.join(config.OUTPUTS_DIR, "training_curves.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"[Plot] Training curves → {out}")


def _plot_confusion_matrix(cm):
    import seaborn as sns
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=config.CLASS_NAMES,
                yticklabels=config.CLASS_NAMES, ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    out = os.path.join(config.OUTPUTS_DIR, "confusion_matrix.png")
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"[Plot] Confusion matrix → {out}")


def _plot_roc(labels, probs):
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(labels, probs)
    auc = roc_auc_score(labels, probs)
    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, label=f"AUC = {auc:.4f}")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("FPR"); plt.ylabel("TPR")
    plt.title("ROC Curve"); plt.legend()
    out = os.path.join(config.OUTPUTS_DIR, "roc_curve.png")
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"[Plot] ROC curve → {out}")
