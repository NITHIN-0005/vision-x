# src/dataset.py — Data loading, augmentation, and splitting

import os
import glob
import random
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
import albumentations as A
from albumentations.pytorch import ToTensorV2

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


# ─── Label parser ─────────────────────────────────────────────────────────────

def parse_shenzhen_labels(img_dir: str, label_dir: str) -> pd.DataFrame:
    """
    Shenzhen label files are named  CHNCXR_XXXX_X.txt
    The last character before .txt is the class: 0 = normal, 1 = TB.
    e.g.  CHNCXR_0001_0.txt  →  Normal
          CHNCXR_0002_1.txt  →  Tuberculosis
    """
    records = []
    img_paths = sorted(glob.glob(os.path.join(img_dir, "*.png")))
    for img_path in img_paths:
        basename = os.path.splitext(os.path.basename(img_path))[0]  # CHNCXR_XXXX_X
        label_file = os.path.join(label_dir, basename + ".txt")
        if os.path.exists(label_file):
            label = int(basename.split("_")[-1])   # last field
        else:
            # fallback: infer from filename
            label = int(basename[-1])
        records.append({"image_path": img_path, "label": label})
    df = pd.DataFrame(records)
    print(f"[Dataset] Found {len(df)} images  "
          f"(Normal: {(df.label==0).sum()}, TB: {(df.label==1).sum()})")
    return df


def split_dataframe(df: pd.DataFrame, seed: int = config.SEED) -> tuple:
    """Stratified train / val / test split."""
    from sklearn.model_selection import train_test_split
    train_df, temp_df = train_test_split(
        df, test_size=(1 - config.TRAIN_SPLIT),
        stratify=df["label"], random_state=seed)
    relative_val = config.VAL_SPLIT / (config.VAL_SPLIT + config.TEST_SPLIT)
    val_df, test_df = train_test_split(
        temp_df, test_size=(1 - relative_val),
        stratify=temp_df["label"], random_state=seed)
    print(f"[Split] Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


# ─── Transforms ───────────────────────────────────────────────────────────────

def get_transforms(mode: str = "train"):
    """
    Returns torchvision transforms.
    Albumentations are NOT used here to keep dependencies light for CPU users;
    standard torchvision augmentations are sufficient.
    """
    mean = [0.485, 0.456, 0.406]   # ImageNet stats
    std  = [0.229, 0.224, 0.225]

    if mode == "train":
        return transforms.Compose([
            transforms.Resize((config.IMG_SIZE + 20, config.IMG_SIZE + 20)),
            transforms.RandomCrop(config.IMG_SIZE),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    else:   # val / test / inference
        return transforms.Compose([
            transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])


# ─── Dataset class ────────────────────────────────────────────────────────────

class TBDataset(Dataset):
    """
    Chest X-ray dataset that loads images from disk on-the-fly.
    Works with both Shenzhen and Montgomery datasets.
    """

    def __init__(self, dataframe: pd.DataFrame, transform=None):
        self.df        = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row   = self.df.iloc[idx]
        image = Image.open(row["image_path"]).convert("RGB")
        label = int(row["label"])
        if self.transform:
            image = self.transform(image)
        return image, label, row["image_path"]


# ─── DataLoader factory ───────────────────────────────────────────────────────

def get_dataloaders(train_df, val_df, test_df):
    """
    Returns train, val, test DataLoaders.
    Uses WeightedRandomSampler on train to handle class imbalance.
    """
    train_ds = TBDataset(train_df, transform=get_transforms("train"))
    val_ds   = TBDataset(val_df,   transform=get_transforms("val"))
    test_ds  = TBDataset(test_df,  transform=get_transforms("test"))

    # Weighted sampler for imbalanced classes
    class_counts = np.bincount(train_df["label"].values)
    weights_per_class = 1.0 / class_counts
    sample_weights = [weights_per_class[label] for label in train_df["label"].values]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    train_loader = DataLoader(
        train_ds, batch_size=config.BATCH_SIZE,
        sampler=sampler, num_workers=config.NUM_WORKERS, pin_memory=False)
    val_loader = DataLoader(
        val_ds, batch_size=config.BATCH_SIZE,
        shuffle=False, num_workers=config.NUM_WORKERS)
    test_loader = DataLoader(
        test_ds, batch_size=config.BATCH_SIZE,
        shuffle=False, num_workers=config.NUM_WORKERS)

    return train_loader, val_loader, test_loader


# ─── Quick sanity check ───────────────────────────────────────────────────────

if __name__ == "__main__":
    df = parse_shenzhen_labels(config.SHENZHEN_IMG_DIR, config.SHENZHEN_LABEL_DIR)
    train_df, val_df, test_df = split_dataframe(df)
    tl, vl, _ = get_dataloaders(train_df, val_df, val_df)
    imgs, labels, paths = next(iter(tl))
    print(f"Batch shape : {imgs.shape}")
    print(f"Labels      : {labels.tolist()}")
