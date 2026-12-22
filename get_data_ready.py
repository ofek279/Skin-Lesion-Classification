"""
EfficientNet Training Script for HAM10000 Skin Lesion Classification
=====================================================================

Dataset: HAM10000 (Human Against Machine with 10000 training images)
Available at: https://www.kaggle.com/datasets/kmader/skin-lesion-analysis-toward-melanoma-detection

Classes (7):
    - akiec: Actinic keratoses and intraepithelial carcinoma
    - bcc:   Basal cell carcinoma
    - bkl:   Benign keratosis-like lesions
    - df:    Dermatofibroma
    - mel:   Melanoma
    - nv:    Melanocytic nevi
    - vasc:  Vascular lesions

Requirements:
    pip install torch torchvision timm pandas scikit-learn pillow tqdm matplotlib seaborn

Directory structure expected:
    data/
      HAM10000_metadata.csv
      HAM10000_images_part_1/   (*.jpg)
      HAM10000_images_part_2/   (*.jpg)
"""

import os
import random
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import timm

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight



# ──────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────
CONFIG = {
    "data_dir": "data",  # root folder with CSV + images
    "image_dirs": [  # folders to scan for images
        "HAM10000_images_part_1",
        "HAM10000_images_part_2",
    ],
    "csv_file": "HAM10000_metadata.csv",

    # Model
    "model_name": "efficientnet_b3",  # model name
    "num_classes": 7,
    "image_size": 300,

    # Training
    "batch_size": 16,
    "num_epochs": 30,
    "learning_rate": 5e-5,
    "weight_decay": 1e-3,
    "scheduler_patience": 3,
    "early_stopping_patience": 7,
    "loss_fn": "cross_entropy",
    "focal_gamma":2.0,
    "label_smoothing": 0.1,
    "cb_beta":0.9999,
    "attention_type" : "se",

    # Misc
    "seed": 42,
    "num_workers": min(4, os.cpu_count() // 2),  # number of cpus used to load images and read csv etc.
    "checkpoint_path": "best_model.pth",
    "device": "cuda" if torch.cuda.is_available() else "cpu",  # device
}

CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
CLASS_LABELS = {name: idx for idx, name in enumerate(CLASS_NAMES)}  # mapping of the class names


# ──────────────────────────────────────────────
# Reproducibility
# ──────────────────────────────────────────────
def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


seed_everything(CONFIG["seed"])


# ──────────────────────────────────────────────
# Dataset
# ──────────────────────────────────────────────
class HAM10000Dataset(Dataset):
    """HAM10000 skin lesion dataset."""

    def __init__(self, df, image_path_map, transform=None):
        self.df = df.reset_index(drop=True)
        self.image_path_map = image_path_map  # image_id->full path
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = self.image_path_map[row["image_id"]]
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        label = CLASS_LABELS[row["dx"]]
        return image, label


# ──────────────────────────────────────────────
# Data loading helpers
# ──────────────────────────────────────────────
def build_image_path_map(data_dir, image_dirs):
    """Scan image folders and return {image_id: path} dict."""
    path_map = {}
    for folder in image_dirs:
        folder_path = Path(data_dir) / folder
        if not folder_path.exists():
            print(f"[WARNING] Image folder not found: {folder_path}")
            continue
        for img_path in folder_path.glob("*.jpg"):
            image_id = img_path.stem
            path_map[image_id] = str(img_path)
    return path_map


def get_transforms(image_size, split="train"):
    # EfficientNet pretrained on ImageNet — use its normalisation stats
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]

    if split == "train":
        return transforms.Compose([
            # ── Spatial ───────────────────────────────────────────────────
            transforms.Resize((image_size + 40, image_size + 40)),
            transforms.RandomCrop(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(45),                        # was 20
            transforms.RandomPerspective(distortion_scale=0.3,   # NEW — simulates camera angle
                                         p=0.3),
            transforms.RandomResizedCrop(                         # NEW — random zoom
                image_size,
                scale=(0.75, 1.0),
                ratio=(0.9, 1.1),
            ),
            # ── Colour ────────────────────────────────────────────────────
            transforms.ColorJitter(                               # stronger than before
                brightness=0.4,   # was 0.2
                contrast=0.4,     # was 0.2
                saturation=0.4,   # was 0.2
                hue=0.15,         # was 0.1
            ),
            transforms.RandomGrayscale(p=0.05),                  # NEW — rare grayscale
            # ── Tensor + erase ────────────────────────────────────────────
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
            transforms.RandomErasing(                             # NEW — occlusion robustness
                p=0.3,
                scale=(0.02, 0.15),
                ratio=(0.3, 3.3),
                value=0,
            ),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])

def prepare_data(config=CONFIG):
    """
    Loads the dataset and splits it into train, validation, and test sets.

    Steps:
        1. Fetches the dataset path
        2. Loads the metadata CSV mapping image IDs to diagnosis labels
        3. Builds a {image_id -> file path} dictionary from both image folders
        4. Splits data into 70% train / 15% val / 15% test (stratified by class)

    Args:
        config (dict): configuration dictionary, defaults to CONFIG

    Returns:
        train_df, val_df, test_df (DataFrame): split dataframes
        image_path_map (dict): {image_id -> file path}
    """
    # Get the local path to the dataset
    data_dir = get_data_path()

    # Load the metadata CSV which maps each image_id to its diagnosis label (dx)
    df = pd.read_csv(Path(data_dir) / "HAM10000_metadata.csv")

    # Build a dict {image_id -> file path} by scanning both image folders
    image_path_map = build_image_path_map(data_dir, config["image_dirs"])

    # Split the data into train set (70%), validation set (15%) and test set (15%)
    train_df, splitted_df = train_test_split(df, test_size=0.30, stratify=df["dx"], random_state=config["seed"])
    val_df, test_df = train_test_split(splitted_df, test_size=0.50, stratify=splitted_df["dx"],
                                       random_state=config["seed"])

    return train_df, val_df, test_df, image_path_map


def get_dataloaders(config=CONFIG):
    """
    Builds and returns train, validation, and test DataLoaders for the dataset.

    Steps:
        1. Calls prepare_data() to load and split the dataset
        2. Creates Dataset objects with appropriate transforms for each split
        3. Wraps datasets in DataLoaders for batched, parallel loading

    Args:
        config (dict): configuration dictionary, defaults to CONFIG

    Returns:
        train_loader, val_loader, test_loader (DataLoader): ready-to-use data loaders
    """
    train_df, val_df, test_df, image_path_map = prepare_data(config)

    # Create Dataset objects
    train_set = HAM10000Dataset(train_df, image_path_map, get_transforms(config["image_size"], "train"))
    val_set = HAM10000Dataset(val_df, image_path_map, get_transforms(config["image_size"], "val"))
    test_set = HAM10000Dataset(test_df, image_path_map, get_transforms(config["image_size"], "test"))

    # Create DataLoaders for each set
    train_loader = DataLoader(train_set, batch_size=config["batch_size"], shuffle=True,
                              num_workers=config["num_workers"])
    val_loader = DataLoader(val_set, batch_size=config["batch_size"], shuffle=False,
                            num_workers=config["num_workers"])
    test_loader = DataLoader(test_set, batch_size=config["batch_size"], shuffle=False,
                             num_workers=config["num_workers"])

    return train_loader, val_loader, test_loader


