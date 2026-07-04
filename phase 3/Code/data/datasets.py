"""
src/data/datasets.py
--------------------
Dataloaders for the CRC histopathology classification project (Phase 3).

Reads the Phase 2 CSVs (nct_crc_train.csv, nct_crc_val.csv, crc_val_locked_test.csv)
and builds train / val / test loaders using the SAME preprocessing + augmentation
protocol for every model, per the brief's "General Training Rule".

The image paths inside the CSVs point to the dataset folder on disk
(e.g. /content/colab_internship/data/...), so re-download the data into that
same location each Colab session before training.
"""

import json
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# ---- 9 canonical tissue classes (fixed order defines class_id) ----
CLASSES = ['ADI', 'BACK', 'DEB', 'LYM', 'MUC', 'MUS', 'NORM', 'STR', 'TUM']
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}
ID_TO_CLASS = {i: c for c, i in CLASS_TO_ID.items()}

IMG_SIZE = 224  # fixed image size for every model


def load_mean_std(path):
    """Load training-set mean/std computed in Phase 2 (train split only)."""
    with open(path) as f:
        ms = json.load(f)
    return ms['mean'], ms['std']


def build_transforms(mean, std, train=False, grayscale=False, heavy_stain=False):
    """
    Shared preprocessing pipeline.
      train=False  -> resize + (optional grayscale) + normalize   (val / test)
      train=True   -> adds flips, 90-deg rotation, color jitter    (training)
      grayscale    -> grayscale robustness test (Section 7)
      heavy_stain  -> strong stain jitter robustness test (Section 7)
    """
    tfs = [transforms.Resize((IMG_SIZE, IMG_SIZE))]

    if grayscale:
        # keep 3 channels so model input shape is unchanged
        tfs.append(transforms.Grayscale(num_output_channels=3))

    if train:
        tfs += [
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(90),
        ]
        if heavy_stain:
            tfs.append(transforms.ColorJitter(0.4, 0.4, 0.4, 0.1))   # strong stain jitter
        else:
            tfs.append(transforms.ColorJitter(0.1, 0.1, 0.1, 0.05))  # mild (standard)

    tfs += [transforms.ToTensor(), transforms.Normalize(mean, std)]
    return transforms.Compose(tfs)


class CRCDataset(Dataset):
    """A CSV-backed dataset. Each row needs 'image_path' and 'class_id'."""

    def __init__(self, csv_path, transform):
        self.df = pd.read_csv(csv_path).reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row['image_path']).convert('RGB')
        label = int(row['class_id'])
        return self.transform(img), label


def make_loaders(train_csv, val_csv, mean_std_path,
                 batch_size=64, num_workers=2, train_aug=True,
                 test_csv=None, grayscale=False, heavy_stain=False):
    """
    Build the train/val (and optional test) DataLoaders.
    Returns: (loaders_dict, (mean, std))

    Augmentation flags (grayscale / heavy_stain) apply to the TRAIN transform only
    and are used for the Section 7 robustness experiments. For standard training
    leave them False.
    """
    mean, std = load_mean_std(mean_std_path)

    train_tf = build_transforms(mean, std, train=train_aug,
                                grayscale=grayscale, heavy_stain=heavy_stain)
    eval_tf = build_transforms(mean, std, train=False, grayscale=grayscale)

    loaders = {
        'train': DataLoader(CRCDataset(train_csv, train_tf), batch_size=batch_size,
                            shuffle=True, num_workers=num_workers, pin_memory=True),
        'val':   DataLoader(CRCDataset(val_csv, eval_tf), batch_size=batch_size,
                            shuffle=False, num_workers=num_workers, pin_memory=True),
    }
    if test_csv:
        loaders['test'] = DataLoader(CRCDataset(test_csv, eval_tf), batch_size=batch_size,
                                     shuffle=False, num_workers=num_workers, pin_memory=True)
    return loaders, (mean, std)
