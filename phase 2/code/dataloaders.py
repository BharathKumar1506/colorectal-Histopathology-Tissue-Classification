"""
dataloaders.py  (Pipeline tasks 1-7 + transforms)

Builds dataloaders for: train, val, locked external test, benchmark, bias audit.
Defines three transform regimes:
  - train      : resize, normalize, flips, 90-deg rotation, mild colour jitter
  - eval       : resize, to-tensor, normalize, NO random augmentation
  - robustness : strong stain jitter, grayscale, (and a no-normalize option)

Running this file prints the verification block:
  class-to-index mapping, samples per split, batch image shape, batch label shape.

Import elsewhere:
    from dataloaders import build_loaders, get_transforms
"""

import json

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from config import OUT_DIR, IMG_SIZE


def load_mean_std():
    stats = json.loads((OUT_DIR / "train_mean_std.json").read_text())
    return stats["mean"], stats["std"]


def get_transforms(mean, std):
    normalize = transforms.Normalize(mean=mean, std=std)

    train_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomChoice([
            transforms.RandomRotation((90, 90)),
            transforms.RandomRotation((180, 180)),
            transforms.RandomRotation((270, 270)),
            transforms.RandomRotation((0, 0)),
        ]),
        transforms.ColorJitter(brightness=0.1, contrast=0.1,
                               saturation=0.1, hue=0.02),   # mild
        transforms.ToTensor(),
        normalize,
    ])

    eval_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        normalize,
    ])

    # Robustness: strong stain jitter + grayscale (normalized)
    robustness_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ColorJitter(brightness=0.4, contrast=0.4,
                               saturation=0.4, hue=0.1),     # strong stain jitter
        transforms.RandomGrayscale(p=1.0),
        transforms.ToTensor(),
        normalize,
    ])

    # Robustness: NO normalization (used on NCT-NONORM)
    robustness_nonorm_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
    ])

    return {"train": train_tf, "eval": eval_tf,
            "robustness": robustness_tf, "robustness_nonorm": robustness_nonorm_tf}


class HistoDataset(Dataset):
    def __init__(self, csv_path, transform, class_to_idx):
        self.df = pd.read_csv(csv_path)
        self.transform = transform
        self.class_to_idx = class_to_idx

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(row["image_path"]).convert("RGB")   # always RGB
        label = self.class_to_idx[row["class_name"]]
        return self.transform(img), label


def build_class_to_idx():
    """Fixed mapping from the train split so labels are consistent everywhere."""
    train = pd.read_csv(OUT_DIR / "nct_crc_train.csv")
    classes = sorted(train["class_name"].unique())
    return {c: i for i, c in enumerate(classes)}


def build_loaders(batch_size=64, num_workers=4):
    mean, std = load_mean_std()
    tf = get_transforms(mean, std)
    class_to_idx = build_class_to_idx()

    specs = {
        "train":      ("nct_crc_train.csv",        tf["train"]),
        "val":        ("nct_crc_val.csv",          tf["eval"]),
        "ext_test":   ("crc_val_locked_test.csv",  tf["eval"]),
        "benchmark":  ("crc5000_benchmark.csv",    tf["eval"]),
        "bias_audit": ("nct_nonorm_bias_audit.csv", tf["robustness_nonorm"]),
    }

    loaders = {}
    for name, (csv_name, transform) in specs.items():
        path = OUT_DIR / csv_name
        if not path.exists():
            print(f"[skip] {csv_name} not found")
            continue
        ds = HistoDataset(path, transform, class_to_idx)
        shuffle = (name == "train")
        loaders[name] = DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                                   num_workers=num_workers)
    return loaders, class_to_idx


def main():
    loaders, class_to_idx = build_loaders()
    mean, std = load_mean_std()

    print("=== DATALOADER VERIFICATION ===")
    print("class-to-index mapping:", class_to_idx)
    print("training mean/std:", [round(x, 4) for x in mean],
          [round(x, 4) for x in std])
    print("\nsamples per split:")
    for name, dl in loaders.items():
        print(f"  {name:12s}: {len(dl.dataset)} samples")

    imgs, labels = next(iter(loaders["train"]))
    print("\nbatch image shape:", tuple(imgs.shape))   # [B, 3, 224, 224]
    print("batch label shape:", tuple(labels.shape))   # [B]
    print("images are RGB tensors:", imgs.shape[1] == 3)


if __name__ == "__main__":
    main()
