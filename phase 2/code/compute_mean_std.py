"""
compute_mean_std.py  (Pipeline tasks 8-10)

Computes per-channel mean and std using ONLY the NCT-CRC-HE-100K training split.
These statistics are then reused for val / test / benchmark / bias-audit.

It is a leakage error to compute statistics from CRC-VAL-HE-7K, CRC-5000 or
NCT-NONORM, so this script intentionally reads nct_crc_train.csv only.

Run AFTER split_train_val.py:  python compute_mean_std.py
"""

import json

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm

from config import OUT_DIR, IMG_SIZE


class PlainDataset(Dataset):
    def __init__(self, df):
        self.paths = df["image_path"].tolist()
        self.tf = transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),               # scales to [0,1]
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.tf(img)


def main():
    train_df = pd.read_csv(OUT_DIR / "nct_crc_train.csv")
    loader = DataLoader(PlainDataset(train_df), batch_size=64,
                        num_workers=4, shuffle=False)

    # Welford-style running sums over all pixels
    n_pixels = 0
    channel_sum = torch.zeros(3)
    channel_sq_sum = torch.zeros(3)

    for batch in tqdm(loader, desc="Computing mean/std (train only)"):
        # batch: [B, 3, H, W]
        b, c, h, w = batch.shape
        n_pixels += b * h * w
        channel_sum += batch.sum(dim=[0, 2, 3])
        channel_sq_sum += (batch ** 2).sum(dim=[0, 2, 3])

    mean = channel_sum / n_pixels
    std = torch.sqrt(channel_sq_sum / n_pixels - mean ** 2)

    stats = {"mean": mean.tolist(), "std": std.tolist(),
             "computed_from": "NCT-CRC-HE-100K train split only",
             "image_size": IMG_SIZE}
    (OUT_DIR / "train_mean_std.json").write_text(json.dumps(stats, indent=2))

    print("Training-set mean:", [round(x, 4) for x in mean.tolist()])
    print("Training-set std :", [round(x, 4) for x in std.tolist()])
    print("Saved to train_mean_std.json (reuse for ALL other splits).")


if __name__ == "__main__":
    main()
