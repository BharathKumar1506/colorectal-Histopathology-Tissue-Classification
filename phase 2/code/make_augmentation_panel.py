"""
make_augmentation_panel.py  (Pipeline expected outcome: augmentation figure)

For each class, saves a panel with 5 original images (top row) and 5 augmented
images (bottom row) using the TRAIN transform (minus normalization, so colours
stay viewable). One PNG per class + a note row with the class name.

Run AFTER compute_mean_std.py:  python make_augmentation_panel.py
"""

import json

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
from torchvision import transforms

from config import OUT_DIR, IMG_SIZE

N_PER_CLASS = 5


def viewable_train_aug():
    # Same geometric/colour augments as training, but no ToTensor/Normalize
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomChoice([
            transforms.RandomRotation((90, 90)),
            transforms.RandomRotation((180, 180)),
            transforms.RandomRotation((270, 270)),
        ]),
        transforms.ColorJitter(brightness=0.1, contrast=0.1,
                               saturation=0.1, hue=0.02),
    ])


def main():
    train = pd.read_csv(OUT_DIR / "nct_crc_train.csv")
    aug = viewable_train_aug()
    panel_dir = OUT_DIR / "augmentation_panels"
    panel_dir.mkdir(exist_ok=True)

    for cls in sorted(train["class_name"].unique()):
        sample = train[train["class_name"] == cls].head(N_PER_CLASS)
        if len(sample) < N_PER_CLASS:
            continue

        fig, axes = plt.subplots(2, N_PER_CLASS, figsize=(3 * N_PER_CLASS, 6))
        fig.suptitle(f"Class: {cls}  (top = original, bottom = augmented)",
                     fontsize=14)
        for col, (_, row) in enumerate(sample.iterrows()):
            img = Image.open(row["image_path"]).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
            axes[0, col].imshow(img); axes[0, col].axis("off")
            axes[1, col].imshow(aug(img)); axes[1, col].axis("off")
        axes[0, 0].set_ylabel("original", fontsize=11)
        axes[1, 0].set_ylabel("augmented", fontsize=11)
        plt.tight_layout()
        out = panel_dir / f"aug_panel_{cls}.png"
        plt.savefig(out, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print("saved", out)

    print(f"\nAll panels saved in {panel_dir}")


if __name__ == "__main__":
    main()
