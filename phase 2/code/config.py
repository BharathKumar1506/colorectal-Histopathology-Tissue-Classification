"""
config.py
Central configuration for the Phase 2 dataset audit + data pipeline.
EDIT THE PATHS BELOW to point to where you downloaded each dataset.

Expected folder layout (class name = the immediate parent folder of each image):

    DATA_ROOT/
        NCT-CRC-HE-100K/        ADI/ BACK/ DEB/ LYM/ MUC/ MUS/ NORM/ STR/ TUM/
        CRC-VAL-HE-7K/          ADI/ BACK/ DEB/ LYM/ MUC/ MUS/ NORM/ STR/ TUM/
        CRC-5000/               01_TUMOR/ 02_STROMA/ ... 08_EMPTY/
        NCT-CRC-HE-100K-NONORM/ ADI/ BACK/ DEB/ LYM/ MUC/ MUS/ NORM/ STR/ TUM/
"""

from pathlib import Path

# ----------------------------------------------------------------------
# 1. EDIT THIS: root folder that contains the four dataset folders
# ----------------------------------------------------------------------
DATA_ROOT = Path(r"D:\CRC_PROJECT\data")

# Output folder for all CSVs, reports and figures
OUT_DIR = Path("./phase2_outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------
# 2. Dataset definitions
#    role            -> how the dataset may be used (documentation only)
#    split           -> value written into the "split" CSV column
#    is_locked_test  -> True ONLY for the external test set
# ----------------------------------------------------------------------
DATASETS = {
    "NCT-CRC-HE-100K": {
        "folder": DATA_ROOT / "NCT-CRC-HE-100K",
        "split": "train_val_pool",     # later split into train / val
        "role": "Main training dataset + internal validation",
        "is_locked_test": False,
    },
    "CRC-VAL-HE-7K": {
        "folder": DATA_ROOT / "CRC-VAL-HE-7K",
        "split": "external_test",
        "role": "LOCKED external test only",
        "is_locked_test": True,
    },
    "CRC-5000": {
        "folder": DATA_ROOT / "CRC-5000",
        "split": "benchmark",
        "role": "Secondary benchmark only",
        "is_locked_test": False,
    },
    "NCT-NONORM": {
        "folder": DATA_ROOT / "NCT-CRC-HE-100K-NONORM",
        "split": "bias_audit",
        "role": "Bias / stain-colour robustness audit only",
        "is_locked_test": False,
    },
}

# Valid image extensions
IMG_EXTS = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}

# Image size used everywhere downstream
IMG_SIZE = 224

# Near-duplicate perceptual-hash threshold (Hamming distance).
# <= this value is flagged as a near-duplicate.
PHASH_THRESHOLD = 5

# Train/validation split (applied to NCT-CRC-HE-100K ONLY)
VAL_FRACTION = 0.20
RANDOM_SEED = 42
