"""
split_train_val.py  (Tasks 10-11)

Splits ONLY the NCT-CRC-HE-100K pool into train / validation, stratified by class.
Writes nct_crc_train.csv and nct_crc_val.csv.

The locked external test (CRC-VAL-HE-7K), benchmark (CRC-5000) and bias-audit
(NCT-NONORM) sets are NEVER split or touched here.

Run AFTER audit_datasets.py:  python split_train_val.py
"""

import pandas as pd
from sklearn.model_selection import train_test_split

from config import OUT_DIR, VAL_FRACTION, RANDOM_SEED


def main():
    pool = pd.read_csv(OUT_DIR / "nct_crc_full_pool.csv")

    # Stratified split keeps the same class proportions in train and val
    train_df, val_df = train_test_split(
        pool,
        test_size=VAL_FRACTION,
        random_state=RANDOM_SEED,
        stratify=pool["class_name"],
    )

    train_df = train_df.copy()
    val_df = val_df.copy()
    train_df["split"] = "train"
    val_df["split"] = "val"

    train_df.to_csv(OUT_DIR / "nct_crc_train.csv", index=False)
    val_df.to_csv(OUT_DIR / "nct_crc_val.csv", index=False)

    print(f"Train images: {len(train_df)}")
    print(f"Val images:   {len(val_df)}")
    print("\nPer-class counts (train / val):")
    t = train_df["class_name"].value_counts().sort_index()
    v = val_df["class_name"].value_counts().sort_index()
    print(pd.DataFrame({"train": t, "val": v}).fillna(0).astype(int).to_string())
    print("\nLEAKAGE NOTE: CRC-VAL-HE-7K was not used here and stays locked.")


if __name__ == "__main__":
    main()
