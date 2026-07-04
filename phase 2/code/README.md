# Phase 2 — Dataset Audit & Data Pipeline

Leakage-safe dataset setup, audit, and dataloader pipeline for colorectal
histopathology tissue classification.

## Datasets and their roles

| Dataset | Role | Touch for training/tuning? |
|---|---|---|
| NCT-CRC-HE-100K | Main training + internal validation | Yes (split into train/val) |
| CRC-VAL-HE-7K | **LOCKED external test only** | **NEVER** |
| CRC-5000 (Kather 2016) | Secondary benchmark only | No |
| NCT-NONORM | Bias / stain-colour robustness audit only | No |

## The leakage rule (most important)

CRC-VAL-HE-7K must stay **locked**. It is never used for training, validation,
early stopping, hyperparameter tuning, model selection, threshold tuning,
augmentation tuning, or normalization-statistics calculation. Mean/std is
computed from the **NCT-CRC-HE-100K train split only** and reused everywhere.

## Setup

1. Download the four datasets (e.g. from Zenodo) and arrange them like this:

```
data/
  NCT-CRC-HE-100K/         ADI/ BACK/ DEB/ LYM/ MUC/ MUS/ NORM/ STR/ TUM/
  CRC-VAL-HE-7K/           ADI/ BACK/ DEB/ LYM/ MUC/ MUS/ NORM/ STR/ TUM/
  CRC-5000/                01_TUMOR/ 02_STROMA/ ... 08_EMPTY/
  NCT-CRC-HE-100K-NONORM/  ADI/ BACK/ DEB/ LYM/ MUC/ MUS/ NORM/ STR/ TUM/
```

2. Edit `DATA_ROOT` in `config.py` if your folder names differ.
3. Install dependencies:

```
pip install -r requirements.txt
```

## Run order

```
python audit_datasets.py        # 1. audit + per-dataset CSVs + tables + problem report
python split_train_val.py       # 2. stratified train/val split of NCT only
python duplicate_audit.py       # 3. exact + near-duplicate / leakage audit
python compute_mean_std.py      # 4. mean/std from train split only
python dataloaders.py           # 5. build loaders + verification printout
python make_augmentation_panel.py  # 6. augmentation figure panels
```

## Outputs (written to ./phase2_outputs/)

CSV files:
- `nct_crc_train.csv`, `nct_crc_val.csv`
- `crc_val_locked_test.csv`
- `crc5000_benchmark.csv`
- `nct_nonorm_bias_audit.csv`
- `dataset_audit_summary.csv`
- `all_images_audit.csv` (master), `duplicate_audit.csv`

Each CSV has the required columns: `image_path, dataset_name, split,
class_name, class_id, width, height, channels, file_hash, phash, is_locked_test`
(plus `file_format`).

Reports / tables:
- `dataset_description_table.csv`
- `class_distribution_table.csv`
- `image_problems_report.csv` (corrupt / non-RGB)
- `leakage_risk_report.txt`
- `train_mean_std.json`
- `augmentation_panels/aug_panel_<CLASS>.png`

## Notes

- `class_id` is assigned deterministically by sorted class-folder name.
- Near-duplicate detection uses a BK-tree over pHashes so it scales to ~120k
  images instead of all O(n^2) comparisons. Threshold is set in `config.py`.
- Because NCT-CRC-HE-100K and CRC-VAL-HE-7K share the same source (Kather 2019),
  the cross-dataset pHash check between them is the key leakage test — review any
  HIGH-risk pairs in `leakage_risk_report.txt`.
