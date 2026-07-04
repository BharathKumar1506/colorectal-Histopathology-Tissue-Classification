"""
src/config.py
-------------
Phase 3 GOVERNING RULES (Section 1 + Section 2), centralized in one place.

Sections 1 and 2 are not experiments you run - they are the rules every
experiment must obey. This file encodes them so the whole project stays
compliant and automatically passes the Section 9 mandatory checks.

  - Section 1.1 : which dataset is used for what
  - Section 1.2 : the locked external-test rule (+ a guard function)
  - Section 2   : the identical training protocol for every deep model

Import from here everywhere instead of hard-coding values, so all models
share one protocol by construction.
"""

# ============================================================
# SECTION 1.1 - Dataset roles (each dataset has ONE purpose)
# ============================================================
DATASETS = {
    'NCT-CRC-HE-100K': {
        'role': 'train_val',
        'csv_train': 'nct_crc_train.csv',
        'csv_val':   'nct_crc_val.csv',
        'locked': False,
    },
    'CRC-VAL-HE-7K': {
        'role': 'external_test',
        'csv': 'crc_val_locked_test.csv',
        'locked': True,            # <-- the locked set
    },
    'CRC-5000': {
        'role': 'benchmark',
        'csv': 'crc5000_benchmark.csv',
        'locked': False,
    },
    'NCT-CRC-HE-100K-NONORM': {
        'role': 'bias_audit',
        'csv': 'nct_nonorm_bias_audit.csv',
        'locked': False,
    },
}

# ============================================================
# SECTION 1.2 - Locked external-test rule
# CRC-VAL-HE-7K is used ONLY for the final external test, run ONCE after
# model selection. NEVER for training, validation, tuning, or selection.
# ============================================================
LOCKED_TEST_DATASET = 'CRC-VAL-HE-7K'
LOCKED_TEST_CSV = 'crc_val_locked_test.csv'


def assert_not_locked(csv_name):
    """
    Leakage guard. Call this before using any CSV for training / validation /
    tuning / model selection. Raises if you accidentally reach for the locked
    test set - enforcing Section 1.2 at runtime.
    """
    if str(csv_name).endswith(LOCKED_TEST_CSV):
        raise ValueError(
            "LEAKAGE GUARD (Section 1.2): crc_val_locked_test.csv is the LOCKED "
            "external test. It must NOT be used for training, validation, tuning, "
            "or model selection - only once, in the final external evaluation.")


# ============================================================
# SECTION 2 - General training rule (identical for ALL deep models)
# ============================================================
SEEDS = [42, 43, 44]                  # report results across these seeds

IMG_SIZE = 224
BATCH_SIZE = 64                       # lower to 32/16 for ViT-B / hybrids if OOM
EPOCHS = 5                            # FINAL: all models, all seeds train identically
OPTIMIZER = 'adamw'
LR = 3e-4
WEIGHT_DECAY = 1e-4
LR_SCHEDULE = 'cosine'
EARLY_STOPPING_PATIENCE = 7

MODEL_SELECTION_METRIC = 'macro_f1'   # validation Macro-F1 selects the model
NUM_CLASSES = 9

# full evaluation metric set reported for every model
EVAL_METRICS = ['accuracy', 'balanced_acc', 'macro_f1', 'weighted_f1', 'auroc', 'mcc']

# 9 canonical tissue classes (fixed order defines class_id)
CLASSES = ['ADI', 'BACK', 'DEB', 'LYM', 'MUC', 'MUS', 'NORM', 'STR', 'TUM']


def make_config(seed):
    """
    Build the shared TrainConfig for a given seed, using the Section 2 values
    above. Use this so every model is trained identically:

        from src.config import make_config, SEEDS
        for seed in SEEDS:
            cfg = make_config(seed)
            ...
    """
    from src.training.protocol import TrainConfig
    return TrainConfig(
        epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LR, weight_decay=WEIGHT_DECAY,
        optimizer=OPTIMIZER, patience=EARLY_STOPPING_PATIENCE,
        num_classes=NUM_CLASSES, seed=seed)
