"""
phase3/run_baselines.py
-----------------------
Runner for Section 3 (bias baselines + CNN baselines).
Produces the Section 3.3 deliverable files into RESULTS.

Run on Colab (GPU) after:
  1. uploading phase3/ to Drive
  2. re-downloading the data into /content/colab_internship/data
  3. mounting Drive

Designed to be run PIECE BY PIECE (free Colab disconnects), so call:
    run_bias()                 # fast, CPU-ok
    run_resnet50()             # 3 seeds (longest)
    run_other_cnns()           # EfficientNet-B0/B3, ConvNeXt-Tiny
    build_summary()            # combine into summary_table.xlsx
"""

import sys
import os
import pandas as pd

# ----------------------------- paths -----------------------------
PROJECT = '/content/drive/MyDrive/colab_internship'
SRC     = f'{PROJECT}/phase3'
OUT2    = f'{PROJECT}/outputs'                 # Phase 2 CSVs + mean/std
RESULTS = f'{PROJECT}/phase3/results'
CKPTS   = f'{PROJECT}/phase3/checkpoints'

sys.path.insert(0, SRC)
os.makedirs(RESULTS, exist_ok=True)
os.makedirs(CKPTS, exist_ok=True)

TRAIN = f'{OUT2}/nct_crc_train.csv'
VAL   = f'{OUT2}/nct_crc_val.csv'
MS    = f'{OUT2}/train_mean_std.json'

from src.data.datasets import make_loaders
from src.training.protocol import TrainConfig, train_model, evaluate
from src.baselines.cnn_baselines import build_cnn
from src.baselines.bias_baselines import run_all_bias_baselines
from src import config   # single source of truth for EPOCHS, BATCH_SIZE, LR, etc.


# ===================== A) Bias baselines (Section 3.2-A) =====================
def run_bias():
    """LogReg on RGB-mean + SVM on color histogram. CPU-friendly."""
    print("\n===== Bias baselines =====")
    return run_all_bias_baselines(TRAIN, VAL, RESULTS)   # writes Table 1 + 2 CSVs


# ===================== B) CNN baselines (Section 3.2-B) =====================
def _train_cnn(name, seed, loaders, log_name, ckpt_name):
    cfg = TrainConfig(seed=seed, epochs=config.EPOCHS, batch_size=config.BATCH_SIZE,
                      lr=config.LR, num_classes=config.NUM_CLASSES)
    model = build_cnn(name, num_classes=9, pretrained=True)
    model, best_f1, _ = train_model(
        model, loaders, cfg,
        log_csv=f'{RESULTS}/{log_name}',
        ckpt_path=f'{CKPTS}/{ckpt_name}')
    metrics, *_ = evaluate(model, loaders['val'], cfg.device, cfg.num_classes)
    return {'model': name, 'seed': seed, **metrics}


def run_resnet50():
    """ResNet-50 across seeds 42/43/44 (the multi-seed requirement)."""
    loaders, _ = make_loaders(TRAIN, VAL, MS, batch_size=64, num_workers=2)
    rows = []
    for seed in [42, 43, 44]:
        print(f"\n===== ResNet-50 | seed {seed} =====")
        rows.append(_train_cnn('resnet50', seed, loaders,
                               f'resnet50_seed{seed}_log.csv',
                               f'resnet50_seed{seed}.pt'))
    df = pd.DataFrame(rows)
    df.to_csv(f'{RESULTS}/resnet50_val_summary.csv', index=False)
    print(df)
    return df


def run_other_cnns():
    """EfficientNet-B0, EfficientNet-B3, ConvNeXt-Tiny (seed 42 each)."""
    loaders, _ = make_loaders(TRAIN, VAL, MS, batch_size=64, num_workers=2)
    rows = []
    for name, out_csv in [('efficientnet_b0', 'efficientnet_b0_results.csv'),
                          ('efficientnet_b3', 'efficientnet_b3_results.csv'),
                          ('convnext_tiny',   'convnext_tiny_results.csv')]:
        print(f"\n===== {name} | seed 42 =====")
        try:
            row = _train_cnn(name, 42, loaders, f'{name}_log.csv', f'{name}_seed42.pt')
            pd.DataFrame([row]).to_csv(f'{RESULTS}/{out_csv}', index=False)
            rows.append(row)
        except RuntimeError as e:
            # EfficientNet-B3 may OOM on a T4 at batch 64; reduce batch or skip.
            print(f"Skipped {name}: {e}")
    return pd.DataFrame(rows)


# ===================== Summary (Section 3.3) =====================
def build_summary():
    """Combine all baseline result CSVs into summary_table.xlsx (Tables 1 & 2)."""
    # Table 1 - bias
    bias_path = f'{RESULTS}/bias_baseline_table.csv'
    table1 = pd.read_csv(bias_path) if os.path.exists(bias_path) else pd.DataFrame()

    # Table 2 - CNN: gather every *_results / *_val_summary CSV
    cnn_frames = []
    for f in ['resnet50_val_summary.csv', 'efficientnet_b0_results.csv',
              'efficientnet_b3_results.csv', 'convnext_tiny_results.csv']:
        p = f'{RESULTS}/{f}'
        if os.path.exists(p):
            cnn_frames.append(pd.read_csv(p))
    table2 = pd.concat(cnn_frames, ignore_index=True) if cnn_frames else pd.DataFrame()

    with pd.ExcelWriter(f'{RESULTS}/summary_table.xlsx') as xl:
        table1.to_excel(xl, sheet_name='Table1_Bias', index=False)
        table2.to_excel(xl, sheet_name='Table2_CNN', index=False)
    print("Wrote", f'{RESULTS}/summary_table.xlsx')
    return table1, table2


if __name__ == '__main__':
    run_bias()
    run_resnet50()
    run_other_cnns()
    build_summary()
    print("\nSection 3 complete ->", RESULTS)
