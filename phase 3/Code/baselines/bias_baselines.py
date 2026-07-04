"""
src/baselines/bias_baselines.py
-------------------------------
Bias baselines (Section 3.2-A).

Purpose: check whether SIMPLE COLOR information alone can classify the
patches. If a color-only model scores high Macro-F1, the dataset carries
color/stain bias and a deep model might be taking a "color shortcut"
instead of learning real histological morphology.

  - Logistic Regression on RGB-mean   (3 features per image)
  - SVM on color histogram            (per-channel histogram)

Metrics: Accuracy, Balanced Acc, Macro-F1  (Table 1, Section 3.4).

These are lightweight sklearn models, so this module runs fine on CPU
(no GPU needed). It just reads each CSV's `image_path`, so it works
wherever those paths are valid (locally or on Colab).
"""

import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

RESIZE = 64  # small resize -> fast feature extraction, color info preserved


# ----------------------------- features -----------------------------
def _load(path):
    return np.asarray(Image.open(path).convert('RGB').resize((RESIZE, RESIZE)))


def rgb_mean_features(paths):
    """Mean R, G, B per image -> [N, 3]."""
    feats = np.zeros((len(paths), 3), dtype=np.float32)
    for i, p in enumerate(tqdm(paths, desc='RGB-mean')):
        feats[i] = _load(p).reshape(-1, 3).mean(0)
    return feats


def color_histogram_features(paths, bins=32):
    """Normalized per-channel color histogram -> [N, bins*3]."""
    feats = np.zeros((len(paths), bins * 3), dtype=np.float32)
    edges = np.linspace(0, 256, bins + 1)
    for i, p in enumerate(tqdm(paths, desc='color-hist')):
        img = _load(p)
        h = np.concatenate([np.histogram(img[:, :, c], bins=edges)[0] for c in range(3)])
        h = h.astype(np.float32)
        feats[i] = h / (h.sum() + 1e-8)
    return feats


# ----------------------------- helpers -----------------------------
def _metrics(y_true, y_pred):
    return {
        'accuracy':     accuracy_score(y_true, y_pred),
        'balanced_acc': balanced_accuracy_score(y_true, y_pred),
        'macro_f1':     f1_score(y_true, y_pred, average='macro'),
    }


def _interpret(macro_f1):
    if macro_f1 >= 0.70:
        return 'HIGH color bias - color alone classifies very well'
    if macro_f1 >= 0.40:
        return 'MODERATE color signal present'
    return 'LOW - color alone is weak (good: model must learn morphology)'


# ----------------------------- experiments -----------------------------
def run_rgb_mean_lr(train_csv, val_csv, out_csv=None, max_train=None, seed=42):
    """Logistic Regression on RGB-mean features."""
    tr, va = pd.read_csv(train_csv), pd.read_csv(val_csv)
    if max_train:
        tr = tr.sample(min(max_train, len(tr)), random_state=seed)
    Xtr = rgb_mean_features(tr['image_path'].tolist()); ytr = tr['class_id'].values
    Xva = rgb_mean_features(va['image_path'].tolist()); yva = va['class_id'].values

    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    clf.fit(Xtr, ytr)
    m = _metrics(yva, clf.predict(Xva))
    row = {'model': 'Logistic Regression', 'input_feature': 'RGB mean',
           **m, 'interpretation': _interpret(m['macro_f1'])}
    if out_csv:
        pd.DataFrame([row]).to_csv(out_csv, index=False)
    print(row)
    return row


def run_color_histogram_svm(train_csv, val_csv, out_csv=None, max_train=20000, seed=42):
    """SVM (RBF) on color histogram. NOTE: RBF-SVM scales poorly, so the
    training set is subsampled (default 20k) to keep it tractable."""
    tr, va = pd.read_csv(train_csv), pd.read_csv(val_csv)
    if max_train:
        tr = tr.sample(min(max_train, len(tr)), random_state=seed)
    Xtr = color_histogram_features(tr['image_path'].tolist()); ytr = tr['class_id'].values
    Xva = color_histogram_features(va['image_path'].tolist()); yva = va['class_id'].values

    clf = make_pipeline(StandardScaler(), SVC(kernel='rbf', C=10, gamma='scale'))
    clf.fit(Xtr, ytr)
    m = _metrics(yva, clf.predict(Xva))
    row = {'model': 'SVM', 'input_feature': 'Color histogram',
           **m, 'interpretation': _interpret(m['macro_f1'])}
    if out_csv:
        pd.DataFrame([row]).to_csv(out_csv, index=False)
    print(row)
    return row


def run_all_bias_baselines(train_csv, val_csv, results_dir):
    """Run both bias baselines and build Table 1 (Section 3.4)."""
    import os
    os.makedirs(results_dir, exist_ok=True)
    r1 = run_rgb_mean_lr(train_csv, val_csv,
                         out_csv=f'{results_dir}/rgb_mean_lr_results.csv')
    r2 = run_color_histogram_svm(train_csv, val_csv,
                                 out_csv=f'{results_dir}/color_histogram_svm_results.csv')
    table1 = pd.DataFrame([r1, r2])
    table1.to_csv(f'{results_dir}/bias_baseline_table.csv', index=False)
    print("\nTable 1 - Bias Baselines:\n", table1)
    return table1
