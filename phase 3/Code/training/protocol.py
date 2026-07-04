"""
src/training/protocol.py
------------------------
The SHARED training protocol used identically by every Phase 3 model
(CNN baselines, Transformer baselines, and the proposed gated-fusion model),
per the brief's "General Training Rule" (Section 2).

Guarantees every model trains with the same:
  - seeds (42 / 43 / 44)
  - optimizer, LR schedule, batch size, epochs
  - early-stopping rule
  - model selection by validation Macro-F1
  - evaluation metrics: Accuracy, Balanced Acc, Macro-F1, Weighted-F1, AUROC, MCC
"""

import os
import csv
import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             f1_score, roc_auc_score, matthews_corrcoef)


# ----------------------------- config -----------------------------
@dataclass
class TrainConfig:
    """One shared config. Reuse the SAME values for every model."""
    epochs: int = 30
    batch_size: int = 64
    lr: float = 3e-4
    weight_decay: float = 1e-4
    optimizer: str = 'adamw'        # 'adamw' or 'sgd'
    patience: int = 7               # early-stopping patience (epochs w/o val improvement)
    num_classes: int = 9
    label_smoothing: float = 0.0    # set >0 for V3 robust model (Section 5)
    seed: int = 42                  # run with 42, 43, 44
    device: str = 'cuda'


def set_seed(seed):
    """Full reproducibility across python / numpy / torch / cudnn."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ----------------------------- metrics -----------------------------
@torch.no_grad()
def evaluate(model, loader, device, num_classes):
    """
    Run the model over a loader and return the full Phase 3 metric set.
    Returns: (metrics_dict, y_true, y_pred, y_prob)
    """
    model.eval()
    ys, preds, probs = [], [], []
    for x, y in loader:
        x = x.to(device)
        logits = model(x)
        p = torch.softmax(logits, dim=1).cpu().numpy()
        probs.append(p)
        preds.append(p.argmax(1))
        ys.append(y.numpy())

    y_true = np.concatenate(ys)
    y_pred = np.concatenate(preds)
    y_prob = np.concatenate(probs)

    metrics = {
        'accuracy':     accuracy_score(y_true, y_pred),
        'balanced_acc': balanced_accuracy_score(y_true, y_pred),
        'macro_f1':     f1_score(y_true, y_pred, average='macro'),
        'weighted_f1':  f1_score(y_true, y_pred, average='weighted'),
        'mcc':          matthews_corrcoef(y_true, y_pred),
    }
    # AUROC (multiclass one-vs-rest, macro-averaged)
    try:
        metrics['auroc'] = roc_auc_score(
            y_true, y_prob, multi_class='ovr', average='macro',
            labels=list(range(num_classes)))
    except ValueError:
        metrics['auroc'] = float('nan')   # if a class is missing from a split
    return metrics, y_true, y_pred, y_prob


# ----------------------------- training -----------------------------
def _build_optimizer(model, cfg):
    if cfg.optimizer == 'adamw':
        return torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                                 weight_decay=cfg.weight_decay)
    return torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=0.9,
                           weight_decay=cfg.weight_decay)


def train_model(model, loaders, cfg, log_csv=None, ckpt_path=None):
    """
    Train ONE model with the shared protocol.

    model    : any nn.Module whose forward(x) -> logits [B, num_classes]
    loaders  : dict with 'train' and 'val' DataLoaders (from datasets.make_loaders)
    cfg      : TrainConfig
    log_csv  : if given, writes per-epoch metrics here (e.g. resnet50_seed42_log.csv)
    ckpt_path: if given, saves the best (highest val Macro-F1) weights here

    Returns: (best_model, best_val_macro_f1, per_epoch_rows)
    """
    set_seed(cfg.seed)
    device = cfg.device if torch.cuda.is_available() else 'cpu'
    model = model.to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    optimizer = _build_optimizer(model, cfg)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    best_f1, best_state, no_improve, rows = -1.0, None, 0, []

    for epoch in range(1, cfg.epochs + 1):
        # ---- train one epoch ----
        model.train()
        running = 0.0
        for x, y in loaders['train']:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            running += loss.item() * x.size(0)
        scheduler.step()
        train_loss = running / len(loaders['train'].dataset)

        # ---- validate ----
        val_metrics, *_ = evaluate(model, loaders['val'], device, cfg.num_classes)
        row = {'epoch': epoch, 'train_loss': round(train_loss, 4),
               **{f'val_{k}': round(v, 4) for k, v in val_metrics.items()}}
        rows.append(row)
        print(f"[seed {cfg.seed}] epoch {epoch:02d} | loss {train_loss:.4f} "
              f"| val_macroF1 {val_metrics['macro_f1']:.4f} "
              f"| val_acc {val_metrics['accuracy']:.4f}")

        # ---- model selection on validation Macro-F1 ----
        if val_metrics['macro_f1'] > best_f1:
            best_f1 = val_metrics['macro_f1']
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
            if ckpt_path:
                os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
                torch.save(best_state, ckpt_path)
        else:
            no_improve += 1
            if no_improve >= cfg.patience:
                print(f"Early stop at epoch {epoch} (best val_macroF1 {best_f1:.4f})")
                break

    # ---- write per-epoch log ----
    if log_csv and rows:
        os.makedirs(os.path.dirname(log_csv), exist_ok=True)
        with open(log_csv, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    # ---- restore best weights ----
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_f1, rows
