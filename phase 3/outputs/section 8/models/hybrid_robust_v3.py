"""
src/models/hybrid_robust_v3.py
------------------------------
V3: V2 + stain augmentation + label smoothing + calibration (Section 5.2).

The ARCHITECTURE is identical to V2. The robustness additions are applied at
TRAINING time, not in the model:
    - stain augmentation -> datasets.make_loaders(..., heavy_stain=True)
    - label smoothing    -> TrainConfig(label_smoothing=0.1)

This class adds post-hoc TEMPERATURE-SCALING calibration. After training,
fit the temperature on the validation set, then forward() divides logits by it.
With temperature = 1.0 (default), V3 behaves exactly like V2.
"""

import torch

from src.models.hybrid_gated_v2 import HybridGatedV2


class HybridRobustV3(HybridGatedV2):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # buffer (not a trained parameter) - set post-hoc via calibrate()
        self.register_buffer('temperature', torch.ones(1))

    def forward(self, x):
        logits = super().forward(x)
        return logits / self.temperature

    @torch.no_grad()
    def calibrate(self, val_loader, device='cuda'):
        """
        Fit a single temperature by minimizing NLL on the validation set
        (standard temperature scaling). Call after training is finished.
        """
        self.eval()
        logits_list, labels_list = [], []
        for x, y in val_loader:
            # use the raw (uncalibrated) logits from V2
            z = HybridGatedV2.forward(self, x.to(device))
            logits_list.append(z.cpu())
            labels_list.append(y)
        logits = torch.cat(logits_list)
        labels = torch.cat(labels_list)

        T = torch.nn.Parameter(torch.ones(1))
        opt = torch.optim.LBFGS([T], lr=0.01, max_iter=50)
        nll = torch.nn.CrossEntropyLoss()

        def _step():
            opt.zero_grad()
            loss = nll(logits / T.clamp(min=1e-3), labels)
            loss.backward()
            return loss

        opt.step(_step)
        self.temperature = T.detach().clamp(min=1e-3).to(self.temperature.device)
        print(f"Calibrated temperature = {self.temperature.item():.3f}")
        return self.temperature.item()
