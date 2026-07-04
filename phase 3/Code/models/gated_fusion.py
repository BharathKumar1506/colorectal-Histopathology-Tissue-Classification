"""
src/models/gated_fusion.py
--------------------------
Gated fusion module (Section 5.6) - the MAIN contribution.

Instead of plain concatenation, a learnable gate decides how much to trust
the local CNN features vs the global Transformer features:

    g        = sigmoid(Wg [z_cnn ; z_tr] + bg)
    z_fusion = g (.) z_cnn + (1 - g) (.) z_tr
    y_hat    = softmax(Wc z_fusion + bc)

Because the CNN and Transformer branches usually have different feature
dimensions, both are first projected to a shared `fusion_dim` so the
element-wise gate is well-defined.
"""

import torch
import torch.nn as nn


class GatedFusion(nn.Module):
    def __init__(self, cnn_dim, tr_dim, fusion_dim=256):
        super().__init__()
        self.cnn_proj = nn.Linear(cnn_dim, fusion_dim)
        self.tr_proj  = nn.Linear(tr_dim, fusion_dim)
        # gate over the concatenated projected features -> per-dim gate in [0,1]
        self.gate = nn.Linear(2 * fusion_dim, fusion_dim)
        self.out_dim = fusion_dim

    def forward(self, z_cnn, z_tr):
        zc = self.cnn_proj(z_cnn)                       # [B, fusion_dim]
        zt = self.tr_proj(z_tr)                         # [B, fusion_dim]
        g = torch.sigmoid(self.gate(torch.cat([zc, zt], dim=1)))   # [B, fusion_dim]
        z_fusion = g * zc + (1.0 - g) * zt              # gated combination
        return z_fusion
