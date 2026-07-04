"""
src/models/hybrid_gated_v2.py
-----------------------------
V2: CNN + Transformer + GATED FUSION (Section 5.2) - the MAIN proposed model.

Replaces V1's concatenation with the learnable gated-fusion module, so the
model learns how much to weight local (CNN) vs global (Transformer) features.
"""

import torch.nn as nn

from src.models.cnn_branch import CNNBranch
from src.models.transformer_branch import TransformerBranch
from src.models.gated_fusion import GatedFusion


class HybridGatedV2(nn.Module):
    def __init__(self, num_classes=9,
                 cnn_backbone='efficientnet_b0',
                 tr_backbone='swin_tiny_patch4_window7_224',
                 fusion_dim=256, pretrained=True):
        super().__init__()
        self.cnn = CNNBranch(cnn_backbone, pretrained)
        self.tr  = TransformerBranch(tr_backbone, pretrained)
        self.fusion = GatedFusion(self.cnn.out_dim, self.tr.out_dim, fusion_dim)
        self.classifier = nn.Linear(self.fusion.out_dim, num_classes)

    def forward(self, x):
        z_cnn = self.cnn(x)
        z_tr  = self.tr(x)
        z = self.fusion(z_cnn, z_tr)          # gated fusion
        return self.classifier(z)
