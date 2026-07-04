"""
src/models/hybrid_concat_v1.py
------------------------------
V1: CNN + Transformer + simple CONCATENATION (Section 5.2).

Basic hybrid baseline. The two branch features are concatenated and passed
to a linear classifier. This is the baseline the gated-fusion V2 must beat.
"""

import torch
import torch.nn as nn

from src.models.cnn_branch import CNNBranch
from src.models.transformer_branch import TransformerBranch


class HybridConcatV1(nn.Module):
    def __init__(self, num_classes=9,
                 cnn_backbone='efficientnet_b0',
                 tr_backbone='swin_tiny_patch4_window7_224',
                 pretrained=True):
        super().__init__()
        self.cnn = CNNBranch(cnn_backbone, pretrained)
        self.tr  = TransformerBranch(tr_backbone, pretrained)
        self.classifier = nn.Linear(self.cnn.out_dim + self.tr.out_dim, num_classes)

    def forward(self, x):
        z_cnn = self.cnn(x)
        z_tr  = self.tr(x)
        z = torch.cat([z_cnn, z_tr], dim=1)   # concatenation fusion
        return self.classifier(z)
