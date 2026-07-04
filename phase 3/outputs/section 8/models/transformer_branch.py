"""
src/models/transformer_branch.py
--------------------------------
Transformer branch of the proposed hybrid model (Section 5.5).

Captures GLOBAL tissue arrangement and long-range relationships.
Outputs a feature vector z_tr (no classifier).

Recommended backbones: Swin-Tiny, DeiT-Small.
"""

import torch.nn as nn
import timm


class TransformerBranch(nn.Module):
    def __init__(self, backbone='swin_tiny_patch4_window7_224', pretrained=True):
        super().__init__()
        # num_classes=0 -> pooled feature vector
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
        self.out_dim = self.backbone.num_features

    def forward(self, x):
        return self.backbone(x)   # [B, out_dim]
