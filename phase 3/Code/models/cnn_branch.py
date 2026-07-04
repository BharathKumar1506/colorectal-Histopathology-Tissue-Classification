"""
src/models/cnn_branch.py
------------------------
CNN branch of the proposed hybrid model (Section 5.4).

Extracts LOCAL histological morphology (nuclei texture, glandular structure,
stroma/debris/mucus patterns). Outputs a feature vector z_cnn (no classifier).

Recommended backbones: EfficientNet-B0, ConvNeXt-Tiny.
"""

import torch.nn as nn
import timm


class CNNBranch(nn.Module):
    def __init__(self, backbone='efficientnet_b0', pretrained=True):
        super().__init__()
        # num_classes=0 -> timm returns pooled features, not logits
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
        self.out_dim = self.backbone.num_features

    def forward(self, x):
        return self.backbone(x)   # [B, out_dim]
