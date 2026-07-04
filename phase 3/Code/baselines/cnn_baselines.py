"""
src/baselines/cnn_baselines.py
------------------------------
CNN baseline models for Phase 3 (Section 3.2-B).

All backbones are built through `timm` so they expose the SAME interface:
    forward(x) -> logits  [B, num_classes]
which is exactly what training/protocol.py expects. timm automatically
replaces the classifier head to match `num_classes`.

Models covered (per the brief):
    - ResNet-50
    - EfficientNet-B0
    - EfficientNet-B3   (if GPU allows)
    - ConvNeXt-Tiny
"""

import timm

# friendly name -> timm model string
CNN_BACKBONES = {
    'resnet50':        'resnet50',
    'efficientnet_b0': 'efficientnet_b0',
    'efficientnet_b3': 'efficientnet_b3',
    'convnext_tiny':   'convnext_tiny',
}


def build_cnn(name, num_classes=9, pretrained=True):
    """
    Create a CNN baseline.

    name        : one of CNN_BACKBONES keys (e.g. 'resnet50')
    num_classes : 9 tissue classes
    pretrained  : load ImageNet weights (transfer learning)

    Returns an nn.Module whose forward(x) -> logits [B, num_classes].
    """
    if name not in CNN_BACKBONES:
        raise ValueError(f"Unknown CNN '{name}'. Options: {list(CNN_BACKBONES)}")
    return timm.create_model(
        CNN_BACKBONES[name],
        pretrained=pretrained,
        num_classes=num_classes,
    )


def available_cnns():
    """List the CNN baseline names this module can build."""
    return list(CNN_BACKBONES.keys())
