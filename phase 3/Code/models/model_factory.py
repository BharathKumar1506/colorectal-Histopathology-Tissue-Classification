"""
src/models/model_factory.py
---------------------------
Unified builder for every Phase 3 model, so training scripts can request any
model by a single string name and always get the same forward(x) -> logits
interface.

    build_model('resnet50')        -> CNN baseline
    build_model('vit_b16')         -> Transformer baseline
    build_model('ctranspath')      -> CTransPath baseline
    build_model('v1')              -> Hybrid concat
    build_model('v2')              -> Hybrid gated (proposed)
    build_model('v3')              -> Hybrid robust
"""

from src.baselines.cnn_baselines import build_cnn, CNN_BACKBONES
from src.baselines.transformer_baselines import (
    build_transformer, build_ctranspath, TRANSFORMER_BACKBONES)
from src.models.hybrid_concat_v1 import HybridConcatV1
from src.models.hybrid_gated_v2 import HybridGatedV2
from src.models.hybrid_robust_v3 import HybridRobustV3

_HYBRIDS = {'v1': HybridConcatV1, 'v2': HybridGatedV2, 'v3': HybridRobustV3,
            'concat': HybridConcatV1, 'gated': HybridGatedV2, 'robust': HybridRobustV3}


def build_model(name, num_classes=9, pretrained=True, **kwargs):
    """Build any Phase 3 model by name."""
    key = name.lower()

    if key in CNN_BACKBONES:
        return build_cnn(key, num_classes=num_classes, pretrained=pretrained)

    if key in TRANSFORMER_BACKBONES:
        return build_transformer(key, num_classes=num_classes, pretrained=pretrained)

    if key == 'ctranspath':
        return build_ctranspath(num_classes=num_classes,
                                weights_path=kwargs.get('weights_path'))

    if key in _HYBRIDS:
        return _HYBRIDS[key](num_classes=num_classes, pretrained=pretrained,
                             **{k: v for k, v in kwargs.items()
                                if k in ('cnn_backbone', 'tr_backbone', 'fusion_dim')})

    raise ValueError(
        f"Unknown model '{name}'. Options: "
        f"{list(CNN_BACKBONES) + list(TRANSFORMER_BACKBONES) + ['ctranspath'] + list(_HYBRIDS)}")


def available_models():
    return list(CNN_BACKBONES) + list(TRANSFORMER_BACKBONES) + ['ctranspath'] + ['v1', 'v2', 'v3']
