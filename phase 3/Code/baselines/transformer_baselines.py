"""
src/baselines/transformer_baselines.py
--------------------------------------
Transformer + hybrid baselines (Section 4).

All standard transformers are built through timm with the same interface:
    forward(x) -> logits [B, num_classes]

Models:
    - ViT-B/16
    - DeiT-Small
    - Swin-Tiny
    - CTransPath        (histopathology foundation model; needs external weights)
    - EfficientNet + Swin late-fusion ensemble
"""

import torch
import torch.nn as nn
import timm

TRANSFORMER_BACKBONES = {
    'vit_b16':    'vit_base_patch16_224',
    'deit_small': 'deit_small_patch16_224',
    'swin_tiny':  'swin_tiny_patch4_window7_224',
}


def build_transformer(name, num_classes=9, pretrained=True):
    """Build a standard transformer baseline (ViT / DeiT / Swin)."""
    if name not in TRANSFORMER_BACKBONES:
        raise ValueError(f"Unknown transformer '{name}'. Options: {list(TRANSFORMER_BACKBONES)}")
    return timm.create_model(TRANSFORMER_BACKBONES[name],
                             pretrained=pretrained, num_classes=num_classes)


def build_ctranspath(num_classes=9, weights_path=None):
    """
    CTransPath baseline (histopathology foundation model).

    CTransPath is a Swin-based model pretrained on large histopathology data.
    The official ImageNet-style timm weights are NOT the same as CTransPath's
    histopath weights, so to use the *real* CTransPath you must download its
    checkpoint (ctranspath.pth) from the official repo and pass `weights_path`.

    If `weights_path` is None, this returns a Swin-Tiny backbone as a stand-in
    so your pipeline runs end-to-end; swap in the real weights when available.
    """
    model = timm.create_model('swin_tiny_patch4_window7_224',
                              pretrained=(weights_path is None),
                              num_classes=num_classes)
    if weights_path:
        state = torch.load(weights_path, map_location='cpu')
        state = state.get('model', state)  # some checkpoints wrap weights under 'model'
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"CTransPath weights loaded (missing={len(missing)}, unexpected={len(unexpected)})")
    return model


class LateFusionEnsemble(nn.Module):
    """
    Late-fusion ensemble (Section 4.2): averages the class PROBABILITIES of
    several already-trained models. Returns log-probabilities so the shared
    protocol's softmax recovers the averaged probabilities unchanged.
    """
    def __init__(self, models):
        super().__init__()
        self.models = nn.ModuleList(models)

    @torch.no_grad()
    def forward(self, x):
        probs = [torch.softmax(m(x), dim=1) for m in self.models]
        avg = torch.stack(probs, dim=0).mean(dim=0)
        return torch.log(avg + 1e-8)


def available_transformers():
    return list(TRANSFORMER_BACKBONES.keys()) + ['ctranspath']
