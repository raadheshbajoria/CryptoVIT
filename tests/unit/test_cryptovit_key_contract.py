"""Key-conditioning contract for CryptoViT (P6).

Ported from the demo branch `tests/unit/test_cryptovit_keyed.py`. The assertions
are unchanged. One construction detail differs: the demo `CryptoViT` always
requires a key, while the unified model keeps both contracts explicitly, so
`_model()` selects `key_contract="required"` (see P6-D1 in
`P6_MODEL_CONTRACT_REPORT.md`). The legacy optional contract is tested in
`test_model_contract.py`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from cryptovit.models import CryptoViT, VisionTransformer, build_model
from cryptovit.models.key_conditioning import (
    KeyConditioning,
    derive_key_conditioning,
)
from cryptovit.models.patch_embedding import StandardPatchEmbedding
from cryptovit.models.positional_encoding import KeyAwarePositionalEncoding
from cryptovit.utils.config import load_config


def _model(**overrides) -> CryptoViT:
    kwargs = dict(
        image_size=32,
        patch_size=8,
        in_channels=3,
        num_classes=10,
        embed_dim=32,
        depth=1,
        num_heads=2,
        dropout=0.0,
        attn_dropout=0.0,
        drop_path_rate=0.0,
        hidden_dim=8,
        key_embed_dim=16,
        key_contract="required",
    )
    kwargs.update(overrides)
    return CryptoViT(**kwargs)


def _key(key: str = "unit-test-key", dim: int = 16) -> KeyConditioning:
    return derive_key_conditioning(key, scheme="v1", embed_dim=dim)


def test_forward_with_key_returns_logits():
    model = _model().eval()
    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        out = model(x, key_embedding=_key())
    assert out.shape == (2, 10)
    assert torch.isfinite(out).all()


def test_missing_key_is_an_explicit_error():
    model = _model().eval()
    x = torch.randn(1, 3, 32, 32)
    with pytest.raises(ValueError, match="requires a key_embedding"):
        model(x)
    with pytest.raises(ValueError, match="requires a key_embedding"):
        model.get_features(x)


def test_wrong_key_width_is_rejected():
    model = _model().eval()
    with pytest.raises(ValueError, match="does not match expected key_embed_dim"):
        model(
            torch.randn(1, 3, 32, 32),
            key_embedding=derive_key_conditioning("k", embed_dim=8),
        )


def test_batch_mismatch_is_rejected():
    model = _model().eval()
    bad = KeyConditioning(
        embedding=torch.zeros(3, 16),
        scheme="v1",
        key_fingerprint="0" * 16,
        embed_dim=16,
    )
    with pytest.raises(ValueError, match="batch size"):
        model(torch.randn(2, 3, 32, 32), key_embedding=bad)


def test_non_finite_key_embedding_is_rejected():
    model = _model().eval()
    embedding = torch.zeros(1, 16)
    embedding[0, 0] = float("nan")
    bad = KeyConditioning(
        embedding=embedding,
        scheme="v1",
        key_fingerprint="0" * 16,
        embed_dim=16,
    )
    with pytest.raises(ValueError, match="non-finite"):
        model(torch.randn(1, 3, 32, 32), key_embedding=bad)


def test_key_embedding_is_broadcast_across_batch():
    model = _model().eval()
    x = torch.randn(4, 3, 32, 32)
    key = _key()
    expanded = KeyConditioning(
        embedding=key.embedding.expand(4, -1).clone(),
        scheme=key.scheme,
        key_fingerprint=key.key_fingerprint,
        embed_dim=key.embed_dim,
    )
    with torch.no_grad():
        a = model(x, key_embedding=expanded)
        b = model(x, key_embedding=key)
    assert torch.allclose(a, b)


def test_key_conditioning_parameters_receive_gradients():
    model = _model().train()
    out = model(torch.randn(2, 3, 32, 32), key_embedding=_key())
    out.sum().backward()

    key_weight = model.pos_encoding.key_mlp[0].weight
    assert key_weight.grad is not None
    assert key_weight.grad.abs().sum() > 0

    second_layer = model.pos_encoding.key_mlp[2].weight
    assert second_layer.grad is not None
    assert second_layer.grad.abs().sum() > 0


def test_different_keys_change_the_representation():
    model = _model().eval()
    x = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        f1 = model.get_features(x, key_embedding=_key("key-alpha"))
        f2 = model.get_features(x, key_embedding=_key("key-beta"))
    assert f1.shape == f2.shape
    assert not torch.allclose(f1, f2), "key embedding had no effect on features"


def test_same_key_is_deterministic():
    model = _model().eval()
    x = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        a = model(x, key_embedding=_key("same"))
        b = model(x, key_embedding=_key("same"))
    assert torch.allclose(a, b)


def test_standard_patch_embedding_ablation_still_requires_key():
    model = _model(patch_embedding_cls=StandardPatchEmbedding).eval()
    with torch.no_grad():
        out = model(torch.randn(1, 3, 32, 32), key_embedding=_key())
    assert out.shape == (1, 10)
    with pytest.raises(ValueError, match="requires a key_embedding"):
        model(torch.randn(1, 3, 32, 32))


def test_standard_vit_forward_is_unchanged():
    vit = VisionTransformer(
        image_size=32,
        patch_size=8,
        embed_dim=32,
        depth=1,
        num_heads=2,
        num_classes=10,
        dropout=0.0,
        drop_path_rate=0.0,
    ).eval()
    with torch.no_grad():
        out = vit(torch.randn(2, 3, 32, 32))
    assert out.shape == (2, 10)


def test_key_embedding_function_is_deterministic_and_bounded():
    a = KeyAwarePositionalEncoding.key_to_embedding("abc", embed_dim=256)
    b = KeyAwarePositionalEncoding.key_to_embedding("abc", embed_dim=256)
    c = KeyAwarePositionalEncoding.key_to_embedding("abd", embed_dim=256)
    assert torch.equal(a, b)
    assert not torch.equal(a, c)
    assert a.shape == (1, 256)
    assert float(a.min()) >= -1.0 and float(a.max()) <= 1.0


def test_build_model_cryptovit_from_config():
    cfg = load_config()
    cfg.model.update(
        {
            "name": "cryptovit",
            "image_size": 32,
            "patch_size": 8,
            "embed_dim": 32,
            "depth": 1,
            "num_heads": 2,
            "num_classes": 10,
            "hidden_dim": 8,
            "key_embed_dim": 16,
        }
    )
    model = build_model(cfg)
    assert isinstance(model, CryptoViT)
    out = model(torch.randn(1, 3, 32, 32), key_embedding=_key())
    assert out.shape == (1, 10)
