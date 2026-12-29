"""Focused P6 checks for the model interface and key conditioning.

What these tests prove:

* the two key contracts (legacy optional, explicit required);
* a key genuinely enters the forward computation;
* a correct, a wrong and an unseen key are all representable and distinct;
* keys broadcast across a batch and never leak between samples;
* the recorded 96 px and 224 px geometries and parameter counts;
* CPU and, when present, CUDA execution;
* the Standard ViT stays independent of key conditioning.

They say nothing about accuracy. No model here is trained.
"""

from __future__ import annotations

import inspect

import pytest
import torch
from omegaconf import OmegaConf

from cryptovit.datasets.specs import get_input_spec
from cryptovit.models import KEY_CONTRACTS, CryptoViT, VisionTransformer, build_model
from cryptovit.models.key_conditioning import derive_key_conditioning
from cryptovit.models.patch_embedding import StandardPatchEmbedding
from cryptovit.models.positional_encoding import KeyAwarePositionalEncoding
from cryptovit.models.registry import model_summary


def _cryptovit(image_size=32, patch_size=8, num_classes=10, **overrides) -> CryptoViT:
    kwargs = dict(
        image_size=image_size,
        patch_size=patch_size,
        in_channels=3,
        num_classes=num_classes,
        embed_dim=32,
        depth=1,
        num_heads=2,
        dropout=0.0,
        attn_dropout=0.0,
        drop_path_rate=0.0,
        hidden_dim=8,
        key_embed_dim=16,
    )
    kwargs.update(overrides)
    return CryptoViT(**kwargs)


def _key(name: str, dim: int = 16) -> torch.Tensor:
    return KeyAwarePositionalEncoding.key_to_embedding(name, embed_dim=dim)


def test_key_contracts_are_the_two_named_values():
    assert KEY_CONTRACTS == ("optional", "required")
    with pytest.raises(ValueError, match="key_contract"):
        _cryptovit(key_contract="sometimes")


def test_legacy_optional_contract_runs_without_a_key():
    model = _cryptovit(key_contract="optional").eval()
    out = model(torch.randn(2, 3, 32, 32))
    assert out.shape == (2, 10)
    assert model.key_contract == "optional"


def test_optional_contract_still_rejects_a_malformed_key():
    model = _cryptovit(key_contract="optional").eval()
    with pytest.raises(ValueError, match="does not match expected key_embed_dim"):
        model(torch.randn(1, 3, 32, 32), key_embedding=torch.zeros(1, 4))
    with pytest.raises(ValueError, match="non-finite"):
        model(torch.randn(1, 3, 32, 32), key_embedding=torch.full((1, 16), float("inf")))
    with pytest.raises(TypeError, match="torch.Tensor"):
        model(torch.randn(1, 3, 32, 32), key_embedding="key")


def test_key_dtype_and_device_must_match():
    image = torch.randn(1, 3, 32, 32)
    model = _cryptovit().eval()
    with pytest.raises(ValueError, match="dtype"):
        model(image, key_embedding=torch.zeros(1, 16, dtype=torch.float64))
    if torch.cuda.is_available():
        with pytest.raises(ValueError, match="device"):
            model(image, key_embedding=torch.zeros(1, 16, device="cuda"))


def test_image_geometry_is_not_resized_silently():
    model = _cryptovit(image_size=96, patch_size=16, embed_dim=48, num_heads=3).eval()
    with pytest.raises(ValueError, match="Do not resize silently"):
        model(torch.randn(1, 3, 32, 32), key_embedding=_key("k"))
    with pytest.raises(ValueError, match="4-D"):
        model(torch.randn(3, 96, 96), key_embedding=_key("k"))


def test_correct_wrong_and_unseen_keys_are_distinct_and_valid():
    model = _cryptovit().eval()
    image = torch.randn(1, 3, 32, 32)
    keys = {
        "correct": _key("training-key"),
        "wrong": _key("different-key"),
        "unseen": _key("never-trained-key"),
    }
    with torch.no_grad():
        logits = {name: model(image, key_embedding=value) for name, value in keys.items()}

    for name, out in logits.items():
        assert out.shape == (1, 10), name
        assert torch.isfinite(out).all(), name
    assert not torch.allclose(logits["correct"], logits["wrong"])
    assert not torch.allclose(logits["correct"], logits["unseen"])


def test_a_key_changes_the_forward_pass_not_only_the_features():
    model = _cryptovit().eval()
    image = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        a = model(image, key_embedding=_key("a"))
        b = model(image, key_embedding=_key("b"))
        a_again = model(image, key_embedding=_key("a"))
    assert not torch.allclose(a, b)
    assert torch.allclose(a, a_again)


def test_no_information_leaks_between_samples_in_a_batch():
    model = _cryptovit(dropout=0.0).eval()
    per_sample = torch.stack([torch.randn(1, 3, 32, 32) for _ in range(4)]).squeeze(1)
    key = _key("shared")
    with torch.no_grad():
        batched = model(per_sample, key_embedding=key)
        singles = torch.cat(
            [model(per_sample[i : i + 1], key_embedding=key) for i in range(4)], dim=0
        )
    assert torch.allclose(batched, singles, atol=1e-6)


def test_per_sample_keys_are_not_mixed_between_rows():
    model = _cryptovit().eval()
    images = torch.randn(3, 3, 32, 32)
    keys = torch.cat([_key("k1"), _key("k2"), _key("k3")], dim=0)
    with torch.no_grad():
        batched = model(images, key_embedding=keys)
        singles = torch.cat(
            [model(images[i : i + 1], key_embedding=keys[i : i + 1]) for i in range(3)],
            dim=0,
        )
    assert torch.allclose(batched, singles, atol=1e-6)


def test_recorded_parameter_counts_and_token_counts():
    vit_tiny = VisionTransformer(
        image_size=96,
        patch_size=16,
        in_channels=3,
        num_classes=10,
        embed_dim=96,
        depth=4,
        num_heads=3,
        mlp_ratio=4.0,
        dropout=0.1,
        attn_dropout=0.0,
        drop_path_rate=0.1,
        pool="cls",
    )
    assert model_summary(vit_tiny)["params"] == 525_994
    assert model_summary(vit_tiny)["tokens"] == 37

    cryptovit = CryptoViT(
        image_size=96,
        patch_size=16,
        in_channels=3,
        num_classes=10,
        embed_dim=96,
        depth=4,
        num_heads=3,
        mlp_ratio=4.0,
        dropout=0.1,
        attn_dropout=0.0,
        drop_path_rate=0.1,
        pool="cls",
        hidden_dim=64,
        key_embed_dim=256,
    )
    assert model_summary(cryptovit)["params"] == 3_042_634
    assert model_summary(cryptovit)["tokens"] == 37

    derma = VisionTransformer(
        image_size=224,
        patch_size=16,
        in_channels=3,
        num_classes=7,
        embed_dim=192,
        depth=6,
        num_heads=3,
        mlp_ratio=4.0,
        dropout=0.1,
        attn_dropout=0.0,
        drop_path_rate=0.1,
        pool="cls",
    )
    assert model_summary(derma)["params"] == 2_856_583
    assert model_summary(derma)["tokens"] == 197


def test_model_configs_match_the_p5_input_specs():
    for name in ("cifar10_96", "cifar10_224"):
        spec = get_input_spec(name)
        cfg = OmegaConf.create(
            {
                "model": {
                    "name": "vit_small",
                    "image_size": spec.model_size,
                    "patch_size": spec.patch_size,
                    "in_channels": spec.channels,
                    "num_classes": 10,
                    "embed_dim": 96,
                    "depth": 4,
                    "num_heads": 3,
                    "mlp_ratio": 4.0,
                    "dropout": 0.0,
                    "attn_dropout": 0.0,
                    "drop_path_rate": 0.0,
                    "pool": "cls",
                }
            }
        )
        model = build_model(cfg).eval()
        summary = model_summary(model)
        assert summary["tokens"] == spec.tokens
        assert summary["num_classes"] == 10
        with torch.no_grad():
            out = model(torch.randn(2, 3, spec.model_size, spec.model_size))
        assert out.shape == (2, 10)
        assert torch.isfinite(out).all()


def test_standard_patch_embedding_ablation_keeps_the_key_contract():
    model = _cryptovit(key_contract="required", patch_embedding_cls=StandardPatchEmbedding)
    summary = model_summary(model)
    assert summary["tokens"] == 17
    bound = derive_key_conditioning("k", scheme="v1", embed_dim=16)
    with torch.no_grad():
        out = model(torch.randn(1, 3, 32, 32), key_embedding=bound)
    assert out.shape == (1, 10)


def test_standard_vit_has_no_key_argument():
    parameters = list(inspect.signature(VisionTransformer.forward).parameters)
    assert parameters == ["self", "x"]
    vit = VisionTransformer(
        image_size=32,
        patch_size=8,
        in_channels=3,
        num_classes=10,
        embed_dim=32,
        depth=1,
        num_heads=2,
        dropout=0.0,
        drop_path_rate=0.0,
    ).eval()
    with pytest.raises(TypeError):
        vit(torch.randn(1, 3, 32, 32), key_embedding=_key("k"))


def test_forward_runs_on_cpu_and_cuda_when_available():
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    for device in devices:
        model = _cryptovit().to(device).eval()
        image = torch.randn(2, 3, 32, 32, device=device)
        key = _key("device-key").to(device)
        with torch.no_grad():
            out = model(image, key_embedding=key)
        assert out.shape == (2, 10), device
        assert torch.isfinite(out).all(), device
