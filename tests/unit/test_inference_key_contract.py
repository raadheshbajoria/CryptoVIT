"""P6-B inference key contract: no silent training-key fallback."""

from __future__ import annotations

import torch
from omegaconf import OmegaConf

from cryptovit.crypto.streams import key_fingerprint
from cryptovit.inference.pipeline import ClassifierService, build_variant_model
from cryptovit.models.cryptovit import CryptoViT
from cryptovit.models.key_conditioning import KeyConditioningError


TRAIN_KEY = "p6b-training-key-must-not-fallback"
REQUEST_KEY = "p6b-request-key"


class _Service(ClassifierService):
    @property
    def class_names(self):
        return [f"class-{i}" for i in range(3)]


def _service() -> _Service:
    model = CryptoViT(
        image_size=16,
        patch_size=8,
        in_channels=3,
        num_classes=3,
        embed_dim=16,
        depth=1,
        num_heads=2,
        mlp_ratio=2.0,
        dropout=0.0,
        attn_dropout=0.0,
        drop_path_rate=0.0,
        hidden_dim=4,
        key_embed_dim=256,
        key_contract="required",
    ).eval()
    service = _Service.__new__(_Service)
    service.device = torch.device("cpu")
    service.scheme = "v1"
    service.train_key = TRAIN_KEY
    service.preferred_variant = "D"
    service.models = {"D": model}
    service.trained = {"D": True}
    service._encrypted_stats = None
    return service


def test_variant_d_is_built_with_the_strict_contract():
    cfg = OmegaConf.create(
        {
            "model": {
                "name": "cryptovit",
                "image_size": 16,
                "patch_size": 8,
                "in_channels": 3,
                "num_classes": 3,
                "embed_dim": 16,
                "depth": 1,
                "num_heads": 2,
                "mlp_ratio": 2.0,
                "dropout": 0.0,
                "attn_dropout": 0.0,
                "drop_path_rate": 0.0,
                "pool": "cls",
            }
        }
    )
    model = build_variant_model("D", cfg)
    assert isinstance(model, CryptoViT)
    assert model.key_contract == "required"


def test_variant_d_rejects_missing_key_and_does_not_use_train_key():
    service = _service()
    tensor = torch.randn(1, 3, 16, 16)
    for missing in (None, "", "   "):
        try:
            service._classify("D", tensor, missing)
        except ValueError as exc:
            assert "no fallback" in str(exc)
        else:
            raise AssertionError("missing key did not raise")
    # A request key works when it is a real key.
    result = service._classify("D", tensor, REQUEST_KEY)
    assert result["class_id"] in (0, 1, 2)
    assert 0.0 <= result["confidence"] <= 1.0


def test_variant_d_checks_expected_ciphertext_fingerprint():
    service = _service()
    tensor = torch.randn(1, 3, 16, 16)
    good = service._classify(
        "D", tensor, REQUEST_KEY, expected_fingerprint=key_fingerprint(REQUEST_KEY)
    )
    assert good["class_id"] in (0, 1, 2)
    try:
        service._classify(
            "D", tensor, REQUEST_KEY, expected_fingerprint=key_fingerprint(TRAIN_KEY)
        )
    except KeyConditioningError as exc:
        assert "fingerprint" in str(exc)
    else:
        raise AssertionError("fingerprint mismatch did not raise")


def test_predict_encrypted_keyless_variant_d_raises_before_inference():
    service = _service()
    image = torch.zeros(16, 16, 3, dtype=torch.uint8).numpy()
    try:
        service.predict_encrypted(image, None, variant="D", encrypt_first=False)
    except ValueError as exc:
        assert "no fallback" in str(exc)
    else:
        raise AssertionError("keyless variant D did not raise")
