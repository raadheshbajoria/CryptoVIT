"""P6-B key-conditioning derivation, contract, training and evaluation tests.

All research-path keys in these tests are actual encryption keys used with the
cipher (or passed through the canonical derivation). Random tensors are used
only to prove that the strict contract rejects them.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from cryptovit.crypto.facade import key_fingerprint as facade_key_fingerprint
from cryptovit.crypto.streams import key_fingerprint
from cryptovit.datasets.precomputed_encrypted import PrecomputedEncryptedCIFAR
from cryptovit.encryption import decrypt, encrypt
from cryptovit.evaluation.key_conditions import (
    KeyEvaluationCondition,
    make_key_condition,
    verify_key_condition,
)
from cryptovit.models import CryptoViT, VisionTransformer, build_model
from cryptovit.models.key_conditioning import (
    KEY_CONDITIONING_DOMAIN,
    KEY_REPRESENTATION_VERSION,
    KeyConditioning,
    KeyConditioningError,
    collate_key_conditioned_batch,
    derive_key_conditioning,
    derive_key_embedding,
    key_schedule_root,
    merge_conditionings,
    verify_key_conditioning,
)
from cryptovit.models.positional_encoding import KeyAwarePositionalEncoding
from cryptovit.training import Trainer

KEY_A = "p6b-correct-key-A"
KEY_B = "p6b-wrong-key-B"
KEY_C = "p6b-unseen-key-C"
TRAIN_KEYS = [KEY_A, KEY_B]


def _tiny_model(key_contract: str = "required", **overrides) -> CryptoViT:
    kwargs = dict(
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
        key_embed_dim=32,
        key_contract=key_contract,
    )
    kwargs.update(overrides)
    return CryptoViT(**kwargs)


def _expected_embedding(key: str | bytes, scheme: str = "v1", dim: int = 32) -> torch.Tensor:
    raw = key.encode("utf-8") if isinstance(key, str) else key
    if scheme == "cv_chaos_v3":
        root = hashlib.sha256(b"CryptoViT/v3/root" + raw).digest()
    elif scheme in ("v1", "v2"):
        root = hashlib.sha256(raw + b"perm").digest()
    else:
        root = hashlib.sha256(raw + b"block").digest()
    chunks = []
    for counter in range((dim + 31) // 32):
        message = (
            KEY_CONDITIONING_DOMAIN
            + b"\x00"
            + scheme.encode("utf-8")
            + b"\x00"
            + root
            + counter.to_bytes(4, "big")
        )
        chunks.append(hashlib.sha256(message).digest())
    extended = b"".join(chunks)[:dim]
    return torch.tensor([b / 127.5 - 1.0 for b in extended], dtype=torch.float32).unsqueeze(0)


def _write_encrypted_dataset(root: Path, keys: list[str], key_ids: list[int]) -> Path:
    """Encrypt real 16x16 images with the v1 cipher and write a manifest."""
    directory = root / "train"
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    images = np.empty((len(key_ids), 16, 16, 3), dtype=np.uint8)
    for index, key_id in enumerate(key_ids):
        plain = rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)
        cipher, _ = encrypt(plain, keys[key_id], transient_steps=20, scheme="v1")
        images[index] = cipher
    np.save(directory / "images.npy", images)
    np.save(directory / "labels.npy", np.arange(len(key_ids), dtype=np.int64) % 3)
    np.save(directory / "key_ids.npy", np.asarray(key_ids, dtype=np.int16))
    np.save(
        directory / "source_indices.npy",
        np.arange(len(key_ids), dtype=np.int64),
    )
    manifest = {
        "dataset": "cifar10",
        "image_size": 16,
        "split_source": "p6b-test",
        "split_indices_sha256": {"train": "x"},
        "encryption": {
            "system": "hyperchaotic_4d",
            "scheme": "v1",
            "pipeline": ["pixel_permutation", "dna_xor_diffusion", "chained_byte_xor"],
        },
        "splits": {"train": {"count": len(key_ids)}},
        "key_policy": {
            "mode": "multi_key",
            "key_embed_dim": 32,
            "key_ids": [
                {
                    "key_id": index,
                    "fingerprint": key_fingerprint(key),
                    "role": "training_key",
                }
                for index, key in enumerate(keys)
            ],
            "held_out_test_sets": [],
        },
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


# ---------------------------------------------------------------------------
# Key derivation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scheme", ["v1", "v2", "block2", "block8", "cv_chaos_v3"])
def test_same_key_is_deterministic_with_expected_dimension(scheme):
    a = derive_key_embedding(KEY_A, scheme=scheme, embed_dim=256)
    b = derive_key_embedding(KEY_A, scheme=scheme, embed_dim=256)
    assert a.shape == (1, 256)
    assert a.dtype == torch.float32
    assert torch.equal(a, b)
    assert torch.allclose(a, _expected_embedding(KEY_A, scheme, 256))
    assert float(a.min()) >= -1.0 and float(a.max()) <= 1.0


def test_distinct_valid_keys_give_distinct_embeddings():
    keys = [KEY_A, KEY_B, KEY_C]
    embeddings = [derive_key_embedding(key, "v1", 256) for key in keys]
    for i in range(len(embeddings)):
        for j in range(i + 1, len(embeddings)):
            assert not torch.allclose(embeddings[i], embeddings[j])


def test_str_and_utf8_bytes_are_the_same_key():
    a = derive_key_embedding(KEY_A, "v1", 32)
    b = derive_key_embedding(KEY_A.encode("utf-8"), "v1", 32)
    assert torch.equal(a, b)


def test_conditioning_root_reuses_established_cipher_schedules():
    key = KEY_A
    raw = key.encode("utf-8")
    assert key_schedule_root(key, "v1") == hashlib.sha256(raw + b"perm").digest()
    assert key_schedule_root(key, "v2") == hashlib.sha256(raw + b"perm").digest()
    assert key_schedule_root(key, "block2") == hashlib.sha256(raw + b"block").digest()
    assert (
        key_schedule_root(key, "cv_chaos_v3") == hashlib.sha256(b"CryptoViT/v3/root" + raw).digest()
    )


def test_scheme_is_bound_into_the_representation():
    assert not torch.allclose(
        derive_key_embedding(KEY_A, "v1", 32),
        derive_key_embedding(KEY_A, "v2", 32),
    )
    assert not torch.allclose(
        derive_key_embedding(KEY_A, "block2", 32),
        derive_key_embedding(KEY_A, "block8", 32),
    )


@pytest.mark.parametrize("bad", ["", "   ", "\t\n", b"", b"   ", b"\t\n"])
def test_empty_and_whitespace_keys_are_rejected(bad):
    with pytest.raises(ValueError, match="empty or whitespace"):
        derive_key_embedding(bad)
    with pytest.raises(ValueError, match="empty or whitespace"):
        derive_key_conditioning(bad)
    with pytest.raises(ValueError, match="empty or whitespace"):
        KeyAwarePositionalEncoding.key_to_embedding(bad)


@pytest.mark.parametrize("bad", [None, 123, 1.5, ["key"], {"key": "x"}])
def test_unsupported_key_types_are_rejected(bad):
    with pytest.raises((TypeError, ValueError)):
        derive_key_conditioning(bad)
    with pytest.raises((TypeError, ValueError)):
        KeyAwarePositionalEncoding.key_to_embedding(bad)


def test_malformed_schemes_and_dimensions_are_rejected():
    for bad in ("", "  ", "rot13", None, 3):
        with pytest.raises((KeyConditioningError, TypeError)):
            derive_key_embedding(KEY_A, scheme=bad)
    for dim in (0, -1, True, 1.5, "256"):
        with pytest.raises((ValueError, TypeError)):
            derive_key_embedding(KEY_A, embed_dim=dim)


def test_conditioning_carries_identity_but_not_the_raw_key():
    cond = derive_key_conditioning(KEY_A, "v1", 256)
    assert isinstance(cond, KeyConditioning)
    assert cond.embed_dim == 256
    assert cond.scheme == "v1"
    assert cond.representation_version == KEY_REPRESENTATION_VERSION
    assert cond.key_fingerprint == facade_key_fingerprint(KEY_A.encode("utf-8"))
    assert KEY_A not in repr(cond)
    assert cond.key_fingerprint in repr(cond)
    verify_key_conditioning(cond, key=KEY_A, scheme="v1", embed_dim=256)


def test_expected_ciphertext_fingerprint_mismatch_is_rejected():
    wrong_fp = key_fingerprint(KEY_B)
    with pytest.raises(KeyConditioningError, match="fingerprint"):
        derive_key_conditioning(KEY_A, "v1", 32, expected_fingerprint=wrong_fp)


def test_malformed_conditioning_objects_are_rejected():
    good = derive_key_conditioning(KEY_A, "v1", 32)
    bad_objects = [
        replace(good, embedding=good.embedding.to(torch.float64)),
        replace(good, embedding=good.embedding[:, :16]),
        replace(good, embedding=torch.full_like(good.embedding, float("nan"))),
        replace(good, embedding=good.embedding.unsqueeze(0)),
        replace(good, key_fingerprint="not-hex"),
        replace(good, representation_version="other"),
        replace(good, scheme="rot13"),
    ]
    for bad in bad_objects:
        with pytest.raises((KeyConditioningError, TypeError)):
            verify_key_conditioning(bad)
    with pytest.raises(TypeError, match="KeyConditioning"):
        verify_key_conditioning(torch.zeros(1, 32))


def test_legacy_embedding_is_explicitly_separate_and_also_rejects_blank_keys():
    legacy_a = KeyAwarePositionalEncoding.legacy_key_to_embedding(KEY_A, 256)
    legacy_b = KeyAwarePositionalEncoding.legacy_key_to_embedding(KEY_A, 256)
    canonical = KeyAwarePositionalEncoding.key_to_embedding(KEY_A, 256)
    assert torch.equal(legacy_a, legacy_b)
    assert not torch.allclose(legacy_a, canonical)
    with pytest.raises(ValueError, match="empty or whitespace"):
        KeyAwarePositionalEncoding.legacy_key_to_embedding("   ")


# ---------------------------------------------------------------------------
# Key contract
# ---------------------------------------------------------------------------


def test_required_contract_accepts_bound_conditioning_and_rejects_raw_tensor():
    model = _tiny_model("required").eval()
    image = torch.randn(2, 3, 16, 16)
    cond = derive_key_conditioning(KEY_A, "v1", 32)
    with torch.no_grad():
        logits = model(image, key_embedding=cond)
    assert logits.shape == (2, 3)
    assert torch.isfinite(logits).all()

    with pytest.raises(ValueError, match="KeyConditioning"):
        model(image, key_embedding=torch.zeros(1, 32))
    with pytest.raises(ValueError, match="requires a key_embedding"):
        model(image)
    with pytest.raises(TypeError):
        model(image, key_embedding="key")


def test_required_contract_rejects_wrongwidth_and_wrongbatch_conditioning():
    model = _tiny_model("required").eval()
    image = torch.randn(2, 3, 16, 16)
    with pytest.raises(ValueError, match="does not match expected key_embed_dim"):
        model(image, key_embedding=derive_key_conditioning(KEY_A, "v1", 16))
    bad_batch = KeyConditioning(
        embedding=torch.zeros(3, 32),
        scheme="v1",
        key_fingerprint=key_fingerprint(KEY_A),
        embed_dim=32,
    )
    with pytest.raises(ValueError, match="batch size"):
        model(image, key_embedding=bad_batch)


def test_legacy_optional_contract_remains_isolated_and_works_without_key():
    legacy = _tiny_model("optional").eval()
    image = torch.randn(1, 3, 16, 16)
    with torch.no_grad():
        assert legacy(image).shape == (1, 3)
        raw = KeyAwarePositionalEncoding.legacy_key_to_embedding(KEY_A, 32)
        assert legacy(image, key_embedding=raw).shape == (1, 3)
        assert legacy(image, key_embedding=derive_key_conditioning(KEY_A, "v1", 32)).shape == (1, 3)


def test_standard_vit_is_still_keyless():
    vit = VisionTransformer(
        image_size=16,
        patch_size=8,
        embed_dim=16,
        depth=1,
        num_heads=2,
        num_classes=3,
        dropout=0.0,
        drop_path_rate=0.0,
    ).eval()
    with torch.no_grad():
        out = vit(torch.randn(2, 3, 16, 16))
    assert out.shape == (2, 3)
    with pytest.raises(TypeError):
        vit(torch.randn(2, 3, 16, 16), key_embedding=derive_key_conditioning(KEY_A, "v1", 32))


def test_model_selection_and_registry_distinguish_the_families():
    from cryptovit.models.registry import family_for_model_name

    assert family_for_model_name("cryptovit").key_contract == "optional"
    assert family_for_model_name("cryptovit_research").key_contract == "required"
    assert family_for_model_name("vit_tiny").key_conditioned is False

    cfg = OmegaConf.create(
        {
            "model": {
                "name": "cryptovit_research",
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
                "hidden_dim": 4,
                "key_embed_dim": 32,
            }
        }
    )
    model = build_model(cfg)
    assert isinstance(model, CryptoViT)
    assert model.key_contract == "required"
    bad_cfg = OmegaConf.create(OmegaConf.to_container(cfg))
    bad_cfg.model.key_contract = "optional"
    with pytest.raises(ValueError, match="strict research family"):
        build_model(bad_cfg)


# ---------------------------------------------------------------------------
# Training, batches and devices
# ---------------------------------------------------------------------------


def test_dataset_binds_each_image_to_the_actual_encryption_key(tmp_path):
    root = _write_encrypted_dataset(tmp_path / "enc", [KEY_A, KEY_B], [0, 1])
    ds = PrecomputedEncryptedCIFAR(root, "train", keys_by_id={0: KEY_A, 1: KEY_B}, normalize=False)
    _, _, cond0 = ds[0]
    _, _, cond1 = ds[1]
    assert isinstance(cond0, KeyConditioning)
    assert cond0.key_fingerprint == key_fingerprint(KEY_A)
    assert cond1.key_fingerprint == key_fingerprint(KEY_B)
    assert torch.equal(cond0.embedding, derive_key_embedding(KEY_A, "v1", 32))
    assert torch.equal(cond1.embedding, derive_key_embedding(KEY_B, "v1", 32))
    assert not torch.allclose(cond0.embedding, cond1.embedding)

    cipher0 = ds.raw_ciphertext(0)
    plain0 = decrypt(cipher0, KEY_A, transient_steps=20, scheme="v1")
    wrong_plain = decrypt(cipher0, KEY_B, transient_steps=20, scheme="v1")
    assert plain0.shape == cipher0.shape
    assert not np.array_equal(plain0, wrong_plain)


def test_dataset_rejects_a_key_that_does_not_match_the_manifest(tmp_path):
    root = _write_encrypted_dataset(tmp_path / "enc", [KEY_A, KEY_B], [0, 1])
    with pytest.raises(KeyConditioningError, match="fingerprint"):
        PrecomputedEncryptedCIFAR(root, "train", keys_by_id={0: KEY_B, 1: KEY_A})


def test_collate_preserves_per_sample_key_order_and_multiple_keys(tmp_path):
    root = _write_encrypted_dataset(tmp_path / "enc", [KEY_A, KEY_B], [0, 1])
    ds = PrecomputedEncryptedCIFAR(root, "train", keys_by_id={0: KEY_A, 1: KEY_B}, normalize=False)
    loader = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=collate_key_conditioned_batch)
    images, labels, cond = next(iter(loader))
    assert images.shape == (2, 3, 16, 16)
    assert tuple(cond.embedding.shape) == (2, 32)
    assert torch.equal(cond.embedding[0], derive_key_embedding(KEY_A, "v1", 32)[0])
    assert torch.equal(cond.embedding[1], derive_key_embedding(KEY_B, "v1", 32)[0])
    assert cond.key_fingerprint == (key_fingerprint(KEY_A), key_fingerprint(KEY_B))
    assert cond.scheme == "v1"


def test_batched_per_sample_keys_match_single_calls_and_do_not_leak():
    model = _tiny_model("required").eval()
    images = torch.randn(2, 3, 16, 16)
    cond_a = derive_key_conditioning(KEY_A, "v1", 32)
    cond_b = derive_key_conditioning(KEY_B, "v1", 32)
    batch = merge_conditionings([cond_a, cond_b])
    with torch.no_grad():
        batched = model(images, key_embedding=batch)
        single_a = model(images[0:1], key_embedding=cond_a)
        single_b = model(images[1:2], key_embedding=cond_b)
    assert torch.allclose(batched[0:1], single_a, atol=1e-6)
    assert torch.allclose(batched[1:2], single_b, atol=1e-6)
    assert not torch.allclose(single_a, single_b)


def test_gradients_flow_through_key_conditioning_with_bound_key():
    model = _tiny_model("required").train()
    cond = derive_key_conditioning(KEY_A, "v1", 32)
    logits = model(torch.randn(2, 3, 16, 16), key_embedding=cond)
    logits.sum().backward()
    first = model.pos_encoding.key_mlp[0].weight.grad
    second = model.pos_encoding.key_mlp[2].weight.grad
    assert first is not None and first.abs().sum() > 0
    assert second is not None and second.abs().sum() > 0


class _RecordingCryptoViT(CryptoViT):
    def __init__(self):
        super().__init__(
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
            key_embed_dim=32,
            key_contract="required",
        )
        self.seen = []

    def forward(self, x, key_embedding=None):
        self.seen.append(
            None
            if key_embedding is None
            else (key_embedding.embedding.detach().clone(), key_embedding.key_fingerprint)
        )
        return super().forward(x, key_embedding=key_embedding)


def _training_cfg():
    return OmegaConf.create(
        {
            "training": {
                "epochs": 1,
                "batch_size": 2,
                "accumulation_steps": 1,
                "mixed_precision": False,
                "learning_rate": 1e-3,
                "weight_decay": 0.0,
                "betas": [0.9, 0.999],
                "warmup_epochs": 0,
                "min_lr": 1e-6,
                "label_smoothing": 0.0,
                "clip_grad_norm": 1.0,
                "save_every_n_epochs": 100,
                "keep_best_k": 1,
                "early_stopping_patience": 100,
            },
            "logging": {"use_tensorboard": False},
        }
    )


def test_trainer_passes_matching_key_conditioning_and_updates_key_mlp(tmp_path):
    root = _write_encrypted_dataset(tmp_path / "enc", [KEY_A, KEY_B], [0, 1, 0, 1])
    ds = PrecomputedEncryptedCIFAR(root, "train", keys_by_id={0: KEY_A, 1: KEY_B}, normalize=False)
    loader = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=collate_key_conditioned_batch)
    model = _RecordingCryptoViT()
    before = [p.detach().clone() for p in model.pos_encoding.key_mlp.parameters()]
    Trainer(model, _training_cfg(), torch.device("cpu"), tmp_path / "exp").fit(loader, loader)
    assert len(model.seen) == 4
    expected_rows = [
        torch.cat(
            [
                derive_key_embedding(KEY_A, "v1", 32),
                derive_key_embedding(KEY_B, "v1", 32),
            ],
            dim=0,
        ),
        torch.cat(
            [
                derive_key_embedding(KEY_A, "v1", 32),
                derive_key_embedding(KEY_B, "v1", 32),
            ],
            dim=0,
        ),
    ]
    for index, (embedding, fingerprint) in enumerate(model.seen):
        assert torch.equal(embedding, expected_rows[index % 2])
        assert fingerprint == (key_fingerprint(KEY_A), key_fingerprint(KEY_B))
    after = list(model.pos_encoding.key_mlp.parameters())
    assert any(not torch.equal(b, a.detach()) for b, a in zip(before, after))


def test_device_handling_for_conditioning():
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    cond = derive_key_conditioning(KEY_A, "v1", 32)
    for device in devices:
        moved = cond.to(device)
        assert moved.embedding.device.type == device.type
        model = _tiny_model("required").to(device).eval()
        with torch.no_grad():
            out = model(
                torch.randn(2, 3, 16, 16, device=device),
                key_embedding=moved,
            )
        assert out.device.type == device.type
        assert torch.isfinite(out).all()


# ---------------------------------------------------------------------------
# Evaluation semantics
# ---------------------------------------------------------------------------


def test_correct_wrong_and_unseen_conditions_use_actual_key_identity():
    correct = make_key_condition(
        KEY_A,
        ciphertext_key_fingerprint=key_fingerprint(KEY_A),
        training_key_fingerprints=[key_fingerprint(k) for k in TRAIN_KEYS],
        scheme="v1",
        embed_dim=32,
    )
    wrong = make_key_condition(
        KEY_B,
        ciphertext_key_fingerprint=key_fingerprint(KEY_A),
        training_key_fingerprints=[key_fingerprint(k) for k in TRAIN_KEYS],
        scheme="v1",
        embed_dim=32,
    )
    unseen = make_key_condition(
        KEY_C,
        ciphertext_key_fingerprint=key_fingerprint(KEY_A),
        training_key_fingerprints=[key_fingerprint(k) for k in TRAIN_KEYS],
        scheme="v1",
        embed_dim=32,
    )
    assert (correct.role, wrong.role, unseen.role) == ("correct", "wrong", "unseen")
    assert correct.key_fingerprint == key_fingerprint(KEY_A)
    assert wrong.key_fingerprint == key_fingerprint(KEY_B)
    assert unseen.key_fingerprint == key_fingerprint(KEY_C)
    assert correct.seen_in_training and wrong.seen_in_training
    assert not unseen.seen_in_training
    assert key_fingerprint(KEY_C) not in unseen.training_key_fingerprints
    assert not torch.allclose(correct.conditioning.embedding, wrong.conditioning.embedding)
    assert not torch.allclose(correct.conditioning.embedding, unseen.conditioning.embedding)
    assert all(isinstance(c, KeyEvaluationCondition) for c in (correct, wrong, unseen))
    assert verify_key_condition(correct, KEY_A) is correct
    assert verify_key_condition(unseen, KEY_C) is unseen


def test_evaluation_interface_cannot_label_arbitrary_embeddings_as_correct():
    conditioning = derive_key_conditioning(KEY_A, "v1", 32)
    for bad in (
        torch.zeros(1, 32),
        conditioning,
        conditioning.embedding,
        None,
    ):
        with pytest.raises(TypeError):
            make_key_condition(
                bad,
                ciphertext_key_fingerprint=key_fingerprint(KEY_A),
                training_key_fingerprints=[key_fingerprint(KEY_A)],
                scheme="v1",
                embed_dim=32,
            )


def test_tampered_conditioning_fails_key_bound_verification():
    good = derive_key_conditioning(KEY_A, "v1", 32)
    tampered = replace(good, embedding=torch.zeros_like(good.embedding))
    with pytest.raises(KeyConditioningError, match="does not match"):
        verify_key_conditioning(tampered, key=KEY_A)
    wrong_key = derive_key_conditioning(KEY_B, "v1", 32)
    with pytest.raises(KeyConditioningError, match="fingerprint"):
        verify_key_conditioning(wrong_key, key=KEY_A)
