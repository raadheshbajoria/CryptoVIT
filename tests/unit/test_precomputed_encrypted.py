"""Tests for the precomputed encrypted dataset and encryption fast path.

The dataset fixture writes a tiny synthetic directory; no CIFAR download or
real encryption campaign is required.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from cryptovit.datasets.precomputed_encrypted import (
    PrecomputedEncryptedCIFAR,
    key_embedding_ring,
    load_manifest,
)
from cryptovit.crypto.streams import EncryptionStreams, key_fingerprint
from cryptovit.encryption import decrypt, encrypt
from cryptovit.models.key_conditioning import (
    KeyConditioning,
    derive_key_conditioning,
)

KEY_A = "dataset-test-key-A"
KEY_B = "dataset-test-key-B"


def _write_split(root: Path, name: str, n: int, key_ids: np.ndarray, offset: int = 0):
    directory = root / name
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(offset)
    images = rng.integers(0, 256, (n, 16, 16, 3), dtype=np.uint8)
    np.save(directory / "images.npy", images)
    np.save(directory / "labels.npy", np.arange(n, dtype=np.int64) % 10)
    np.save(directory / "source_indices.npy", np.arange(offset, offset + n, dtype=np.int64))
    np.save(directory / "key_ids.npy", key_ids)
    return images


@pytest.fixture()
def synthetic_root(tmp_path: Path) -> Path:
    root = tmp_path / "enc"
    keys = [KEY_A, KEY_B]
    _write_split(root, "train", 6, np.array([0, 1, 0, 1, 0, 1], dtype=np.int16))
    _write_split(root, "val", 4, np.array([0, 0, 1, 1], dtype=np.int16), offset=100)
    _write_split(root, "test", 2, np.array([0, 0], dtype=np.int16), offset=200)
    manifest = {
        "dataset": "cifar10",
        "image_size": 16,
        "split_source": "test-fixture",
        "split_indices_sha256": {"train": "x", "val": "y", "test": "z"},
        "encryption": {"system": "hypertext", "scheme": "v1"},
        "splits": {name: {"count": 0} for name in ("train", "val", "test")},
        "key_policy": {
            "mode": "multi_key",
            "key_embed_dim": 256,
            "key_ids": [
                {"key_id": 0, "fingerprint": key_fingerprint(KEY_A)},
                {"key_id": 1, "fingerprint": key_fingerprint(KEY_B)},
            ],
            "held_out_test_sets": [],
        },
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def test_manifest_loads(synthetic_root):
    manifest = load_manifest(synthetic_root)
    assert manifest["dataset"] == "cifar10"
    assert manifest["key_policy"]["mode"] == "multi_key"


def test_missing_manifest_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_manifest(tmp_path)


def test_image_label_alignment(synthetic_root):
    ds = PrecomputedEncryptedCIFAR(
        synthetic_root, "train", keys_by_id={0: KEY_A, 1: KEY_B}
    )
    stored = np.load(synthetic_root / "train" / "images.npy")
    labels = np.load(synthetic_root / "train" / "labels.npy")
    image, label, _ = ds[3]
    assert label == int(labels[3])
    expected = torch.tensor(stored[3], dtype=torch.float32).permute(2, 0, 1).div_(255.0)
    expected = (expected - torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1)) / (
        torch.tensor([0.2023, 0.1994, 0.2010]).view(3, 1, 1)
    )
    assert torch.allclose(image, expected, atol=1e-5)


def test_key_embedding_matches_sample_key(synthetic_root):
    ds = PrecomputedEncryptedCIFAR(
        synthetic_root, "train", keys_by_id={0: KEY_A, 1: KEY_B}
    )
    _, _, emb0 = ds[0]
    _, _, emb1 = ds[1]
    assert isinstance(emb0, KeyConditioning)
    assert isinstance(emb1, KeyConditioning)
    cond_a = derive_key_conditioning(KEY_A, scheme="v1", embed_dim=256)
    cond_b = derive_key_conditioning(KEY_B, scheme="v1", embed_dim=256)
    assert torch.allclose(emb0.embedding, cond_a.embedding)
    assert torch.allclose(emb1.embedding, cond_b.embedding)
    assert emb0.key_fingerprint == key_fingerprint(KEY_A)
    assert emb1.key_fingerprint == key_fingerprint(KEY_B)
    assert not torch.allclose(emb0.embedding, emb1.embedding)


def test_missing_key_ring_is_rejected(synthetic_root):
    with pytest.raises(ValueError, match="requires keys_by_id"):
        PrecomputedEncryptedCIFAR(synthetic_root, "train")


def test_incomplete_key_ring_is_rejected(synthetic_root):
    with pytest.raises(ValueError, match="Missing keys"):
        PrecomputedEncryptedCIFAR(synthetic_root, "train", keys_by_id={0: KEY_A})


def test_with_key_false_returns_two_tuple(synthetic_root):
    ds = PrecomputedEncryptedCIFAR(synthetic_root, "test", with_key=False)
    item = ds[0]
    assert len(item) == 2
    assert isinstance(item[1], int)


def test_invalid_split_name_is_rejected(synthetic_root):
    with pytest.raises(ValueError, match="Invalid split"):
        PrecomputedEncryptedCIFAR(synthetic_root, "../train", with_key=False)


def test_split_isolation_source_indices(synthetic_root):
    train = np.load(synthetic_root / "train" / "source_indices.npy")
    val = np.load(synthetic_root / "val" / "source_indices.npy")
    test = np.load(synthetic_root / "test" / "source_indices.npy")
    assert not set(train.tolist()) & set(val.tolist())
    assert not set(train.tolist()) & set(test.tolist())
    assert not set(val.tolist()) & set(test.tolist())


def test_key_embedding_ring_requires_a_key():
    with pytest.raises(ValueError):
        key_embedding_ring({})


# ---------------------------------------------------------------------------
# Encryption fast path
# ---------------------------------------------------------------------------

def test_streams_are_byte_identical_to_public_encrypt():
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)
    streams = EncryptionStreams("fastpath-key", image.shape)
    fast = streams.encrypt(image)
    reference, meta = encrypt(image, "fastpath-key")
    assert np.array_equal(fast, reference)
    assert np.array_equal(streams.decrypt(reference), image)
    assert np.array_equal(decrypt(reference, "fastpath-key", meta), image)


def test_streams_reject_wrong_shape():
    streams = EncryptionStreams("k", (16, 16, 3))
    with pytest.raises(ValueError, match="does not match cached streams"):
        streams.encrypt(np.zeros((8, 8, 3), dtype=np.uint8))


def test_fixed_key_encryption_is_reproducible():
    rng = np.random.default_rng(1)
    image = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
    first, _ = encrypt(image, "fixed-key")
    second, _ = encrypt(image, "fixed-key")
    assert np.array_equal(first, second)


def test_different_keys_produce_different_ciphertext():
    rng = np.random.default_rng(2)
    image = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
    a, _ = encrypt(image, "key-a")
    b, _ = encrypt(image, "key-b")
    assert not np.array_equal(a, b)


def test_grayscale_streams_are_identical_to_public_encrypt():
    rng = np.random.default_rng(3)
    image = rng.integers(0, 256, (16, 16), dtype=np.uint8)
    streams = EncryptionStreams("gray-key", image.shape)
    assert np.array_equal(streams.encrypt(image), encrypt(image, "gray-key")[0])
