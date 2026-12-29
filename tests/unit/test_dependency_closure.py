"""Focused tests for the P4 dependency closure (2026-12-13).

Covers only what the P4 closure added, so it does not repeat
`test_precomputed_encrypted.py`:

* `cryptovit.crypto.streams`: `EncryptionStreams`, `key_fingerprint`,
  `validate_image_array`, and byte equality with the public `encrypt` /
  `decrypt` for `v1`;
* `cryptovit.datasets.precomputed_encrypted`: the three module helpers;
* `cryptovit.evaluation.batch_compat.unpack_batch` and the two- and
  three-element batch paths of `evaluate_model_batched`.

The batch path is tested through `batch_compat` because
`cryptovit.evaluation.metrics` is a KEEP file: the adapter calls that unchanged
evaluator, so the assertions below still check key forwarding and the two
batch contracts.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from cryptovit.crypto.streams import (
    EncryptionStreams,
    key_fingerprint,
    validate_image_array,
)
from cryptovit.datasets.precomputed_encrypted import (
    primary_split_name,
    sha256_indices,
    split_dir,
)
from cryptovit.encryption import decrypt, encrypt
from cryptovit.evaluation.batch_compat import evaluate_model_batched, unpack_batch

KEY = "closure-test-key"
SHAPES = [(8, 8, 3), (16, 16, 3), (16, 16)]


def _image(shape, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, shape, dtype=np.uint8)


# ---------------------------------------------------------------------------
# key_fingerprint
# ---------------------------------------------------------------------------

def test_key_fingerprint_is_the_first_16_hex_of_sha256():
    assert key_fingerprint(KEY) == hashlib.sha256(KEY.encode()).hexdigest()[:16]
    assert len(key_fingerprint(KEY)) == 16


def test_key_fingerprint_treats_str_and_bytes_alike():
    assert key_fingerprint(KEY) == key_fingerprint(KEY.encode("utf-8"))
    assert key_fingerprint("key-a") != key_fingerprint("key-b")


def test_key_fingerprint_rejects_other_types():
    with pytest.raises(TypeError, match="str or bytes"):
        key_fingerprint(123)


# ---------------------------------------------------------------------------
# EncryptionStreams
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("shape", SHAPES)
def test_streams_encrypt_is_byte_identical_to_public_encrypt(shape):
    image = _image(shape)
    streams = EncryptionStreams(KEY, shape)
    assert np.array_equal(streams.encrypt(image), encrypt(image, KEY)[0])


@pytest.mark.parametrize("shape", SHAPES)
def test_streams_decrypt_is_byte_identical_to_public_decrypt(shape):
    image = _image(shape, seed=1)
    ciphertext, meta = encrypt(image, KEY)
    streams = EncryptionStreams(KEY, shape)
    assert np.array_equal(streams.decrypt(ciphertext), decrypt(ciphertext, KEY, meta))
    assert np.array_equal(streams.decrypt(ciphertext), image)


@pytest.mark.parametrize("shape", SHAPES)
def test_streams_reject_a_different_shape(shape):
    streams = EncryptionStreams(KEY, shape)
    with pytest.raises(ValueError, match="does not match cached streams"):
        streams.encrypt(_image((4, 4, 3)))


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"key": "", "shape": (8, 8, 3)}, "must not be empty"),
        ({"key": "   ", "shape": (8, 8, 3)}, "must not be empty"),
        ({"key": 1, "shape": (8, 8, 3)}, "str or bytes"),
        ({"key": KEY, "shape": (8, 8, 3), "transient_steps": -1}, "nonnegative"),
        ({"key": KEY, "shape": (8, 8, 3, 1)}, r"\(H, W\)"),
        ({"key": KEY, "shape": (8, 8, 1)}, "channel dimension must be 3"),
    ],
)
def test_streams_reject_bad_arguments(kwargs, match):
    with pytest.raises((TypeError, ValueError), match=match):
        EncryptionStreams(**kwargs)


@pytest.mark.parametrize(
    "bad, match",
    [
        ([[0, 1]], "must be a numpy array"),
        (np.zeros((4, 4), dtype=np.float32), "must be uint8"),
        (np.zeros((4, 4, 4), dtype=np.uint8), "exactly 3 channels"),
        (np.zeros((4, 4, 4, 1), dtype=np.uint8), "2 dimensions"),
        (np.zeros((0, 4), dtype=np.uint8), "nonempty"),
    ],
)
def test_validate_image_array_contract(bad, match):
    with pytest.raises((TypeError, ValueError), match=match):
        validate_image_array(bad)


def test_streams_do_not_change_with_repeated_use():
    shape = (8, 8, 3)
    image = _image(shape, seed=2)
    streams = EncryptionStreams(KEY, shape)
    first = streams.encrypt(image)
    second = streams.encrypt(image)
    assert np.array_equal(first, second)
    assert np.array_equal(EncryptionStreams(KEY, shape).encrypt(image), first)


# ---------------------------------------------------------------------------
# precomputed_encrypted helpers
# ---------------------------------------------------------------------------

def test_sha256_indices_is_stable_and_detects_change():
    a = np.arange(10, dtype=np.int64)
    assert sha256_indices(a) == sha256_indices(a.copy())
    assert sha256_indices(a) == sha256_indices(a.astype(np.int32))
    assert sha256_indices(a) != sha256_indices(a + 1)


@pytest.mark.parametrize("bad", ["", "../train", "train/../test", "a\\b", ".", ".."])
def test_split_dir_rejects_traversal(bad):
    with pytest.raises(ValueError, match="Invalid split name"):
        split_dir("root", bad)


def test_split_dir_accepts_a_plain_name(tmp_path):
    assert split_dir(tmp_path, "train") == tmp_path / "train"


@pytest.mark.parametrize(
    "split, expected",
    [("train", "train"), ("val", "val"), ("test", "test"),
     ("test_unseen_key0", "test")],
)
def test_primary_split_name(split, expected):
    assert primary_split_name(split) == expected


# ---------------------------------------------------------------------------
# unpack_batch and the two batch contracts of evaluate_model_batched
# ---------------------------------------------------------------------------

class _KeySpy(nn.Module):
    """Records the key embedding that reaches forward()."""

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(3 * 4 * 4, 2)
        self.seen = []

    def forward(self, x, key_embedding=None):
        self.seen.append(None if key_embedding is None else key_embedding.detach().clone())
        return self.linear(x.flatten(1))


def _data(with_key: bool, n: int = 8):
    torch.manual_seed(0)
    x = torch.randn(n, 3, 4, 4)
    y = torch.arange(n) % 2
    if with_key:
        return TensorDataset(x, y, torch.ones(n, 8))
    return TensorDataset(x, y)


def test_unpack_batch_two_elements_gives_no_key():
    x, y = torch.zeros(2, 3), torch.zeros(2, dtype=torch.long)
    images, labels, key = unpack_batch((x, y))
    assert images is x and labels is y and key is None


def test_unpack_batch_three_elements_gives_the_key():
    x, y, k = torch.zeros(2, 3), torch.zeros(2, dtype=torch.long), torch.zeros(2, 8)
    images, labels, key = unpack_batch((x, y, k))
    assert images is x and labels is y and key is k


@pytest.mark.parametrize("batch", [(torch.zeros(1),), (torch.zeros(1),) * 4])
def test_unpack_batch_rejects_other_lengths(batch):
    with pytest.raises(ValueError, match="2- or 3-element batch"):
        unpack_batch(batch)


def test_evaluate_model_forwards_three_element_batch_keys():
    model = _KeySpy().eval()
    loader = DataLoader(_data(with_key=True), batch_size=4, shuffle=False)
    results = evaluate_model_batched(model, loader, torch.device("cpu"), num_classes=2)
    assert results["num_samples"] == 8
    assert len(model.seen) == 2
    assert all(k is not None and tuple(k.shape) == (4, 8) for k in model.seen)
    assert len(results["confusion_matrix"]) == 2


def test_evaluate_model_two_element_batch_passes_no_key():
    model = _KeySpy().eval()
    loader = DataLoader(_data(with_key=False), batch_size=4, shuffle=False)
    results = evaluate_model_batched(model, loader, torch.device("cpu"), num_classes=2)
    assert results["num_samples"] == 8
    assert all(k is None for k in model.seen)
    assert 0.0 <= results["accuracy"] <= 1.0


def test_evaluate_model_keeps_the_fixed_key_fallback():
    model = _KeySpy().eval()
    loader = DataLoader(_data(with_key=False), batch_size=4, shuffle=False)
    fixed = torch.zeros(1, 8)
    evaluate_model_batched(
        model, loader, torch.device("cpu"), num_classes=2, key_embedding=fixed
    )
    assert all(k is not None and tuple(k.shape) == (1, 8) for k in model.seen)
