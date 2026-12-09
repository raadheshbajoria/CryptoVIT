from __future__ import annotations

import numpy as np
import pytest

from cryptovit.encryption import encrypt
from cryptovit.evaluation.attacks import (
    decrypt_with_recovered,
    recover_block_key,
    recovery_scores,
)


def _images(n, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        base = rng.integers(0, 256, (7, 7, 3)).repeat(4, 0).repeat(4, 1).astype(int)
        out.append(np.clip(base + rng.integers(-3, 4, base.shape), 0, 255).astype(np.uint8))
    return out


def test_one_known_pair_breaks_block2():
    known, targets = _images(1), _images(3, seed=1)
    enc = lambda x: encrypt(x, "secret", 1000, scheme="block2")[0]  # noqa: E731
    key = recover_block_key(known, [enc(x) for x in known], block=2)
    assert key.resolved_fraction == 1.0
    for t in targets:
        assert np.array_equal(decrypt_with_recovered(key, enc(t)), t)


def test_attack_fails_on_per_pixel_scheme():
    known, targets = _images(2), _images(2, seed=1)
    enc = lambda x: encrypt(x, "secret", 1000, scheme="v1")[0]  # noqa: E731
    key = recover_block_key(known, [enc(x) for x in known], block=2)
    score = recovery_scores(targets[0], decrypt_with_recovered(key, enc(targets[0])))
    assert score["exact_pixel_fraction"] < 0.05


def test_recovery_scores():
    a = np.zeros((4, 4, 3), dtype=np.uint8)
    assert recovery_scores(a, a)["psnr_db"] == float("inf")
    b = a.copy()
    b[0, 0, 0] = 255
    s = recovery_scores(a, b)
    assert s["exact_pixel_fraction"] == pytest.approx(47 / 48)


def test_mismatched_inputs_rejected():
    with pytest.raises(ValueError):
        recover_block_key([], [])
