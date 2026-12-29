"""Compatibility surface for the pre-generated encrypted dataset pipeline.

The Phase 3 demo branch adds three helpers to its own
``cryptovit/encryption/encrypt.py``: ``EncryptionStreams``,
``key_fingerprint`` and ``validate_image_array``. The unified roadmap marks
``encryption/encrypt.py`` as KEEP, so this module holds the demo bodies
instead of editing that file.

Provenance: copied from
``CryptoVIT/src/cryptovit/encryption/encrypt.py``
(221 lines, sha256 ``79d62b5677dfd0c2…``, modified, untracked in that tree).
The function and class bodies are unchanged. The imports point at the unified
cipher primitives, so every stream comes from the unified ``KeyGenerator``.

The helpers add no new cipher maths. They reuse the same permutation,
keystream and DNA-rule sequence that ``cryptovit.encryption.encrypt`` builds,
and the outputs are byte-identical to the public ``encrypt`` and ``decrypt``
for ``v1``. ``tests/unit/test_dependency_closure.py`` pins that equality for
RGB and grayscale images.

``v1``, ``v2``, ``block<B>`` and ``cv_chaos_v3`` are not changed by this module.
"""

from __future__ import annotations

import hashlib
from typing import Tuple

import numpy as np

from cryptovit.encryption.diffusion import diffuse, inverse_diffuse
from cryptovit.encryption.key_generator import KeyGenerator
from cryptovit.encryption.permutation import (
    inverse_permute_image,
    permute_image,
)

__all__ = ["EncryptionStreams", "key_fingerprint", "validate_image_array"]


def validate_image_array(image: np.ndarray, name: str = "image") -> None:
    """Validate the supported nonempty uint8 grayscale/RGB image contract."""
    if not isinstance(image, np.ndarray):
        raise TypeError(f"{name} must be a numpy array")
    if image.dtype != np.uint8:
        raise TypeError(f"{name} must be uint8; got {image.dtype}.")
    if image.ndim not in (2, 3):
        raise ValueError(f"{name} must have 2 dimensions or 3 RGB channels")
    if image.ndim == 3 and image.shape[2] != 3:
        raise ValueError(f"{name} must have exactly 3 channels")
    if image.shape[0] < 1 or image.shape[1] < 1:
        raise ValueError(f"{name} dimensions must be nonempty")


def key_fingerprint(key: str | bytes) -> str:
    """Return a non-reversible identifier for a key (first 16 hex of SHA-256).

    Used to check that the ciphertext key and the model key embedding come from
    the same key without storing or returning the key itself.
    """
    if isinstance(key, str):
        key = key.encode("utf-8")
    if not isinstance(key, (bytes, bytearray)):
        raise TypeError("key must be str or bytes")
    return hashlib.sha256(bytes(key)).hexdigest()[:16]


class EncryptionStreams:
    """Key-derived streams for one image shape.

    The transform is deterministic for a given key and image shape: every
    image of the same H x W under the same key is permuted and diffused with
    the same permutation, keystream and DNA-rule sequence. Building a fresh
    ``KeyGenerator`` per image re-integrates the chaotic ODE for every sample,
    which is the dominant cost of dataset pre-generation.

    This class computes those three arrays once and reuses them. It does not
    change the transform: outputs are byte-identical to calling ``encrypt`` /
    ``decrypt`` per image.
    """

    def __init__(
        self,
        key: str | bytes,
        shape: Tuple[int, ...],
        transient_steps: int = 1000,
    ):
        if not isinstance(key, (str, bytes)):
            raise TypeError("key must be str or bytes")
        if len(key) == 0 or (isinstance(key, str) and not key.strip()):
            raise ValueError("key must not be empty")
        if not isinstance(transient_steps, int) or transient_steps < 0:
            raise ValueError("transient_steps must be a nonnegative integer")
        if len(shape) not in (2, 3):
            raise ValueError("shape must be (H, W) or (H, W, C)")
        if len(shape) == 3 and shape[2] != 3:
            raise ValueError("shape channel dimension must be 3")

        self.key = key
        self.shape = tuple(shape)
        self.transient_steps = transient_steps
        n = shape[0] * shape[1]

        kg = KeyGenerator(key, transient_steps=transient_steps)
        self.perm = kg.pixel_permutation(n)
        self.keystream = kg.diffusion_keystream(n)
        self.rules = kg.dna_rule_sequence(n)

    def encrypt(self, image: np.ndarray) -> np.ndarray:
        validate_image_array(image)
        if image.shape != self.shape:
            raise ValueError(
                f"image shape {image.shape} does not match cached streams {self.shape}"
            )
        permuted = permute_image(image, self.perm)
        return diffuse(permuted, self.keystream, self.rules)

    def decrypt(self, encrypted: np.ndarray) -> np.ndarray:
        validate_image_array(encrypted, "encrypted")
        if encrypted.shape != self.shape:
            raise ValueError(
                f"image shape {encrypted.shape} does not match cached streams {self.shape}"
            )
        undiffused = inverse_diffuse(encrypted, self.keystream, self.rules)
        return inverse_permute_image(undiffused, self.perm)
