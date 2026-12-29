"""v1 compatibility across the two branches, pinned by golden hashes.

The expected values below were produced by the ORIGINAL worktree
(``feature/cryptovit-review-demo``, commit b5f6392) with its own
``cryptovit.encryption.encrypt`` at ``transient_steps=50``. They are constants
of the original implementation, not of this branch. Reproducing them here
proves that the unified ``v1`` path, reached through the facade, is
byte-identical to the original.

Inputs are arithmetic patterns, so they do not depend on a random generator:
``((i * 37 + 11) mod 256)`` in row-major order, uint8.
"""

from __future__ import annotations

import hashlib

import numpy as np

from cryptovit.crypto import CipherText, decrypt_image, encrypt_image
from cryptovit.encryption.encrypt import encrypt as core_encrypt

STEPS = 50

GOLDEN = {
    "cifar28_rgb": {
        "shape": (28, 28, 3),
        "key": "p2-golden-key-a",
        "plain_sha256": "33bb432d0a5684cce3434961207fa233e0000443017af202ce066ddb071b60db",
        "cipher_sha256": "fc2be06d90a9dadd9953a503d023d4e965ee89a38975b33c5c7fda006e63d35b",
    },
    "cifar96_rgb": {
        "shape": (96, 96, 3),
        "key": "p2-golden-key-b",
        "plain_sha256": "821f651baeb6f50ac7a54b90efcc715e20471a443b9f47e75ed694d11085da84",
        "cipher_sha256": "0844827fcdc046ed75b7fddbce11ed405dd4ae7dfcb71aeb8a45119695523ae5",
    },
    "gray32": {
        "shape": (32, 32),
        "key": b"p2-golden-key-c",
        "plain_sha256": "ffbad8f947474cfdd5b2bb22d7e0bf5ee8ba2b7af859d0c2bb28622db6a4be47",
        "cipher_sha256": "982eaf4d4a3262f39b69c6be0d6f2abbcd6f31bd2f5730df9f0a5d91a98a6582",
    },
}


def make_image(shape: tuple[int, ...]) -> np.ndarray:
    base = np.arange(int(np.prod(shape)), dtype=np.uint64).reshape(shape)
    return ((base * 37 + 11) % 256).astype(np.uint8)


def sha(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def test_golden_constants_self_consistent():
    for case in GOLDEN.values():
        image = make_image(case["shape"])
        assert sha(image) == case["plain_sha256"], (
            "test input no longer matches the recorded plaintext"
        )


def test_facade_v1_reproduces_original_ciphertext():
    for name, case in GOLDEN.items():
        image = make_image(case["shape"])
        cipher = encrypt_image(image, case["key"], scheme="v1", transient_steps=STEPS)
        assert cipher.array.shape == case["shape"], name
        assert cipher.array.dtype == np.uint8, name
        assert sha(cipher.array) == case["cipher_sha256"], name


def test_core_v1_reproduces_original_ciphertext():
    for name, case in GOLDEN.items():
        image = make_image(case["shape"])
        cipher, _ = core_encrypt(image, case["key"], transient_steps=STEPS, scheme="v1")
        assert sha(cipher) == case["cipher_sha256"], name


def test_golden_ciphertext_decrypts_exactly():
    for name, case in GOLDEN.items():
        image = make_image(case["shape"])
        cipher = encrypt_image(image, case["key"], scheme="v1", transient_steps=STEPS)
        assert sha(decrypt_image(cipher, case["key"])) == case["plain_sha256"], name


def test_metadata_shape_matches_golden_shape():
    for name, case in GOLDEN.items():
        image = make_image(case["shape"])
        cipher = encrypt_image(image, case["key"], scheme="v1", transient_steps=STEPS)
        assert isinstance(cipher, CipherText)
        assert tuple(cipher.metadata["shape"]) == case["shape"], name
        assert cipher.metadata["scheme"] == "v1", name


def test_facade_and_core_agree_on_96px():
    case = GOLDEN["cifar96_rgb"]
    image = make_image(case["shape"])
    wrapped = encrypt_image(image, case["key"], scheme="v1", transient_steps=STEPS)
    core, _ = core_encrypt(image, case["key"], transient_steps=STEPS, scheme="v1")
    assert wrapped.array.tobytes() == core.tobytes()
