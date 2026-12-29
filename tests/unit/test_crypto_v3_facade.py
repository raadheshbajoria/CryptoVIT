"""Facade integration for the ported ``cv_chaos_v3`` scheme (P3, gate E).

Every test calls the real Phase 3 transform through the P2 facade. There are no
mocks. The scheme has a per-image nonce, so ``split_id`` and ``index`` are part
of the call and of the metadata.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from cryptovit.crypto import (
    CipherText,
    MetadataError,
    MissingKeyError,
    UnsupportedInputError,
    available_schemes,
    decrypt_image,
    describe_schemes,
    encrypt_image,
    get_scheme,
    key_fingerprint,
)
from cryptovit.crypto.chaos_v3 import generator, transform

KEY = "CV-P3-E-facade"
SPLIT = 0


def make_image(seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (96, 96, 3), dtype=np.uint8)


def test_scheme_is_registered_and_available():
    assert "cv_chaos_v3" in available_schemes()
    spec = get_scheme("cv_chaos_v3")
    assert spec.available is True
    assert spec.requires_nonce is True
    assert spec.family == "patch_hyperchaos"
    assert spec.input_spec.exact_shape == (96, 96, 3)
    assert spec.adapter.transient_steps == generator.TRANSIENT == 2000


def test_describe_schemes_reports_the_ported_algorithm():
    info = {entry.scheme: entry for entry in describe_schemes()}["cv_chaos_v3"]
    assert info.available is True
    assert info.unavailable_reason == ""
    assert info.algorithm["integrator"].startswith("RK4, h=0.005")
    assert info.algorithm["geometry"].startswith("96x96x3")
    assert info.algorithm["chaotic_system"].startswith("4D hyperchaos, a=10")


def test_facade_encryption_matches_the_direct_transform_byte_identical():
    source = make_image()
    direct = transform.encrypt_image(source, KEY, SPLIT, 3)
    wrapped = encrypt_image(source, KEY, scheme="cv_chaos_v3", split_id=SPLIT, index=3)
    assert wrapped.array.tobytes() == direct.tobytes()


def test_facade_decryption_matches_the_direct_transform():
    source = make_image(8)
    cipher = encrypt_image(source, KEY, scheme="cv_chaos_v3", split_id=SPLIT, index=4)
    direct = transform.decrypt_image(cipher.array, KEY, SPLIT, 4)
    assert np.array_equal(decrypt_image(cipher, KEY), direct)


def test_round_trip_through_the_facade():
    source = make_image(11)
    cipher = encrypt_image(source, KEY, scheme="cv_chaos_v3", split_id=SPLIT, index=5)
    assert isinstance(cipher, CipherText)
    assert cipher.scheme == "cv_chaos_v3"
    assert cipher.shape == source.shape
    assert cipher.array.dtype == np.uint8
    assert not np.array_equal(cipher.array, source)
    assert np.array_equal(decrypt_image(cipher, KEY), source)


def test_metadata_carries_the_nonce_identifiers_and_no_secret():
    cipher = encrypt_image(make_image(12), KEY, scheme="cv_chaos_v3", split_id=2, index=9)
    meta = cipher.metadata
    assert meta["scheme"] == "cv_chaos_v3"
    assert meta["requires_nonce"] is True
    assert meta["split_id"] == 2 and meta["index"] == 9
    # The transform's own warm-up, not the facade default of 1000.
    assert meta["transient_steps"] == 2000
    assert meta["key_fingerprint"] == key_fingerprint(KEY.encode("utf-8"))
    assert "key_hash" not in meta
    assert KEY not in json.dumps(meta, default=str)


def test_raw_array_decryption_with_explicit_nonce_identifiers():
    source = make_image(13)
    cipher = encrypt_image(source, KEY, scheme="cv_chaos_v3", split_id=1, index=4)
    restored = decrypt_image(
        cipher.array, KEY, scheme="cv_chaos_v3", split_id=1, index=4, transient_steps=2000
    )
    assert np.array_equal(restored, source)


def test_raw_array_decryption_without_nonce_identifiers_is_rejected():
    cipher = encrypt_image(make_image(13), KEY, scheme="cv_chaos_v3", split_id=1, index=4)
    with pytest.raises(MetadataError, match="split_id and index"):
        decrypt_image(cipher.array, KEY, scheme="cv_chaos_v3")


def test_encryption_without_nonce_identifiers_is_rejected():
    with pytest.raises(MetadataError, match="split_id"):
        encrypt_image(make_image(), KEY, scheme="cv_chaos_v3")
    with pytest.raises(MetadataError, match="split_id"):
        encrypt_image(make_image(), KEY, scheme="cv_chaos_v3", split_id=0)


@pytest.mark.parametrize("shape", [(64, 64, 3), (96, 96), (96, 96, 4), (224, 224, 3), (100, 96, 3)])
def test_wrong_geometry_is_rejected_and_never_resized(shape):
    with pytest.raises(UnsupportedInputError):
        encrypt_image(
            np.zeros(shape, dtype=np.uint8), KEY, scheme="cv_chaos_v3", split_id=0, index=0
        )


def test_missing_key_is_rejected():
    with pytest.raises(MissingKeyError):
        encrypt_image(make_image(), None, scheme="cv_chaos_v3", split_id=0, index=0)


def test_wrong_key_or_wrong_nonce_does_not_restore():
    source = make_image(14)
    cipher = encrypt_image(source, KEY, scheme="cv_chaos_v3", split_id=SPLIT, index=0)
    assert not np.array_equal(decrypt_image(cipher, KEY + "X"), source)
    assert not np.array_equal(decrypt_image(cipher, KEY, index=1), source)
    assert not np.array_equal(decrypt_image(cipher, KEY, split_id=1), source)


def test_nonce_identifiers_rejected_for_schemes_that_have_no_nonce():
    with pytest.raises(MetadataError):
        encrypt_image(np.zeros((8, 8, 3), np.uint8), "k", scheme="v1", split_id=0, index=0)
    cipher = encrypt_image(np.zeros((8, 8, 3), np.uint8), "k", scheme="v1", transient_steps=10)
    with pytest.raises(MetadataError):
        decrypt_image(cipher, "k", split_id=0, index=0)


def test_other_schemes_still_round_trip():
    image = (np.arange(16 * 16 * 3, dtype=np.uint32).reshape(16, 16, 3) % 256).astype(np.uint8)
    for scheme in ("v1", "v2", "block2"):
        cipher = encrypt_image(image, "p3-key", scheme=scheme, transient_steps=10)
        assert cipher.metadata["facade_version"] == "p3"
        assert np.array_equal(decrypt_image(cipher, "p3-key"), image)
