"""Focused tests for the additive cipher facade (P2).

Every test calls the real implementations in ``cryptovit.encryption``. There
are no mocks of encryption functions.

Runtime is kept small with ``transient_steps=25``; the pinned compatibility
test uses the golden value order instead.
"""

from __future__ import annotations

import inspect
import json

import numpy as np
import pytest

from cryptovit.crypto import (
    CipherText,
    CryptoFacadeError,
    InvalidKeyError,
    MetadataError,
    MissingKeyError,
    UnknownSchemeError,
    UnsupportedInputError,
    available_schemes,
    decrypt_image,
    describe_schemes,
    encrypt_image,
    get_scheme,
    key_fingerprint,
    roundtrip_ok,
    scheme_ids,
)
from cryptovit.encryption.encrypt import encrypt as core_encrypt

STEPS = 25


def make_image(height: int, width: int, channels: int | None = None, offset: int = 0) -> np.ndarray:
    shape = (height, width) if channels is None else (height, width, channels)
    size = height * width * (channels or 1)
    base = np.arange(size, dtype=np.uint64).reshape(shape) + np.uint64(offset)
    return ((base * 37 + 11) % 256).astype(np.uint8)


class TestDiscovery:
    def test_available_schemes_lists_implemented(self):
        schemes = available_schemes()
        assert "v1" in schemes
        assert "v2" in schemes
        assert "block2" in schemes
        assert "cv_chaos_v3" in schemes

    def test_scheme_ids_include_unported_v3(self):
        assert "cv_chaos_v3" in scheme_ids()

    def test_describe_schemes_reports_availability(self):
        info = {entry.scheme: entry for entry in describe_schemes()}
        assert info["v1"].available is True
        assert info["v1"].deterministic is True
        assert info["v1"].requires_nonce is False
        assert info["cv_chaos_v3"].available is True
        assert info["cv_chaos_v3"].requires_nonce is True
        assert info["cv_chaos_v3"].unavailable_reason == ""

    def test_unknown_scheme_rejected_with_choices(self):
        with pytest.raises(UnknownSchemeError) as excinfo:
            get_scheme("v3")
        assert "v1" in str(excinfo.value)

    def test_v3_is_available_after_p3_port(self):
        spec = get_scheme("cv_chaos_v3")
        assert spec.adapter is not None
        assert spec.requires_nonce is True

    def test_block_family_resolved_dynamically(self):
        spec = get_scheme("block6")
        assert spec.scheme == "block6"
        assert spec.adapter.block_size == 6
        assert spec.input_spec.divisible_by == 6


class TestEncryptDecrypt:
    def test_v1_roundtrip_rgb_96(self):
        image = make_image(96, 96, 3)
        cipher = encrypt_image(image, "p2-key-a", scheme="v1", transient_steps=STEPS)
        assert np.array_equal(decrypt_image(cipher, "p2-key-a"), image)

    def test_v1_roundtrip_grayscale(self):
        image = make_image(32, 32)
        cipher = encrypt_image(image, b"p2-key-b", scheme="v1", transient_steps=STEPS)
        assert np.array_equal(decrypt_image(cipher, b"p2-key-b"), image)

    def test_v2_roundtrip_rgb(self):
        image = make_image(16, 16, 3)
        cipher = encrypt_image(image, "p2-key-c", scheme="v2", transient_steps=STEPS)
        assert cipher.scheme == "v2"
        assert np.array_equal(decrypt_image(cipher, "p2-key-c"), image)

    def test_block2_roundtrip_rgb(self):
        image = make_image(16, 16, 3)
        cipher = encrypt_image(image, "p2-key-d", scheme="block2", transient_steps=STEPS)
        assert np.array_equal(decrypt_image(cipher, "p2-key-d"), image)

    def test_block6_roundtrip_grayscale(self):
        image = make_image(12, 12)
        cipher = encrypt_image(image, "p2-key-e", scheme="block6", transient_steps=STEPS)
        assert np.array_equal(decrypt_image(cipher, "p2-key-e"), image)

    def test_ciphertext_representation_preserved(self):
        image = make_image(16, 16, 3)
        cipher = encrypt_image(image, "p2-key-f", scheme="v1", transient_steps=STEPS)
        assert isinstance(cipher.array, np.ndarray)
        assert cipher.array.dtype == np.uint8
        assert cipher.array.shape == image.shape
        assert cipher.shape == image.shape
        assert not np.array_equal(cipher.array, image)

    def test_roundtrip_helper(self):
        assert roundtrip_ok(make_image(8, 8, 3), "p2-key-g", scheme="v1", transient_steps=STEPS)

    def test_deterministic_encryption(self):
        image = make_image(16, 16, 3)
        first = encrypt_image(image, "p2-key-h", scheme="v1", transient_steps=STEPS)
        second = encrypt_image(image, "p2-key-h", scheme="v1", transient_steps=STEPS)
        assert np.array_equal(first.array, second.array)
        assert first.metadata["deterministic"] is True

    def test_wrong_key_does_not_restore(self):
        image = make_image(16, 16, 3)
        cipher = encrypt_image(image, "p2-key-right", scheme="v1", transient_steps=STEPS)
        wrong = decrypt_image(cipher, "p2-key-wrong")
        assert not np.array_equal(image, wrong)
        assert wrong.shape == image.shape


class TestMetadata:
    def test_metadata_carries_decryption_facts(self):
        image = make_image(16, 16, 3)
        key = "p2-key-metadata"
        cipher = encrypt_image(image, key, scheme="v2", transient_steps=STEPS)
        meta = cipher.metadata
        assert meta["scheme"] == "v2"
        assert meta["scheme_family"] == "permute_diffuse"
        assert tuple(meta["shape"]) == image.shape
        assert meta["dtype"] == "uint8"
        assert meta["transient_steps"] == STEPS
        assert meta["requires_nonce"] is False
        assert meta["key_fingerprint"] == key_fingerprint(key.encode("utf-8"))
        assert meta["algorithm"]["chaotic_system"].startswith("4D hyperchaotic")

    def test_metadata_holds_no_key_material(self):
        key = "p2-key-must-never-appear"
        cipher = encrypt_image(make_image(8, 8, 3), key, scheme="v1", transient_steps=STEPS)
        blob = json.dumps(cipher.metadata, default=str)
        assert key not in blob
        assert "key_hash" not in cipher.metadata
        assert all("key" not in field or field == "key_fingerprint" for field in cipher.metadata)

    def test_metadata_round_trips_through_decrypt(self):
        image = make_image(8, 8, 3)
        cipher = encrypt_image(image, "p2-key-i", scheme="v1", transient_steps=STEPS)
        rebuilt = CipherText(
            array=cipher.array,
            scheme=cipher.scheme,
            shape=cipher.shape,
            metadata=dict(cipher.metadata),
        )
        assert np.array_equal(decrypt_image(rebuilt, "p2-key-i"), image)

    def test_shape_mismatch_rejected(self):
        cipher = encrypt_image(make_image(8, 8, 3), "p2-key-j", scheme="v1", transient_steps=STEPS)
        broken = CipherText(
            array=make_image(4, 4, 3), scheme="v1", shape=(8, 8, 3), metadata=dict(cipher.metadata)
        )
        with pytest.raises(MetadataError):
            decrypt_image(broken, "p2-key-j")

    def test_conflicting_scheme_rejected(self):
        cipher = encrypt_image(make_image(8, 8, 3), "p2-key-k", scheme="v1", transient_steps=STEPS)
        with pytest.raises(MetadataError):
            decrypt_image(cipher, "p2-key-k", scheme="v2")

    def test_raw_array_needs_explicit_scheme(self):
        cipher = encrypt_image(make_image(8, 8, 3), "p2-key-l", scheme="v1", transient_steps=STEPS)
        with pytest.raises(MetadataError):
            decrypt_image(cipher.array, "p2-key-l")
        assert np.array_equal(
            decrypt_image(cipher.array, "p2-key-l", scheme="v1", transient_steps=STEPS),
            make_image(8, 8, 3),
        )


class TestValidation:
    def test_missing_key_rejected(self):
        with pytest.raises(MissingKeyError):
            encrypt_image(make_image(8, 8, 3), None, scheme="v1", transient_steps=STEPS)

    def test_empty_key_rejected(self):
        with pytest.raises(MissingKeyError):
            encrypt_image(make_image(8, 8, 3), "   ", scheme="v1", transient_steps=STEPS)

    def test_non_text_key_rejected(self):
        with pytest.raises(InvalidKeyError):
            encrypt_image(make_image(8, 8, 3), 12345, scheme="v1", transient_steps=STEPS)

    def test_non_uint8_rejected(self):
        with pytest.raises(UnsupportedInputError):
            encrypt_image(
                np.zeros((8, 8, 3), dtype=np.float32), "k", scheme="v1", transient_steps=STEPS
            )

    def test_four_dimensional_rejected(self):
        with pytest.raises(UnsupportedInputError):
            encrypt_image(
                np.zeros((2, 8, 8, 3), dtype=np.uint8), "k", scheme="v1", transient_steps=STEPS
            )

    def test_two_channels_rejected(self):
        with pytest.raises(UnsupportedInputError):
            encrypt_image(
                np.zeros((8, 8, 2), dtype=np.uint8), "k", scheme="v1", transient_steps=STEPS
            )

    def test_empty_image_rejected(self):
        with pytest.raises(UnsupportedInputError):
            encrypt_image(
                np.zeros((0, 8, 3), dtype=np.uint8), "k", scheme="v1", transient_steps=STEPS
            )

    def test_non_array_rejected(self):
        with pytest.raises(UnsupportedInputError):
            encrypt_image([[0, 1], [2, 3]], "k", scheme="v1", transient_steps=STEPS)

    def test_block_size_not_divisible_rejected(self):
        with pytest.raises(UnsupportedInputError) as excinfo:
            encrypt_image(make_image(10, 10, 3), "k", scheme="block4", transient_steps=STEPS)
        assert "divisible by 4" in str(excinfo.value)

    def test_bad_transient_steps_rejected(self):
        with pytest.raises(UnsupportedInputError):
            encrypt_image(make_image(8, 8, 3), "k", scheme="v1", transient_steps=-1)

    def test_facade_errors_share_one_base(self):
        with pytest.raises(CryptoFacadeError):
            get_scheme("nope")


class TestCompatibilityWithExistingCode:
    def test_facade_v1_matches_core_byte_identical(self):
        image = make_image(16, 16, 3)
        core, _ = core_encrypt(image, "p2-key-m", transient_steps=STEPS, scheme="v1")
        wrapped = encrypt_image(image, "p2-key-m", scheme="v1", transient_steps=STEPS)
        assert wrapped.array.tobytes() == core.tobytes()

    def test_facade_v2_matches_core_byte_identical(self):
        image = make_image(16, 16, 3)
        core, _ = core_encrypt(image, "p2-key-n", transient_steps=STEPS, scheme="v2")
        wrapped = encrypt_image(image, "p2-key-n", scheme="v2", transient_steps=STEPS)
        assert wrapped.array.tobytes() == core.tobytes()

    def test_facade_block2_matches_core_byte_identical(self):
        image = make_image(16, 16, 3)
        core, _ = core_encrypt(image, "p2-key-o", transient_steps=STEPS, scheme="block2")
        wrapped = encrypt_image(image, "p2-key-o", scheme="block2", transient_steps=STEPS)
        assert wrapped.array.tobytes() == core.tobytes()

    def test_core_signature_unchanged(self):
        params = inspect.signature(core_encrypt).parameters
        assert list(params) == ["image", "key", "transient_steps", "scheme"]
        assert params["scheme"].default == "v1"

    def test_adapter_does_not_wrap_core_errors(self):
        spec = get_scheme("block2")
        with pytest.raises(ValueError, match="divisible") as excinfo:
            spec.adapter.decrypt(make_image(5, 5, 3), b"p2-key-p", STEPS)
        assert not isinstance(excinfo.value, CryptoFacadeError)
