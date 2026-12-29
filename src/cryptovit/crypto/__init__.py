"""Additive cipher facade (P2).

``cryptovit.crypto`` wraps the existing implementations in
``cryptovit.encryption``. It adds no cipher, changes no parameter and renames
no module. Selection is explicit:

    from cryptovit.crypto import encrypt_image, decrypt_image

    cipher = encrypt_image(image, key="secret", scheme="v1")
    image = decrypt_image(cipher, key="secret")

``cv_chaos_v3`` is registered but unavailable until P3 ports it.
"""

from __future__ import annotations

from cryptovit.crypto.adapters import (
    BlockSchemeAdapter,
    CipherAdapter,
    CoreSchemeAdapter,
    NonceCipherAdapter,
)
from cryptovit.crypto.base import (
    CipherSpec,
    InputSpec,
    SchemeInfo,
    available_schemes,
    describe_schemes,
    get_scheme,
    register_pattern,
    register_scheme,
    scheme_ids,
)
from cryptovit.crypto.errors import (
    CryptoFacadeError,
    InvalidKeyError,
    MetadataError,
    MissingKeyError,
    SchemeUnavailableError,
    UnknownSchemeError,
    UnsupportedInputError,
)
from cryptovit.crypto.facade import (
    CipherText,
    decrypt_image,
    encrypt_image,
    key_fingerprint,
    roundtrip_ok,
)

__all__ = [
    "CipherAdapter",
    "NonceCipherAdapter",
    "CoreSchemeAdapter",
    "BlockSchemeAdapter",
    "CipherSpec",
    "SchemeInfo",
    "InputSpec",
    "CipherText",
    "available_schemes",
    "scheme_ids",
    "describe_schemes",
    "get_scheme",
    "key_fingerprint",
    "register_scheme",
    "register_pattern",
    "encrypt_image",
    "decrypt_image",
    "roundtrip_ok",
    "CryptoFacadeError",
    "UnknownSchemeError",
    "SchemeUnavailableError",
    "MissingKeyError",
    "InvalidKeyError",
    "UnsupportedInputError",
    "MetadataError",
]
