"""Public facade: explicit scheme selection over the existing ciphers.

``encrypt_image`` and ``decrypt_image`` are the only entry points. They
validate the input contract, route to the adapter of the named scheme, and
return the existing ciphertext array unchanged together with the metadata that
decryption needs.

Key material never leaves this module: metadata carries only a 16-hex key
fingerprint, not the key and not the full key hash. A per-image-nonce scheme
(``cv_chaos_v3``) also carries ``split_id`` and ``index``. Those two are public
identifiers; the nonce is key-derived, so it is never stored or returned.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from cryptovit.crypto import adapters as _adapters  # registers the schemes
from cryptovit.crypto.base import get_scheme
from cryptovit.crypto.errors import (
    InvalidKeyError,
    MetadataError,
    MissingKeyError,
    UnsupportedInputError,
)

DEFAULT_SCHEME = "v1"
DEFAULT_TRANSIENT_STEPS = 1000

#: Adapter-reported metadata the facade is allowed to record over its own values.
_ADAPTER_METADATA_KEYS = ("transient_steps", "split_id", "index")

_SPLIT_MAX = 255
_INDEX_MAX = (1 << 64) - 1


@dataclass(frozen=True)
class CipherText:
    """Ciphertext plus the metadata that decryption needs."""

    array: np.ndarray
    scheme: str
    shape: tuple[int, ...]
    metadata: Mapping[str, Any] = field(default_factory=dict)


def key_fingerprint(key: bytes) -> str:
    """Non-reversible 16-hex identifier of a key.

    Same convention as the demo branch helper of the same name: the first 16
    hex characters of SHA-256. The unified core keeps the full digest in its
    ``key_hash`` metadata field; the facade deliberately does not.
    """
    if not isinstance(key, (bytes, bytearray)):
        raise TypeError(f"key must be bytes; got {type(key).__name__}")
    return hashlib.sha256(bytes(key)).hexdigest()[:16]


def _key_bytes(key: Any) -> bytes:
    """Validate the key contract and return bytes. The key is not stored."""
    if key is None:
        raise MissingKeyError(
            "a key is required; the facade never falls back to an unkeyed path"
        )
    if isinstance(key, str):
        if not key.strip():
            raise MissingKeyError("key must not be empty or whitespace-only")
        return key.encode("utf-8")
    if isinstance(key, (bytes, bytearray)):
        raw = bytes(key)
        if not raw.strip():
            raise MissingKeyError("key must not be empty or whitespace-only")
        return raw
    raise InvalidKeyError(f"key must be str or bytes; got {type(key).__name__}")


def _transient(transient_steps: Any) -> int:
    if isinstance(transient_steps, bool) or not isinstance(transient_steps, (int, np.integer)):
        raise UnsupportedInputError(
            f"transient_steps must be an integer; got {type(transient_steps).__name__}"
        )
    steps = int(transient_steps)
    if steps < 0:
        raise UnsupportedInputError(f"transient_steps must be non-negative; got {steps}")
    return steps


def _nonce_int(value: Any, name: str, low: int, high: int) -> int:
    """Validate one nonce identifier, which decryption must reproduce exactly."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise UnsupportedInputError(f"{name} must be an integer; got {type(value).__name__}")
    number = int(value)
    if not low <= number <= high:
        raise UnsupportedInputError(f"{name} must be in [{low}, {high}]; got {number}")
    return number


def _nonce_args(spec: Any, split_id: Any, index: Any) -> tuple[int | None, int | None]:
    """Return the nonce identifiers for this scheme, or reject a mismatch."""
    if spec.requires_nonce:
        if split_id is None or index is None:
            raise MetadataError(
                f"scheme {spec.scheme!r} derives one nonce per image from "
                "(key, split_id, index); both identifiers are required and are "
                "never guessed"
            )
        return (
            _nonce_int(split_id, "split_id", 0, _SPLIT_MAX),
            _nonce_int(index, "index", 0, _INDEX_MAX),
        )
    if split_id is not None or index is not None:
        raise MetadataError(
            f"scheme {spec.scheme!r} has no per-image nonce; "
            "split_id and index are not accepted for it"
        )
    return None, None


def _metadata(spec: Any, image: np.ndarray, key: bytes, transient_steps: int) -> dict[str, Any]:
    """Metadata needed to decrypt, minus anything secret.

    Deliberately absent: the key, and the full SHA-256 ``key_hash`` that the
    core ``v1``/``v2`` ``encrypt`` puts in its own metadata dict.
    """
    return {
        "facade_version": _adapters.FACADE_VERSION,
        "scheme": spec.scheme,
        "scheme_family": spec.family,
        "shape": tuple(int(dim) for dim in image.shape),
        "dtype": str(image.dtype),
        "transient_steps": transient_steps,
        "deterministic": bool(spec.deterministic),
        "requires_nonce": bool(spec.requires_nonce),
        "key_fingerprint": key_fingerprint(key),
        "algorithm": dict(spec.algorithm),
    }


def _absorb(metadata: dict[str, Any], core_meta: Any) -> None:
    """Let the adapter state facts the facade cannot know (warm-up, nonce ids)."""
    if not isinstance(core_meta, Mapping):
        return
    for name in _ADAPTER_METADATA_KEYS:
        if name in core_meta:
            metadata[name] = core_meta[name]


def encrypt_image(
    image: np.ndarray,
    key: str | bytes,
    scheme: str = DEFAULT_SCHEME,
    transient_steps: int = DEFAULT_TRANSIENT_STEPS,
    *,
    split_id: int | None = None,
    index: int | None = None,
) -> CipherText:
    """Encrypt one image with the named scheme.

    Parameters
    ----------
    image : uint8 array. ``v1``/``v2``/``block<N>`` take HxW or HxWx3;
        ``cv_chaos_v3`` takes exactly 96x96x3 and is never resized.
    key : str or bytes, non-empty.
    scheme : explicit identifier.
    transient_steps : chaotic warm-up steps for the ``v1``/``v2``/``block``
        ciphers, passed through unchanged. ``cv_chaos_v3`` uses its own pinned
        warm-up, which its metadata reports.
    split_id, index : required by a per-image-nonce scheme, rejected otherwise.

    Returns
    -------
    CipherText, holding the same array type, shape and dtype that the
    underlying implementation produced.
    """
    spec = get_scheme(scheme)
    if spec.adapter is None:
        # Defensive: an unavailable scheme cannot reach here through get_scheme.
        raise MetadataError(f"scheme {scheme!r} has no adapter")
    steps = _transient(transient_steps)
    spec.input_spec.validate(image)
    key_raw = _key_bytes(key)
    split, idx = _nonce_args(spec, split_id, index)

    if spec.requires_nonce:
        cipher, core_meta = spec.adapter.encrypt(
            image, key_raw, steps, split_id=split, index=idx
        )
    else:
        cipher, core_meta = spec.adapter.encrypt(image, key_raw, steps)
    if not isinstance(cipher, np.ndarray) or cipher.dtype != np.uint8:
        raise MetadataError(
            f"scheme {scheme!r} returned {type(cipher).__name__}/{getattr(cipher, 'dtype', None)}"
        )
    if cipher.shape != image.shape:
        raise MetadataError(
            f"scheme {scheme!r} returned shape {cipher.shape} for input {image.shape}"
        )
    metadata = _metadata(spec, image, key_raw, steps)
    _absorb(metadata, core_meta)
    return CipherText(
        array=cipher,
        scheme=spec.scheme,
        shape=tuple(int(dim) for dim in cipher.shape),
        metadata=metadata,
    )


def _resolve_nonce(
    cipher: CipherText | np.ndarray, spec: Any, split_id: int | None, index: int | None
) -> tuple[int, int]:
    """Take the nonce identifiers from the caller, else from the ciphertext."""
    carried = cipher.metadata if isinstance(cipher, CipherText) else {}
    split = split_id if split_id is not None else carried.get("split_id")
    idx = index if index is not None else carried.get("index")
    if split is None or idx is None:
        raise MetadataError(
            f"scheme {spec.scheme!r} needs split_id and index to decrypt; pass them, "
            "or decrypt a CipherText that carries them"
        )
    return (
        _nonce_int(split, "split_id", 0, _SPLIT_MAX),
        _nonce_int(idx, "index", 0, _INDEX_MAX),
    )


def decrypt_image(
    cipher: CipherText | np.ndarray,
    key: str | bytes,
    scheme: str | None = None,
    transient_steps: int | None = None,
    *,
    split_id: int | None = None,
    index: int | None = None,
) -> np.ndarray:
    """Decrypt a :class:`CipherText`, or a raw array with an explicit scheme.

    A raw array without ``scheme`` is rejected: guessing the scheme would risk
    decrypting with the wrong algorithm. A per-image-nonce scheme also needs
    ``split_id`` and ``index``, taken from the ciphertext metadata when absent.
    """
    if isinstance(cipher, CipherText):
        array = cipher.array
        carried = cipher.scheme
        if scheme is not None and scheme != carried:
            raise MetadataError(
                f"scheme {scheme!r} contradicts the ciphertext scheme {carried!r}"
            )
        resolved_scheme = carried
        expected_shape = cipher.shape
        if transient_steps is None:
            transient_steps = cipher.metadata.get("transient_steps", DEFAULT_TRANSIENT_STEPS)
    elif isinstance(cipher, np.ndarray):
        if scheme is None:
            raise MetadataError(
                "decrypting a raw array needs an explicit scheme; wrap the array in "
                "CipherText or pass scheme='v1'/'v2'/'block<N>'/'cv_chaos_v3'"
            )
        array = cipher
        resolved_scheme = scheme
        expected_shape = tuple(int(dim) for dim in cipher.shape)
    else:
        raise MetadataError(
            f"cipher must be a CipherText or numpy array; got {type(cipher).__name__}"
        )

    spec = get_scheme(resolved_scheme)
    if spec.adapter is None:
        raise MetadataError(f"scheme {resolved_scheme!r} has no adapter")
    steps = _transient(DEFAULT_TRANSIENT_STEPS if transient_steps is None else transient_steps)
    spec.input_spec.validate(array, name="cipher")
    if tuple(int(dim) for dim in array.shape) != tuple(expected_shape):
        raise MetadataError(
            f"ciphertext shape {array.shape} does not match metadata {expected_shape}"
        )
    key_raw = _key_bytes(key)

    if spec.requires_nonce:
        split, idx = _resolve_nonce(cipher, spec, split_id, index)
        restored = spec.adapter.decrypt(array, key_raw, steps, split_id=split, index=idx)
    else:
        if split_id is not None or index is not None:
            raise MetadataError(
                f"scheme {spec.scheme!r} has no per-image nonce; "
                "split_id and index are not accepted for it"
            )
        restored = spec.adapter.decrypt(array, key_raw, steps)
    if not isinstance(restored, np.ndarray):
        raise MetadataError(
            f"scheme {resolved_scheme!r} returned {type(restored).__name__}"
        )
    if tuple(int(dim) for dim in restored.shape) != tuple(expected_shape):
        raise MetadataError(
            f"scheme {resolved_scheme!r} restored shape {restored.shape}, "
            f"expected {expected_shape}"
        )
    return restored


def roundtrip_ok(
    image: np.ndarray,
    key: str | bytes,
    scheme: str = DEFAULT_SCHEME,
    transient_steps: int = 50,
) -> bool:
    """Encrypt then decrypt with the same scheme and compare exactly.

    Only works for schemes that do not need a nonce; ``cv_chaos_v3`` raises
    ``MetadataError`` here and must be round-tripped with
    :func:`encrypt_image` and :func:`decrypt_image`.
    """
    cipher = encrypt_image(image, key, scheme=scheme, transient_steps=transient_steps)
    restored = decrypt_image(cipher, key)
    return bool(np.array_equal(image, restored))
