"""Canonical key conditioning for CryptoViT (P6-B).

This module derives the model's key-conditioning input from the actual
encryption key through the established key-schedule roots. It does not change
any cipher and it does not store a raw key.

Scheme rules (VERIFIED against the unified cipher modules):

* ``v1`` / ``v2`` -- ``KeyGenerator`` uses ``SHA-256(key + b"perm")`` and
  ``SHA-256(key + b"diff")`` as its two schedule seeds. The perm seed is the
  canonical root for key identity.
* ``block<N>`` -- ``derive_block_streams`` uses ``SHA-256(key + b"block")``.
* ``cv_chaos_v3`` -- ``key_schedule.derive_root`` is
  ``SHA-256(b"CryptoViT/v3/root" || key)``.

The model embedding is a separate, domain-separated expansion of that root:

    block_i = SHA-256(b"CryptoViT/model/key-conditioning/v1" || 0x00 ||
                      scheme || 0x00 || root || uint32be(i))
    embedding = [b / 127.5 - 1.0 for b in first embed_dim bytes]

It is deterministic across processes and machines, gives ``embed_dim``
independent values instead of repeating one 32-byte digest, and is identical
in training, evaluation and inference.

A ``KeyConditioning`` carries the scheme, the established 16-hex key
fingerprint and the derived embedding. The strict CryptoViT path accepts only
this object, so an arbitrary tensor cannot stand in for an actual key. The
model cannot independently prove that an arbitrary ciphertext was produced by
a key: that identity comes from trusted ciphertext metadata (facade
``key_fingerprint`` or the dataset manifest) and is checked by the caller.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, replace
from typing import Iterable, Optional

import torch

from cryptovit.crypto.chaos_v3.key_schedule import derive_root as _derive_v3_root
from cryptovit.crypto.facade import key_fingerprint as _facade_key_fingerprint
from cryptovit.encryption.block_scheme import parse_block_scheme

KEY_REPRESENTATION_VERSION = "cryptovit-key-conditioning-v1"
KEY_CONDITIONING_DOMAIN = b"CryptoViT/model/key-conditioning/v1"
DEFAULT_SCHEME = "v1"
DEFAULT_EMBED_DIM = 256
_FINGERPRINT_RE = re.compile(r"^[0-9a-f]{16}$")

__all__ = [
    "DEFAULT_EMBED_DIM",
    "DEFAULT_SCHEME",
    "KEY_CONDITIONING_DOMAIN",
    "KEY_REPRESENTATION_VERSION",
    "KeyConditioning",
    "KeyConditioningError",
    "derive_key_conditioning",
    "derive_key_embedding",
    "key_schedule_root",
    "normalize_key_fingerprint",
    "normalize_scheme",
    "validate_conditioning",
    "verify_key_conditioning",
    "merge_conditionings",
    "collate_key_conditioned_batch",
]


class KeyConditioningError(ValueError):
    """A key, key representation or key identity is invalid."""


def _key_bytes(key) -> bytes:
    """Validate a key like the cipher facade and return its bytes.

    The key is never logged and never stored in a conditioning object.
    """
    if key is None:
        raise ValueError("key must not be None")
    if isinstance(key, str):
        if not key.strip():
            raise ValueError("key must not be empty or whitespace-only")
        return key.encode("utf-8")
    if isinstance(key, (bytes, bytearray)):
        raw = bytes(key)
        if not raw.strip():
            raise ValueError("key must not be empty or whitespace-only")
        return raw
    raise TypeError(f"key must be str or bytes; got {type(key).__name__}")


def normalize_scheme(scheme) -> str:
    """Return a registered scheme identifier or raise."""
    if not isinstance(scheme, str) or not scheme.strip():
        raise KeyConditioningError(
            f"scheme must be a non-empty string; got {scheme!r}"
        )
    name = scheme.strip()
    if name in ("v1", "v2", "cv_chaos_v3"):
        return name
    if parse_block_scheme(name) is not None:
        return name
    raise KeyConditioningError(
        f"unknown encryption scheme {scheme!r} for key conditioning; "
        "choose v1, v2, block<N> or cv_chaos_v3"
    )


def normalize_key_fingerprint(value, name: str = "key_fingerprint") -> str:
    """Check the established 16-hex fingerprint format."""
    if not isinstance(value, str) or not _FINGERPRINT_RE.match(value):
        raise KeyConditioningError(
            f"{name} must be 16 lowercase hex characters; got {value!r}"
        )
    return value


def key_schedule_root(key: str | bytes, scheme: str = DEFAULT_SCHEME) -> bytes:
    """Canonical 32-byte schedule root for ``(key, scheme)``.

    Reuses the established cipher root wherever one exists. For ``v1``/``v2``
    the KeyGenerator has two seeds; the perm seed is the canonical identity
    root and the domain-separated model derivation binds the scheme too.
    """
    raw = _key_bytes(key)
    name = normalize_scheme(scheme)
    if name == "cv_chaos_v3":
        return _derive_v3_root(raw)
    if name in ("v1", "v2"):
        return hashlib.sha256(raw + b"perm").digest()
    return hashlib.sha256(raw + b"block").digest()


def derive_key_embedding(
    key: str | bytes,
    scheme: str = DEFAULT_SCHEME,
    embed_dim: int = DEFAULT_EMBED_DIM,
) -> torch.Tensor:
    """Return the deterministic ``(1, embed_dim)`` float32 conditioning tensor."""
    if isinstance(embed_dim, bool) or not isinstance(embed_dim, int) or embed_dim < 1:
        raise ValueError(f"embed_dim must be a positive integer; got {embed_dim!r}")
    name = normalize_scheme(scheme)
    root = key_schedule_root(key, name)
    n_blocks = math.ceil(embed_dim / 32)
    chunks = []
    for counter in range(n_blocks):
        message = (
            KEY_CONDITIONING_DOMAIN
            + b"\x00"
            + name.encode("utf-8")
            + b"\x00"
            + root
            + counter.to_bytes(4, "big")
        )
        chunks.append(hashlib.sha256(message).digest())
    extended = b"".join(chunks)[:embed_dim]
    values = [b / 127.5 - 1.0 for b in extended]
    return torch.tensor(values, dtype=torch.float32).unsqueeze(0)


@dataclass(frozen=True)
class KeyConditioning:
    """Bound key representation passed to the strict CryptoViT path.

    ``embedding`` has shape ``(rows, embed_dim)`` with one row per image (or
    one shared row). ``scheme`` is the cipher scheme identifier and
    ``key_fingerprint`` is the established 16-hex fingerprint: a string when
    one key is shared, or a tuple with one string per row.
    """

    embedding: torch.Tensor
    scheme: str
    key_fingerprint: str | tuple[str, ...]
    embed_dim: int = DEFAULT_EMBED_DIM
    representation_version: str = KEY_REPRESENTATION_VERSION

    def to(self, device: torch.device | str) -> "KeyConditioning":
        target = torch.device(device)
        if self.embedding.device == target:
            return self
        return replace(self, embedding=self.embedding.to(target))

    def fingerprints_for_rows(self, rows: int) -> tuple[str, ...]:
        if isinstance(self.key_fingerprint, str):
            return (self.key_fingerprint,) * rows
        return tuple(self.key_fingerprint)


def validate_conditioning(
    conditioning,
    *,
    embed_dim: int | None = None,
    device: torch.device | str | None = None,
) -> KeyConditioning:
    """Validate the structure of a bound key representation."""
    if not isinstance(conditioning, KeyConditioning):
        raise TypeError(
            "key representation must be a KeyConditioning from "
            f"derive_key_conditioning; got {type(conditioning).__name__}"
        )
    if conditioning.representation_version != KEY_REPRESENTATION_VERSION:
        raise KeyConditioningError(
            "unsupported key representation version "
            f"{conditioning.representation_version!r}; expected "
            f"{KEY_REPRESENTATION_VERSION!r}"
        )
    scheme = normalize_scheme(conditioning.scheme)
    if scheme != conditioning.scheme:
        raise KeyConditioningError("conditioning.scheme is not normalised")
    if isinstance(conditioning.embed_dim, bool) or not isinstance(
        conditioning.embed_dim, int
    ) or conditioning.embed_dim < 1:
        raise KeyConditioningError("conditioning.embed_dim must be a positive integer")
    if not isinstance(conditioning.embedding, torch.Tensor):
        raise TypeError(
            "conditioning.embedding must be a torch.Tensor; got "
            f"{type(conditioning.embedding).__name__}"
        )
    emb = conditioning.embedding
    if emb.dim() != 2:
        raise KeyConditioningError(
            "conditioning.embedding must be 2-D (rows, embed_dim); "
            f"got shape {tuple(emb.shape)}"
        )
    if emb.shape[1] != conditioning.embed_dim:
        raise KeyConditioningError(
            f"conditioning.embedding width {emb.shape[1]} does not match "
            f"embed_dim {conditioning.embed_dim}"
        )
    if emb.shape[0] < 1:
        raise KeyConditioningError("conditioning.embedding has no rows")
    if emb.dtype != torch.float32:
        raise KeyConditioningError(
            f"conditioning.embedding dtype must be torch.float32; got {emb.dtype}"
        )
    if not torch.isfinite(emb).all():
        raise KeyConditioningError("conditioning.embedding contains non-finite values")
    if embed_dim is not None and conditioning.embed_dim != embed_dim:
        raise KeyConditioningError(
            f"conditioning embed_dim {conditioning.embed_dim} does not match "
            f"expected {embed_dim}"
        )
    if device is not None and emb.device != torch.device(device):
        raise KeyConditioningError(
            f"conditioning.embedding is on {emb.device}, expected {torch.device(device)}"
        )

    rows = emb.shape[0]
    fp = conditioning.key_fingerprint
    if isinstance(fp, str):
        normalize_key_fingerprint(fp)
    elif isinstance(fp, tuple):
        if len(fp) != rows:
            raise KeyConditioningError(
                f"conditioning has {len(fp)} fingerprints for {rows} rows"
            )
        for value in fp:
            normalize_key_fingerprint(value)
    else:
        raise KeyConditioningError(
            "conditioning.key_fingerprint must be a string or a tuple of strings"
        )
    return conditioning


def derive_key_conditioning(
    key: str | bytes,
    scheme: str = DEFAULT_SCHEME,
    embed_dim: int = DEFAULT_EMBED_DIM,
    *,
    expected_fingerprint: Optional[str] = None,
) -> KeyConditioning:
    """Derive a bound key representation from an actual encryption key.

    ``expected_fingerprint`` is the trusted ciphertext key fingerprint when the
    caller has one (facade metadata or dataset manifest). A mismatch is an
    error; the key is never logged.
    """
    raw = _key_bytes(key)
    name = normalize_scheme(scheme)
    fingerprint = _facade_key_fingerprint(raw)
    if expected_fingerprint is not None:
        expected = normalize_key_fingerprint(expected_fingerprint, "expected_fingerprint")
        if fingerprint != expected:
            raise KeyConditioningError(
                "key fingerprint does not match the expected ciphertext key "
                f"fingerprint ({fingerprint} != {expected})"
            )
    embedding = derive_key_embedding(raw, name, embed_dim)
    conditioning = KeyConditioning(
        embedding=embedding,
        scheme=name,
        key_fingerprint=fingerprint,
        embed_dim=embed_dim,
    )
    return validate_conditioning(conditioning)


def verify_key_conditioning(
    conditioning,
    *,
    key: Optional[str | bytes] = None,
    expected_fingerprint: Optional[str] = None,
    scheme: Optional[str] = None,
    embed_dim: Optional[int] = None,
    device: Optional[torch.device | str] = None,
) -> KeyConditioning:
    """Validate a bound representation and, when given, bind it to a key.

    With ``key`` supplied, the fingerprint and the embedding are recomputed
    and must match exactly. Without a key only the structure and the recorded
    identity are checked.
    """
    obj = validate_conditioning(conditioning, embed_dim=embed_dim, device=device)
    if scheme is not None and obj.scheme != normalize_scheme(scheme):
        raise KeyConditioningError(
            f"conditioning scheme {obj.scheme!r} does not match expected {scheme!r}"
        )
    if isinstance(obj.key_fingerprint, tuple):
        unique = set(obj.key_fingerprint)
        if len(unique) != 1:
            raise KeyConditioningError(
                "verify_key_conditioning with one key needs a single fingerprint"
            )
        recorded = obj.key_fingerprint[0]
    else:
        recorded = obj.key_fingerprint
    if expected_fingerprint is not None:
        expected = normalize_key_fingerprint(expected_fingerprint, "expected_fingerprint")
        if recorded != expected:
            raise KeyConditioningError(
                "conditioning fingerprint does not match the expected ciphertext "
                f"key fingerprint ({recorded} != {expected})"
            )
    if key is not None:
        derived = derive_key_conditioning(
            key,
            scheme=obj.scheme,
            embed_dim=obj.embed_dim,
            expected_fingerprint=recorded,
        )
        if derived.embedding.shape != obj.embedding.shape:
            raise KeyConditioningError(
                "conditioning embedding shape does not match the key derivation"
            )
        if not torch.equal(derived.embedding.cpu(), obj.embedding.detach().cpu()):
            raise KeyConditioningError(
                "conditioning embedding does not match the supplied encryption key"
            )
    return obj


def collate_key_conditioned_batch(batch):
    """DataLoader collate for two- or three-element keyed batches.

    A three-element item's key must be a KeyConditioning from the canonical
    derivation. Legacy raw tensors are still collated for the legacy optional
    contract; the strict model rejects them later.
    """
    from torch.utils.data._utils.collate import default_collate

    if not batch:
        raise ValueError("cannot collate an empty batch")
    lengths = {len(item) for item in batch}
    if lengths not in ({2}, {3}):
        raise ValueError(f"Expected 2- or 3-element dataset items; got lengths {sorted(lengths)}")
    transposed = list(zip(*batch))
    images = default_collate(transposed[0])
    labels = default_collate(transposed[1])
    if len(batch[0]) == 2:
        return images, labels
    key_items = transposed[2]
    if all(isinstance(item, KeyConditioning) for item in key_items):
        return images, labels, merge_conditionings(key_items)
    if all(isinstance(item, torch.Tensor) for item in key_items):
        return images, labels, default_collate(key_items)
    raise TypeError(
        "batch keys must all be KeyConditioning objects or all legacy torch.Tensors"
    )


def merge_conditionings(items: Iterable[KeyConditioning]) -> KeyConditioning:
    """Collate per-sample conditionings into one batch representation."""
    keys = list(items)
    if not keys:
        raise KeyConditioningError("cannot merge an empty conditioning batch")
    for item in keys:
        validate_conditioning(item)
    schemes = {item.scheme for item in keys}
    if len(schemes) != 1:
        raise KeyConditioningError(
            f"cannot mix encryption schemes in one batch: {sorted(schemes)}"
        )
    dims = {item.embed_dim for item in keys}
    if len(dims) != 1:
        raise KeyConditioningError(
            f"cannot mix key embedding widths in one batch: {sorted(dims)}"
        )
    versions = {item.representation_version for item in keys}
    if len(versions) != 1:
        raise KeyConditioningError("cannot mix key representation versions in one batch")

    embeddings = []
    fingerprints = []
    for item in keys:
        rows = item.embedding.shape[0]
        embeddings.append(item.embedding)
        fps = item.fingerprints_for_rows(rows)
        if len(fps) != 1 and len(fps) != rows:
            raise KeyConditioningError(
                f"conditioning has {len(fps)} fingerprints for {rows} rows"
            )
        fingerprints.extend(fps[:1] if len(fps) == 1 else fps)
    embedding = torch.cat(embeddings, dim=0)
    share_one = all(
        isinstance(item.key_fingerprint, str) or len(set(item.fingerprints_for_rows(item.embedding.shape[0]))) == 1
        for item in keys
    )
    if share_one and len(set(fingerprints)) == 1:
        fp_out: str | tuple[str, ...] = fingerprints[0]
    else:
        fp_out = tuple(fingerprints)
    return validate_conditioning(
        KeyConditioning(
            embedding=embedding,
            scheme=keys[0].scheme,
            key_fingerprint=fp_out,
            embed_dim=keys[0].embed_dim,
            representation_version=keys[0].representation_version,
        )
    )
