"""Explicit correct-key, wrong-key and unseen-key evaluation conditions (P6-B).

A condition is built only from an actual key and trusted key fingerprints. The
interface cannot take a tensor or a bare embedding and label it as a verified
correct key.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Tuple

from cryptovit.models.key_conditioning import (
    DEFAULT_EMBED_DIM,
    DEFAULT_SCHEME,
    KeyConditioning,
    KeyConditioningError,
    derive_key_conditioning,
    normalize_key_fingerprint,
    normalize_scheme,
    verify_key_conditioning,
)

ROLES = ("correct", "wrong", "unseen")

__all__ = [
    "KeyEvaluationCondition",
    "ROLES",
    "make_key_condition",
    "verify_key_condition",
]


@dataclass(frozen=True)
class KeyEvaluationCondition:
    role: str
    conditioning: KeyConditioning
    ciphertext_key_fingerprint: str
    training_key_fingerprints: Tuple[str, ...]
    seen_in_training: bool

    @property
    def key_fingerprint(self) -> str:
        fp = self.conditioning.key_fingerprint
        return fp if isinstance(fp, str) else fp[0]


def make_key_condition(
    key: str | bytes,
    *,
    ciphertext_key_fingerprint: str,
    training_key_fingerprints: Iterable[str],
    scheme: str = DEFAULT_SCHEME,
    embed_dim: int = DEFAULT_EMBED_DIM,
) -> KeyEvaluationCondition:
    """Classify an actual key against trusted ciphertext and training identities."""
    ciphertext_fp = normalize_key_fingerprint(
        ciphertext_key_fingerprint, "ciphertext_key_fingerprint"
    )
    training = tuple(
        sorted(
            {
                normalize_key_fingerprint(value, "training_key_fingerprint")
                for value in training_key_fingerprints
            }
        )
    )
    if not training:
        raise KeyConditioningError(
            "training_key_fingerprints must contain at least one fingerprint"
        )
    if not isinstance(key, (str, bytes, bytearray)) or isinstance(key, (type(None),)):
        raise TypeError(
            "a key condition needs actual key material (str or bytes); "
            f"got {type(key).__name__}"
        )
    name = normalize_scheme(scheme)
    conditioning = derive_key_conditioning(key, scheme=name, embed_dim=embed_dim)
    actual = conditioning.key_fingerprint
    assert isinstance(actual, str)
    seen = actual in training
    if actual == ciphertext_fp:
        role = "correct"
    elif seen:
        role = "wrong"
    else:
        role = "unseen"
    return KeyEvaluationCondition(
        role=role,
        conditioning=conditioning,
        ciphertext_key_fingerprint=ciphertext_fp,
        training_key_fingerprints=training,
        seen_in_training=seen,
    )


def verify_key_condition(
    condition: KeyEvaluationCondition,
    key: Optional[str | bytes] = None,
) -> KeyEvaluationCondition:
    """Validate a condition; with ``key``, re-derive and bind the identity."""
    if not isinstance(condition, KeyEvaluationCondition):
        raise TypeError(
            f"expected KeyEvaluationCondition; got {type(condition).__name__}"
        )
    if condition.role not in ROLES:
        raise KeyConditioningError(f"unknown key condition role {condition.role!r}")
    if condition.role == "unseen" and condition.seen_in_training:
        raise KeyConditioningError("an unseen-key condition cannot be a training key")
    if condition.role == "correct":
        if condition.key_fingerprint != condition.ciphertext_key_fingerprint:
            raise KeyConditioningError(
                "a correct-key condition must match the ciphertext key fingerprint"
            )
    else:
        if condition.key_fingerprint == condition.ciphertext_key_fingerprint:
            raise KeyConditioningError(
                "a wrong/unseen-key condition equals the ciphertext key fingerprint"
            )
    verify_key_conditioning(
        condition.conditioning,
        key=key,
        expected_fingerprint=None if condition.role != "correct" else condition.ciphertext_key_fingerprint,
        scheme=condition.conditioning.scheme,
        embed_dim=condition.conditioning.embed_dim,
    )
    return condition
