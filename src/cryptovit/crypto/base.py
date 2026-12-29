"""Scheme registry and input contract for the additive cipher facade.

The facade does not implement encryption. This module records which existing
implementations exist, what each accepts, and which are unavailable. Selection
is always explicit: nothing here guesses a scheme.

``cv_chaos_v3`` is registered by the P3 adapter. It has a fixed input geometry
and is never resized.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

import numpy as np

from cryptovit.crypto.errors import (
    SchemeUnavailableError,
    UnknownSchemeError,
    UnsupportedInputError,
)


@dataclass(frozen=True)
class InputSpec:
    """What one scheme accepts as an image array.

    Every implemented scheme takes uint8, HxW or HxWx3, non-empty. A block
    scheme also needs both spatial sides divisible by its block size. A scheme
    with ``exact_shape`` accepts only that one shape and never resizes.
    """

    description: str
    dtype: str = "uint8"
    allowed_ndim: tuple[int, ...] = (2, 3)
    channels: int = 3
    divisible_by: int | None = None
    exact_shape: tuple[int, ...] | None = None

    def validate(self, image: Any, name: str = "image") -> np.ndarray:
        """Return ``image`` unchanged, or raise :class:`UnsupportedInputError`."""
        if not isinstance(image, np.ndarray):
            raise UnsupportedInputError(
                f"{name} must be a numpy array; got {type(image).__name__}."
            )
        if image.dtype != np.uint8:
            raise UnsupportedInputError(f"{name} must be uint8; got {image.dtype}.")
        if image.ndim not in self.allowed_ndim:
            raise UnsupportedInputError(
                f"{name} must be HxW or HxWx3; got shape {image.shape}."
            )
        if image.ndim == 3 and image.shape[2] != self.channels:
            raise UnsupportedInputError(
                f"{name} must have exactly {self.channels} channels; got {image.shape[2]}."
            )
        height, width = image.shape[:2]
        if height < 1 or width < 1:
            raise UnsupportedInputError(f"{name} must not be empty; got shape {image.shape}.")
        if self.divisible_by is not None:
            block = self.divisible_by
            if height % block or width % block:
                raise UnsupportedInputError(
                    f"{name} is {height}x{width}; scheme needs both sides divisible by {block}."
                )
        if self.exact_shape is not None and tuple(int(dim) for dim in image.shape) != self.exact_shape:
            raise UnsupportedInputError(
                f"{name} must have shape {self.exact_shape}; got {image.shape}. "
                "This scheme never resizes the input."
            )
        return image


@dataclass(frozen=True)
class CipherSpec:
    """One registered scheme: identity, adapter, contract, provenance."""

    scheme: str
    family: str
    description: str
    input_spec: InputSpec
    adapter: Any = None
    deterministic: bool = True
    requires_nonce: bool = False
    available: bool = True
    unavailable_reason: str = ""
    algorithm: Mapping[str, Any] = field(default_factory=dict)

    def info(self) -> "SchemeInfo":
        return SchemeInfo(
            scheme=self.scheme,
            family=self.family,
            description=self.description,
            available=self.available,
            deterministic=self.deterministic,
            requires_nonce=self.requires_nonce,
            unavailable_reason=self.unavailable_reason,
            input_spec=self.input_spec,
            algorithm=dict(self.algorithm),
        )


@dataclass(frozen=True)
class SchemeInfo:
    """Public, adapter-free description of one scheme."""

    scheme: str
    family: str
    description: str
    available: bool
    deterministic: bool
    requires_nonce: bool
    unavailable_reason: str
    input_spec: InputSpec
    algorithm: Mapping[str, Any]


_REGISTRY: dict[str, CipherSpec] = {}
_PATTERNS: list[tuple[re.Pattern[str], Callable[[str], CipherSpec]]] = []


def register_scheme(spec: CipherSpec) -> CipherSpec:
    """Register one scheme. A duplicate identifier is a programming error."""
    if not isinstance(spec, CipherSpec):
        raise TypeError(f"spec must be a CipherSpec, got {type(spec).__name__}")
    if spec.scheme in _REGISTRY:
        raise ValueError(f"scheme {spec.scheme!r} is already registered")
    _REGISTRY[spec.scheme] = spec
    return spec


def register_pattern(pattern: str, factory: Callable[[str], CipherSpec]) -> None:
    """Register a scheme family whose identifiers carry a parameter (``block<N>``)."""
    _PATTERNS.append((re.compile(pattern), factory))


def scheme_ids() -> tuple[str, ...]:
    """Every identifier the registry can resolve, in registration order."""
    return tuple(_REGISTRY)


def available_schemes() -> tuple[str, ...]:
    """Identifiers that this build can actually run."""
    return tuple(spec.scheme for spec in _REGISTRY.values() if spec.available)


def get_scheme(name: str) -> CipherSpec:
    """Resolve one identifier. Never substitutes another scheme."""
    if not isinstance(name, str) or not name.strip():
        raise UnknownSchemeError(f"scheme identifier must be a non-empty string; got {name!r}")

    spec = _REGISTRY.get(name)
    if spec is None:
        for pattern, factory in _PATTERNS:
            if pattern.match(name):
                spec = factory(name)
                _REGISTRY[name] = spec
                break
    if spec is None:
        known = ", ".join(scheme_ids()) or "(none)"
        raise UnknownSchemeError(
            f"unknown encryption scheme {name!r}; known schemes: {known}"
        )
    if not spec.available:
        raise SchemeUnavailableError(
            f"scheme {name!r} is registered but not available: {spec.unavailable_reason}"
        )
    return spec


def describe_schemes() -> tuple[SchemeInfo, ...]:
    """All registered schemes, including unavailable ones, for reporting."""
    return tuple(spec.info() for spec in _REGISTRY.values())
