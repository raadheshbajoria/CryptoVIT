"""Adapters from the facade to the existing cipher implementations.

Each adapter is a thin pass-through. It adds no step, changes no parameter and
re-implements no algorithm: it calls ``cryptovit.encryption.encrypt.encrypt`` /
``decrypt`` with the scheme argument those functions already accept, or the
ported Phase 3 transform in :mod:`cryptovit.crypto.chaos_v3`.

Nothing here renames or edits an existing module.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from cryptovit.crypto.base import CipherSpec, InputSpec, register_pattern, register_scheme
from cryptovit.encryption.block_scheme import parse_block_scheme
from cryptovit.encryption.encrypt import decrypt as _core_decrypt
from cryptovit.encryption.encrypt import encrypt as _core_encrypt

FACADE_VERSION = "p3"


class CipherAdapter:
    """Minimal adapter interface. Subclasses route, they do not encrypt."""

    scheme: str = ""

    def encrypt(
        self, image: np.ndarray, key: str | bytes, transient_steps: int
    ) -> tuple[np.ndarray, dict]:
        raise NotImplementedError

    def decrypt(self, cipher: np.ndarray, key: str | bytes, transient_steps: int) -> np.ndarray:
        raise NotImplementedError


class NonceCipherAdapter(CipherAdapter):
    """Adapter interface for per-image-nonce schemes.

    ``cv_chaos_v3`` is the only subclass (added in P3). Its ciphertext depends on
    the key *and* on ``(split_id, index)`` through a derived nonce, so both call
    shapes carry those two identifiers and the caller must supply them.
    """

    requires_nonce = True

    def encrypt(
        self,
        image: np.ndarray,
        key: str | bytes,
        transient_steps: int,
        *,
        split_id: int,
        index: int,
    ) -> tuple[np.ndarray, dict]:
        raise NotImplementedError


class CoreSchemeAdapter(CipherAdapter):
    """Pass-through to the existing ``v1`` / ``v2`` implementation."""

    def __init__(self, scheme: str) -> None:
        self.scheme = scheme

    def encrypt(
        self, image: np.ndarray, key: str | bytes, transient_steps: int = 1000
    ) -> tuple[np.ndarray, dict]:
        return _core_encrypt(image, key, transient_steps=transient_steps, scheme=self.scheme)

    def decrypt(
        self, cipher: np.ndarray, key: str | bytes, transient_steps: int = 1000
    ) -> np.ndarray:
        return _core_decrypt(
            cipher, key, meta=None, transient_steps=transient_steps, scheme=self.scheme
        )


class BlockSchemeAdapter(CipherAdapter):
    """Pass-through to the existing ``block<N>`` implementation."""

    def __init__(self, scheme: str) -> None:
        block = parse_block_scheme(scheme)
        if block is None:
            raise ValueError(f"{scheme!r} is not a block scheme identifier")
        self.scheme = scheme
        self.block_size = block

    def encrypt(
        self, image: np.ndarray, key: str | bytes, transient_steps: int = 1000
    ) -> tuple[np.ndarray, dict]:
        return _core_encrypt(image, key, transient_steps=transient_steps, scheme=self.scheme)

    def decrypt(
        self, cipher: np.ndarray, key: str | bytes, transient_steps: int = 1000
    ) -> np.ndarray:
        return _core_decrypt(
            cipher, key, meta=None, transient_steps=transient_steps, scheme=self.scheme
        )


class ChaosV3Adapter(NonceCipherAdapter):
    """Pass-through to the ported Phase 3 ``cv_chaos_v3`` transform (P3).

    The transform owns the whole pipeline: patchify, key permutation, DNA
    substitution, intra-patch diffusion, patch shuffle. This class only forwards
    the key and the nonce identifiers, and reports the transform's own transient
    count (``generator.TRANSIENT``) so metadata cannot claim a warm-up that the
    algorithm does not use. ``transient_steps`` from the facade is not passed on:
    the Phase 3 warm-up is a pinned constant.
    """

    scheme = "cv_chaos_v3"
    requires_nonce = True

    def __init__(self) -> None:
        from cryptovit.crypto.chaos_v3 import generator as _generator
        from cryptovit.crypto.chaos_v3 import transform as _transform

        self._transform = _transform
        self.transient_steps = int(_generator.TRANSIENT)

    def encrypt(
        self,
        image: np.ndarray,
        key: str | bytes,
        transient_steps: int = 0,
        *,
        split_id: int,
        index: int,
    ) -> tuple[np.ndarray, dict]:
        cipher = self._transform.encrypt_image(image, key, split_id, index)
        return cipher, {
            "split_id": int(split_id),
            "index": int(index),
            "transient_steps": self.transient_steps,
        }

    def decrypt(
        self,
        cipher: np.ndarray,
        key: str | bytes,
        transient_steps: int = 0,
        *,
        split_id: int,
        index: int,
    ) -> np.ndarray:
        return self._transform.decrypt_image(cipher, key, split_id, index)


_V1_ALGORITHM: dict[str, Any] = {
    "chaotic_system": "4D hyperchaotic, a=35, b=3, d=28, r=-1",
    "integrator": "RK4, h=0.01, transient 1000 steps",
    "key_derivation": "SHA-256(key + b'perm'); SHA-256(key + b'diff')",
    "permutation": "pixel permutation from argsort of the x orbit, shared by all channels",
    "diffusion": "DNA XOR with per-pixel rule, then chained byte XOR",
    "nonce": "none",
}

_V2_ALGORITHM: dict[str, Any] = {
    **_V1_ALGORITHM,
    "permutation": "one independent permutation per channel",
    "diffusion": "one independent keystream per channel, shared DNA rule sequence",
}

_BLOCK_ALGORITHM: dict[str, Any] = {
    "chaotic_system": "4D hyperchaotic, a=35, b=3, d=28, r=-1",
    "integrator": "RK4, h=0.01, transient 1000 steps",
    "key_derivation": "SHA-256(key + b'block')",
    "permutation": "channel permutation, block shuffle, intra-block pixel shuffle",
    "diffusion": "conditional 255 - x inversion per block (no DNA, no keystream)",
    "nonce": "none",
}

_V3_ALGORITHM: dict[str, Any] = {
    "chaotic_system": "4D hyperchaos, a=10, b=8/3, c=28, d=-1",
    "integrator": "RK4, h=0.005, transient 2000 steps",
    "key_derivation": "SHA-256(b'CryptoViT/v3/root' || key)",
    "nonce": "HMAC-SHA256(K0, nonce || split_id || index)[:16]",
    "geometry": "96x96x3, 36 patches of 16x16x3",
    "pipeline": "patch permutation, DNA substitution, row then column diffusion, patch shuffle",
}


def _register_defaults() -> None:
    rgb = InputSpec(description="HxW or HxWx3 uint8")
    register_scheme(
        CipherSpec(
            scheme="v1",
            family="permute_diffuse",
            description="Original demo cipher: pixel permutation plus DNA/byte diffusion.",
            input_spec=rgb,
            adapter=CoreSchemeAdapter("v1"),
            algorithm=_V1_ALGORITHM,
        )
    )
    register_scheme(
        CipherSpec(
            scheme="v2",
            family="permute_diffuse",
            description="Per-channel variant of v1.",
            input_spec=rgb,
            adapter=CoreSchemeAdapter("v2"),
            algorithm=_V2_ALGORITHM,
        )
    )
    for block in (2, 4, 8):
        _add_block(block)
    register_pattern(r"^block([1-9]\d*)$", _block_factory)
    register_scheme(
        CipherSpec(
            scheme="cv_chaos_v3",
            family="patch_hyperchaos",
            description="Phase 3 research transform, 96x96x3 with a per-image nonce.",
            input_spec=InputSpec(
                description="96x96x3 uint8 only (fixed geometry, never resized)",
                allowed_ndim=(3,),
                channels=3,
                exact_shape=(96, 96, 3),
            ),
            adapter=ChaosV3Adapter(),
            deterministic=True,
            requires_nonce=True,
            available=True,
            algorithm=_V3_ALGORITHM,
        )
    )


def _add_block(block: int) -> CipherSpec:
    spec = CipherSpec(
        scheme=f"block{block}",
        family="block_permute",
        description=f"Block cipher with {block}x{block} tiles, no diffusion stage.",
        input_spec=InputSpec(
            description=f"HxW or HxWx3 uint8, both sides divisible by {block}",
            divisible_by=block,
        ),
        adapter=BlockSchemeAdapter(f"block{block}"),
        algorithm={**_BLOCK_ALGORITHM, "block_size": block},
    )
    return register_scheme(spec)


def _block_factory(name: str) -> CipherSpec:
    block = parse_block_scheme(name)
    if block is None:
        raise ValueError(f"{name!r} is not a block scheme identifier")
    return CipherSpec(
        scheme=name,
        family="block_permute",
        description=f"Block cipher with {block}x{block} tiles, no diffusion stage.",
        input_spec=InputSpec(
            description=f"HxW or HxWx3 uint8, both sides divisible by {block}",
            divisible_by=block,
        ),
        adapter=BlockSchemeAdapter(name),
        algorithm={**_BLOCK_ALGORITHM, "block_size": block},
    )


_register_defaults()
