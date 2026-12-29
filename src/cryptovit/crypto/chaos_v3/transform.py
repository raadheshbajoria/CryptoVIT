"""Phase 3, Stage S1 -- the ``cv_chaos_v3`` transform.

Normative source: ``experiments/cryptovit_phase3_20261115/PHASE3_FINAL_IMPLEMENTATION_PLAN.md``
sections 4.1, 4.2, 4.4, 4.5, 4.6 and 4.7.

Pipeline, in the original order (plan section 4.1)::

    patchify -> per-patch key permutation -> DNA substitution
             -> intra-patch diffusion (row pass, then column pass)
             -> per-image patch shuffle -> ciphertext

and the inverse, written independently in the exact reverse order::

    unshuffle -> col_unpass -> row_unpass -> DNA table (involution) -> P_c^-1

Scope discipline: the production transform operates on 96x96x3 images with a
6x6 grid of 16x16 patches and nothing else. ``row_pass``/``col_pass`` and their
inverses are dimension-generic only so the plan's 2x2 miniature golden vector
(section 4.5) can be reproduced as a fixture; that is a reference fixture, not
an accepted input domain.

``cv_chaos_v3`` is a research transform, not a cryptosystem. Identical plaintext
patches encrypt identically under one key, the patch multiset is preserved, and
there is no authentication, tamper detection, semantic security or
confidentiality guarantee (plan sections 4.8 and 4.9).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from cryptovit.crypto.chaos_v3 import key_schedule as ks

# ---------------------------------------------------------------------------
# Frozen geometry (plan section 4.7)
# ---------------------------------------------------------------------------

IMAGE_SIZE = 96
PATCH_SIZE = 16
PATCH_GRID = 6
PATCH_COUNT = 36
PATCH_BYTES = 256
CHANNELS = 3
SEED = 0xA5         # public chain-initialisation constant, not a secret
BYTE_DOMAIN = 256


# ---------------------------------------------------------------------------
# AES / Rijndael S-box (plan section 4.5)
# ---------------------------------------------------------------------------

def _rotl8(value: int, shift: int) -> int:
    return ((value << shift) | (value >> (8 - shift))) & 0xFF


def _build_sbox() -> np.ndarray:
    """The published AES/Rijndael S-box, derived from its definition.

    ``S(a) = inv(a) ^ rotl(inv(a), 1..4) ^ 0x63`` where ``inv`` is the
    multiplicative inverse in GF(2^8) under the AES polynomial 0x11B. Derived
    rather than transcribed so every one of the 256 entries is definitionally
    the published value; the plan's spot checks (S[1] = 0x7C, S[2] = 0x77,
    S[3] = 0x7B, S[4] = 0xF2) and the 2x2 golden vector pin the definition.
    """
    exp = [0] * 510
    log = [0] * 256
    x = 1
    for i in range(255):
        exp[i] = x
        log[x] = i
        x ^= (x << 1) ^ (0x1B if x & 0x80 else 0)
        x &= 0xFF
    for i in range(255, 510):
        exp[i] = exp[i - 255]

    inverse = [0] * 256
    for a in range(1, 256):
        inverse[a] = exp[(255 - log[a]) % 255]

    table = []
    for a in range(256):
        s = inverse[a]
        s ^= _rotl8(s, 1) ^ _rotl8(s, 2) ^ _rotl8(s, 3) ^ _rotl8(s, 4) ^ 0x63
        table.append(s)
    return np.array(table, dtype=np.uint8)


SBOX = _build_sbox()
SINV = np.zeros(256, dtype=np.uint8)
SINV[SBOX] = np.arange(256, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Patch convention (plan section 4.7)
# ---------------------------------------------------------------------------

def _require_uint8(array: Any, name: str, shape: tuple[int, ...]) -> np.ndarray:
    if not isinstance(array, np.ndarray):
        raise TypeError(f"{name} must be a numpy array, got {type(array).__name__}")
    if array.dtype != np.uint8:
        raise TypeError(f"{name} must be uint8, got {array.dtype}")
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {array.shape}")
    return array


def patchify(image: np.ndarray) -> np.ndarray:
    """``(96,96,3) -> (36,256,3)``; patch ``p = 6*r_b + c_b``, byte ``u = 16r + q``."""
    _require_uint8(image, "image", (IMAGE_SIZE, IMAGE_SIZE, CHANNELS))
    return (
        image.reshape(PATCH_GRID, PATCH_SIZE, PATCH_GRID, PATCH_SIZE, CHANNELS)
        .transpose(0, 2, 1, 3, 4)
        .reshape(PATCH_COUNT, PATCH_BYTES, CHANNELS)
    )


def unpatchify(patches: np.ndarray) -> np.ndarray:
    """``(36,256,3) -> (96,96,3)``; the exact inverse of :func:`patchify`.

    The reshape yields axes ``(r_b, c_b, r, q, channel)``; the image needs
    ``(r_b, r, c_b, q, channel)``, which is ``transpose(0, 2, 1, 3, 4)`` -- the
    same axis permutation as :func:`patchify` and therefore its own inverse.
    Plan section 4.7 prints ``transpose(0, 1, 3, 2, 4, 5)``, which has six axes
    for a five-dimensional array; that is a typographical error in the plan, and
    the round trip plus gate E-Pb pin the form implemented here.
    """
    _require_uint8(patches, "patches", (PATCH_COUNT, PATCH_BYTES, CHANNELS))
    return (
        patches.reshape(PATCH_GRID, PATCH_GRID, PATCH_SIZE, PATCH_SIZE, CHANNELS)
        .transpose(0, 2, 1, 3, 4)
        .reshape(IMAGE_SIZE, IMAGE_SIZE, CHANNELS)
    )


# ---------------------------------------------------------------------------
# Intra-patch diffusion (plan section 4.5)
# ---------------------------------------------------------------------------

def _require_matrix(matrix: np.ndarray, stream: np.ndarray, name: str) -> None:
    if not isinstance(matrix, np.ndarray) or matrix.dtype != np.uint8:
        raise TypeError(f"{name} must be a uint8 numpy array")
    if matrix.ndim < 2:
        raise ValueError(f"{name} must have at least two dimensions")
    if not isinstance(stream, np.ndarray) or stream.dtype != np.uint8:
        raise TypeError("stream must be a uint8 numpy array")
    if stream.shape != matrix.shape[-2:]:
        raise ValueError(f"stream must have shape {matrix.shape[-2:]}, got {stream.shape}")


def row_pass(matrix: np.ndarray, stream: np.ndarray, sbox: np.ndarray = SBOX, seed: int = SEED) -> np.ndarray:
    """Chains left->right inside each row (plan section 4.5).

    ``B[r][q] = S[A[r][q]] ^ KR[r][q] ^ prev ^ (prev >> 3)``, ``prev = 0xA5`` at
    the start of every row. Vectorised over any leading batch dimensions; the
    chain runs along ``q``.
    """
    _require_matrix(matrix, stream, "matrix")
    out = np.empty_like(matrix)
    prev = np.full(matrix.shape[:-1], seed, dtype=np.uint8)
    for q in range(matrix.shape[-1]):
        prev = sbox[matrix[..., q]] ^ stream[..., q] ^ prev ^ (prev >> 3)
        out[..., q] = prev
    return out


def col_pass(matrix: np.ndarray, stream: np.ndarray, sbox: np.ndarray = SBOX, seed: int = SEED) -> np.ndarray:
    """Chains top->bottom inside each column (plan section 4.5).

    ``D[r][q] = S[B[r][q]] ^ KC[r][q] ^ prev ^ (prev >> 3)``, ``prev = 0xA5`` at
    the start of every column.
    """
    _require_matrix(matrix, stream, "matrix")
    out = np.empty_like(matrix)
    prev = np.full(matrix.shape[:-2] + (matrix.shape[-1],), seed, dtype=np.uint8)
    for r in range(matrix.shape[-2]):
        prev = sbox[matrix[..., r, :]] ^ stream[..., r, :] ^ prev ^ (prev >> 3)
        out[..., r, :] = prev
    return out


def col_unpass(matrix: np.ndarray, stream: np.ndarray, sinv: np.ndarray = SINV, seed: int = SEED) -> np.ndarray:
    """Inverse of :func:`col_pass`; ``prev`` is the ciphertext-side value.

    Scans in the forward direction: ``prev`` is always the previous *output*
    cell of the same column, which is already known.
    """
    _require_matrix(matrix, stream, "matrix")
    out = np.empty_like(matrix)
    prev = np.full(matrix.shape[:-2] + (matrix.shape[-1],), seed, dtype=np.uint8)
    for r in range(matrix.shape[-2]):
        out[..., r, :] = sinv[matrix[..., r, :] ^ stream[..., r, :] ^ prev ^ (prev >> 3)]
        prev = matrix[..., r, :]
    return out


def row_unpass(matrix: np.ndarray, stream: np.ndarray, sinv: np.ndarray = SINV, seed: int = SEED) -> np.ndarray:
    """Inverse of :func:`row_pass`; ``prev`` is the ciphertext-side value."""
    _require_matrix(matrix, stream, "matrix")
    out = np.empty_like(matrix)
    prev = np.full(matrix.shape[:-1], seed, dtype=np.uint8)
    for q in range(matrix.shape[-1]):
        out[..., q] = sinv[matrix[..., q] ^ stream[..., q] ^ prev ^ (prev >> 3)]
        prev = matrix[..., q]
    return out


# ---------------------------------------------------------------------------
# Per-image patch shuffle (plan section 4.6)
# ---------------------------------------------------------------------------

def shuffle(patches: np.ndarray, permutation: np.ndarray) -> np.ndarray:
    """``out[j] = in[Q[j]]`` (plan section 4.6 semantics)."""
    _require_q(permutation, patches.shape[0])
    return patches[permutation]


def unshuffle(patches: np.ndarray, permutation: np.ndarray) -> np.ndarray:
    """``in[j] = out[Q^-1[j]]``; the exact inverse of :func:`shuffle`."""
    _require_q(permutation, patches.shape[0])
    return patches[np.argsort(permutation)]


def _require_q(permutation: np.ndarray, expected: int) -> None:
    if not isinstance(permutation, np.ndarray):
        raise TypeError("permutation must be a numpy array")
    if permutation.shape != (expected,):
        raise ValueError(f"permutation must have shape ({expected},), got {permutation.shape}")
    if not np.array_equal(np.sort(permutation), np.arange(expected)):
        raise ValueError("permutation must be a permutation of range(n)")


def invert_permutation(permutation: np.ndarray) -> np.ndarray:
    """``Q^-1`` as an argsort, so ``inverse[Q[j]] = j``."""
    inverse = np.empty_like(permutation)
    inverse[permutation] = np.arange(permutation.size, dtype=permutation.dtype)
    return inverse


# ---------------------------------------------------------------------------
# Key material bundle
# ---------------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class StreamKey:
    """The key-fixed material of one key (plan section 4.3).

    ``permutation`` is ``P_c`` (3, 256) -- the key-fixed permutation of the 256
    byte positions of a patch. ``streams`` keeps the raw 256-byte orbit streams
    (``perm``, ``rule``, ``dnakey``, ``ks_row``, ``ks_col``) per channel.
    """

    key: str
    k0: bytes
    permutation: np.ndarray   # (3, 256) int64, P_c
    rule: np.ndarray          # (3, 256) uint8
    dnakey: np.ndarray        # (3, 256) uint8
    ks_row: np.ndarray        # (3, 256) uint8
    ks_col: np.ndarray        # (3, 256) uint8
    tab: np.ndarray           # (3, 256, 256) uint8, TAB_c[b, u]
    streams: dict[int, dict[str, np.ndarray]]

    @classmethod
    def for_key(cls, key: str | bytes, use_cache: bool = True) -> "StreamKey":
        """Derive (or fetch cached) key material.

        ``use_cache=False`` rebuilds from scratch; results are identical, which
        the test suite asserts.
        """
        k0 = ks.derive_root(key)
        material = ks.key_material(k0, use_cache=use_cache)
        name = key if isinstance(key, str) else bytes(key).decode("latin-1")
        return cls(
            key=name,
            k0=k0,
            permutation=material["permutation"],
            rule=material["rule"],
            dnakey=material["dnakey"],
            ks_row=material["ks_row"],
            ks_col=material["ks_col"],
            tab=material["tab"],
            streams=material["streams"],
        )

    def permutation_inverse(self, channel: int) -> np.ndarray:
        return invert_permutation(self.permutation[channel])


# ---------------------------------------------------------------------------
# Patch-level transform (plan sections 4.2 and 4.5)
# ---------------------------------------------------------------------------

_POSITIONS = np.arange(PATCH_BYTES)


def _substitute(values: np.ndarray, table: np.ndarray) -> np.ndarray:
    """``out[p, u] = table[values[p, u], u]`` -- the per-position bijection."""
    return table[values, _POSITIONS]


def _resolve_permutation(
    stream_key: StreamKey,
    split_id: int | None,
    index: int | None,
    permutation: np.ndarray | None,
) -> np.ndarray:
    if permutation is not None:
        return permutation
    if split_id is None or index is None:
        raise ValueError("split_id and index are required unless permutation is supplied")
    return ks.derive_patch_permutation(stream_key.k0, split_id, index)


def encrypt(
    patches: np.ndarray,
    stream_key: StreamKey,
    *,
    split_id: int | None = None,
    index: int | None = None,
    permutation: np.ndarray | None = None,
) -> np.ndarray:
    """Encrypt one patchified image ``(36, 256, 3)``.

    ``C[Q_i^-1(p), c, u] = D_c[u]( TAB_c[u]( X[p, c, P_c[u]] ) )`` (plan
    section 4.2; D1 convention ``out[j] = in[Q[j]]``, so patch ``p`` is stored
    at ``Q_i^-1(p)``). ``permutation`` overrides the derived ``Q_i`` (used by
    the known-Q gate); otherwise ``split_id`` and ``index`` are required.
    """
    _require_uint8(patches, "patches", (PATCH_COUNT, PATCH_BYTES, CHANNELS))
    q = _resolve_permutation(stream_key, split_id, index, permutation)

    transformed = np.empty_like(patches)
    for c in range(CHANNELS):
        block = patches[:, :, c]                                  # (36, 256)
        gathered = block[:, stream_key.permutation[c]]            # v[u] = X[P_c[u]]
        substituted = _substitute(gathered, stream_key.tab[c])
        grid = substituted.reshape(PATCH_COUNT, PATCH_SIZE, PATCH_SIZE)
        rows = row_pass(grid, stream_key.ks_row[c].reshape(PATCH_SIZE, PATCH_SIZE))
        cols = col_pass(rows, stream_key.ks_col[c].reshape(PATCH_SIZE, PATCH_SIZE))
        transformed[:, :, c] = cols.reshape(PATCH_COUNT, PATCH_BYTES)

    return shuffle(transformed, q)


def decrypt(
    cipher: np.ndarray,
    stream_key: StreamKey,
    *,
    split_id: int | None = None,
    index: int | None = None,
    permutation: np.ndarray | None = None,
) -> np.ndarray:
    """Inverse of :func:`encrypt`, in the exact reverse order (plan section 4.5)."""
    _require_uint8(cipher, "cipher", (PATCH_COUNT, PATCH_BYTES, CHANNELS))
    q = _resolve_permutation(stream_key, split_id, index, permutation)

    restored = unshuffle(cipher, q)
    plain = np.empty_like(cipher)
    for c in range(CHANNELS):
        block = restored[:, :, c].reshape(PATCH_COUNT, PATCH_SIZE, PATCH_SIZE)
        cols = col_unpass(block, stream_key.ks_col[c].reshape(PATCH_SIZE, PATCH_SIZE))
        rows = row_unpass(cols, stream_key.ks_row[c].reshape(PATCH_SIZE, PATCH_SIZE))
        substituted = rows.reshape(PATCH_COUNT, PATCH_BYTES)
        values = _substitute(substituted, stream_key.tab[c])       # involution
        plain[:, :, c] = values[:, stream_key.permutation_inverse(c)]
    return plain


# ---------------------------------------------------------------------------
# Image-level entry points
# ---------------------------------------------------------------------------

def _resolve_bundle(key: str | bytes, stream_key: StreamKey | None) -> StreamKey:
    """Return the bundle for ``key``, rejecting a bundle from another key.

    A caller may pass a cached bundle together with the key it was built from.
    The bundle's canonical root key must equal ``derive_root(key)``; otherwise
    the transform would silently mix key material across keys, which is exactly
    the contamination the dataset job must not allow. The comparison costs one
    SHA-256 (``derive_root``) and no orbit work.
    """
    if stream_key is None:
        return StreamKey.for_key(key)
    if not isinstance(stream_key, StreamKey):
        raise TypeError(
            f"stream_key must be a StreamKey, got {type(stream_key).__name__}"
        )
    if stream_key.k0 != ks.derive_root(key):
        raise ValueError(
            "stream_key bundle does not match the supplied key: "
            f"bundle {stream_key.key!r} vs key {key!r}"
        )
    return stream_key


def encrypt_image(
    image: np.ndarray,
    key: str | bytes,
    split_id: int,
    index: int,
    stream_key: StreamKey | None = None,
) -> np.ndarray:
    """Encrypt one 96x96x3 uint8 image under ``key`` for ``(split_id, index)``."""
    bundle = _resolve_bundle(key, stream_key)
    return unpatchify(encrypt(patchify(image), bundle, split_id=split_id, index=index))


def decrypt_image(
    cipher: np.ndarray,
    key: str | bytes,
    split_id: int,
    index: int,
    stream_key: StreamKey | None = None,
) -> np.ndarray:
    """Decrypt one 96x96x3 uint8 image; only the same ``(split_id, index)`` works."""
    bundle = _resolve_bundle(key, stream_key)
    return unpatchify(decrypt(patchify(cipher), bundle, split_id=split_id, index=index))
