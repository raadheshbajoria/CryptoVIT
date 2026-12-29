"""Phase 3, Stage S1 -- key schedule for ``cv_chaos_v3``.

Normative source: ``experiments/cryptovit_phase3_20261115/PHASE3_FINAL_IMPLEMENTATION_PLAN.md``
section 4.3 (key-fixed streams), 4.6 (nonce and patch permutation) and 5 (key
management). This module owns:

* ``derive_root``   -- the canonical ``K0`` derivation (plan section 4.3).
* ``derive_nonce``  -- the deterministic per-image nonce (plan section 4.6).
* the fifteen key-fixed chaotic streams of one key (plan section 4.3);
* ``fisher_yates``  -- descending, rejection-sampled, unbounded word supply;
* ``build_dna_table`` -- the precomputed per-position DNA bijection.

Key-fixed streams are computed once per key and cached (plan section 4.3: "once
per key, cached"). Nothing here is a security mechanism: this is a research
prototype and ``cv_chaos_v3`` makes no confidentiality, semantic-security or
privacy claim (plan sections 4.8 and 4.9).

Ambiguity resolved here (reported to the orchestrator, plan section 4.3):
``S[c]["perm"]`` is 256 bytes = 64 ``uint32`` words, but a 256-element
Fisher-Yates needs 255 draws. The word supply is therefore *extended
deterministically along the same orbit* rather than truncated, reused or
cycled: ``uint32_source`` keeps integrating the orbit and packing consecutive
four-byte groups. The first 64 words are exactly ``uint32_le(S[c]["perm"])`` as
the plan specifies; later words continue that orbit. This follows the
unbounded-resupply principle the plan states for the nonce shuffle in section
4.6 ("the generator is nevertheless unbounded -- it requests k = 6, 7, ...
if ever needed").
"""

from __future__ import annotations

import hashlib
import hmac
from typing import Iterable, Iterator

import numpy as np

from cryptovit.crypto.chaos_v3 import dna as dna_ops
from cryptovit.crypto.chaos_v3 import generator as hc

# ---------------------------------------------------------------------------
# Constants (plan sections 4.3, 4.6, 5)
# ---------------------------------------------------------------------------

K0_PREFIX = b"CryptoViT/v3/root"
NONCE_PREFIX = b"CryptoViT/v3/nonce"
PATCH_PREFIX = b"CryptoViT/v3/patch"

CHANNELS: tuple[int, ...] = (0, 1, 2)
ROLES: tuple[str, ...] = ("perm", "rule", "dnakey", "ks_row", "ks_col")
STREAM_SAMPLES = 256      # bytes per (channel, role), plan section 4.3
PERM_SIZE = 256           # permutation domain of P_c
PATCH_COUNT = 36          # permutation domain of the patch shuffle
NONCE_BYTES = 16          # plan section 4.6: HMAC output truncated to 16 bytes
PATCH_BLOCK_WORDS = 8     # one SHA-256 block yields 8 uint32 words

U32_MAX = 1 << 32
U64_MAX = 1 << 64


# ---------------------------------------------------------------------------
# Reused primitives -- single implementation lives in S0
# ---------------------------------------------------------------------------

def map_ic(root_key: bytes, role: str, channel: int) -> np.ndarray:
    """Initial state of one orbit (plan section 3.3).

    Delegates to the S0 generator so there is exactly one implementation of the
    mapping; S1 owns the *key schedule*, not the chaotic system.
    """
    return hc.map_ic(root_key, role, channel)


def sample_to_byte(value: float) -> int:
    """Pinned byte extraction rule (plan section 3.6). Delegates to S0."""
    return hc.sample_to_byte(value)


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def _require_key_bytes(root_key: bytes) -> bytes:
    if not isinstance(root_key, (bytes, bytearray)):
        raise TypeError(f"root_key must be bytes, got {type(root_key).__name__}")
    raw = bytes(root_key)
    if len(raw) == 0:
        raise ValueError("root_key must not be empty")
    return raw


def _require_int(value: object, name: str, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    number = int(value)
    if not low <= number <= high:
        raise ValueError(f"{name} must be in [{low}, {high}], got {number}")
    return number


# ---------------------------------------------------------------------------
# Canonical root key (plan section 4.3, section 5.2 rule 6)
# ---------------------------------------------------------------------------

def derive_root(key: str | bytes) -> bytes:
    """``K0 = SHA-256(b"CryptoViT/v3/root" || utf8(key))``.

    This is the canonical implementation. ``scripts/verify_generator.py``
    delegates to it so the S0 harness and S1 share one derivation, and the S0
    known-answer test remains pinned to an independent hex constant.

    Empty, whitespace-only, and non-``str``/``bytes`` keys are rejected before
    any hashing (plan section 5.2 rule 6).
    """
    if isinstance(key, str):
        if not key.strip():
            raise ValueError("key must not be empty or whitespace-only")
        raw = key.encode("utf-8")
    elif isinstance(key, (bytes, bytearray)):
        raw = bytes(key)
        if not raw.strip():
            raise ValueError("key must not be empty or whitespace-only")
    else:
        raise TypeError(f"key must be str or bytes, got {type(key).__name__}")
    return hashlib.sha256(K0_PREFIX + raw).digest()


def derive_nonce(root_key: bytes, split_id: int, index: int) -> bytes:
    """Per-image nonce (plan section 4.6).

    ``N_i = HMAC-SHA256(K0, "CryptoViT/v3/nonce" || byte(split_id) ||
    uint64be(i))[:16]``

    Deterministic, not fresh randomness (plan section 4.6.2): identical
    ``(key, split, index)`` reproduces the same nonce and ciphertext.
    """
    k0 = _require_key_bytes(root_key)
    split = _require_int(split_id, "split_id", 0, 255)
    # Full uint64 range is valid: 0 .. 2**64 - 1 inclusive.
    sample = _require_int(index, "index", 0, U64_MAX - 1)
    message = NONCE_PREFIX + bytes([split]) + sample.to_bytes(8, "big")
    return hmac.new(k0, message, hashlib.sha256).digest()[:NONCE_BYTES]


# ---------------------------------------------------------------------------
# uint32 word supplies
# ---------------------------------------------------------------------------

def pack_uint32_le(raw: np.ndarray) -> np.ndarray:
    """Pack bytes as little-endian uint32 words (plan section 4.3)."""
    if not isinstance(raw, np.ndarray) or raw.dtype != np.uint8:
        raise TypeError("raw must be a uint8 numpy array")
    if raw.size % 4:
        raise ValueError("raw length must be a multiple of 4")
    if raw.size == 0:
        return np.empty(0, dtype=np.uint32)
    road = raw.astype(np.uint32)
    return (
        road[0::4]
        | (road[1::4] << np.uint32(8))
        | (road[2::4] << np.uint32(16))
        | (road[3::4] << np.uint32(24))
    ).astype(np.uint32)


def uint32_source(
    ic: np.ndarray,
    block_words: int = 64,
    h: float = hc.H,
    transient: int = hc.TRANSIENT,
) -> Iterator[int]:
    """Deterministic, unbounded supply of uint32 words from one orbit.

    The first block is exactly ``uint32_le`` of the orbit's first
    ``4 * block_words`` extracted bytes, i.e. identical to
    ``uint32_stream(ic, block_words)``. Subsequent blocks continue the same
    trajectory from where the previous block ended, so the supply never
    repeats, truncates or cycles. The transient is applied once, before the
    first block, as in plan section 4.3.
    """
    if block_words < 1:
        raise ValueError("block_words must be positive")
    state = np.asarray(ic, dtype=np.float64).copy()
    first = True
    while True:
        states = hc.integrate_states(
            state, 4 * block_words, h=h, transient=transient if first else 0
        )
        first = False
        state = states[-1]
        raw = np.array([sample_to_byte(v) for v in states[:, 0]], dtype=np.uint8)
        for word in pack_uint32_le(raw):
            yield int(word)


def patch_word_source(root_key: bytes, nonce: bytes) -> Iterator[int]:
    """Unbounded patch-shuffle word supply (plan section 4.6).

    ``words(k) = HMAC-SHA256(K0, "CryptoViT/v3/patch" || uint64be(k) || N_i)``
    gives eight big-endian uint32 words per block; ``k`` increments as needed.
    """
    k0 = _require_key_bytes(root_key)
    if not isinstance(nonce, (bytes, bytearray)) or len(bytes(nonce)) != NONCE_BYTES:
        raise ValueError(f"nonce must be {NONCE_BYTES} bytes")
    block = bytes(nonce)
    k = 0
    while True:
        digest = hmac.new(k0, PATCH_PREFIX + k.to_bytes(8, "big") + block, hashlib.sha256).digest()
        for i in range(PATCH_BLOCK_WORDS):
            yield int.from_bytes(digest[4 * i : 4 * i + 4], "big")
        k += 1


# ---------------------------------------------------------------------------
# Fisher-Yates (plan sections 4.3 and 4.6)
# ---------------------------------------------------------------------------

def fisher_yates(n: int, words: Iterable[int]) -> np.ndarray:
    """Descending Fisher-Yates with rejection sampling.

    ``for i = n-1 .. 1: m = i+1; limit = 2**32 - (2**32 mod m);
    repeat w = next_word() until w < limit; j = w mod m; swap(a[i], a[j])``

    ``words`` may be any iterable or generator. Supply exhaustion raises
    ``ValueError`` rather than silently truncating, reusing or cycling values;
    callers that need more draws must pass an unbounded source
    (``uint32_source`` or ``patch_word_source``).

    The result is a permutation of ``range(n)``: ``out[j] = in[Q[j]]``
    (plan section 4.6 semantics).
    """
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)):
        raise TypeError(f"n must be an integer, got {type(n).__name__}")
    n = int(n)
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")

    source = iter(words)
    permutation = np.arange(n, dtype=np.int64)
    for i in range(n - 1, 0, -1):
        m = i + 1
        limit = U32_MAX - (U32_MAX % m)
        while True:
            try:
                word = next(source)
            except StopIteration:
                raise ValueError(
                    f"word supply exhausted: Fisher-Yates on n={n} needs more than "
                    f"{n - 1} accepted draws from an unbounded source"
                ) from None
            if isinstance(word, bool) or not isinstance(word, (int, np.integer)):
                raise TypeError(f"words must be integers, got {type(word).__name__}")
            word = int(word)
            if not 0 <= word < U32_MAX:
                raise ValueError(f"word out of uint32 range: {word}")
            if word < limit:
                break
        j = word % m
        permutation[i], permutation[j] = permutation[j], permutation[i]
    return permutation


def derive_patch_permutation(
    root_key: bytes,
    split_id: int,
    index: int,
    n: int = PATCH_COUNT,
) -> np.ndarray:
    """``Q_i``: the per-image patch permutation (plan section 4.6).

    35 draws for 36 positions, from a nonce-keyed HMAC word supply that extends
    to further blocks if rejection ever consumes one.
    """
    nonce = derive_nonce(root_key, split_id, index)
    return fisher_yates(n, patch_word_source(root_key, nonce))


# ---------------------------------------------------------------------------
# Key-fixed streams (plan section 4.3)
# ---------------------------------------------------------------------------

def derive_streams(root_key: bytes) -> dict[int, dict[str, np.ndarray]]:
    """The fifteen raw key-fixed streams: ``S[c][role]``, 256 bytes each.

    These are the raw 0-255 orbit bytes. ``RULE_c`` is ``S[c]["rule"] % 8`` and
    is applied in :func:`key_material`, so this function stays a thin wrapper
    around the plan's orbit loop.

    Per key: 15 orbits x (2000 + 256) ~= 33,840 RK4 steps.
    """
    k0 = _require_key_bytes(root_key)
    streams: dict[int, dict[str, np.ndarray]] = {}
    for channel in CHANNELS:
        per_role: dict[str, np.ndarray] = {}
        for role in ROLES:
            ic = map_ic(k0, role, channel)
            stream = hc.byte_stream(ic, STREAM_SAMPLES)
            # Raw cached streams are shared through the cache and through
            # StreamKey; freeze them so a caller cannot corrupt key material.
            stream.flags.writeable = False
            per_role[role] = stream
        streams[channel] = per_role
    return streams


def derive_permutation(root_key: bytes, channel: int) -> np.ndarray:
    """``P_c``: the key-fixed permutation of 0..255 for one channel."""
    k0 = _require_key_bytes(root_key)
    chan = _require_int(channel, "channel", 0, len(CHANNELS) - 1)
    ic = map_ic(k0, "perm", chan)
    return fisher_yates(PERM_SIZE, uint32_source(ic))


def build_dna_table(rule: np.ndarray, dnakey: np.ndarray) -> np.ndarray:
    """Per-position DNA substitution table ``TAB[b, u]``, shape (256, 256).

    ``TAB_c[b, u] = decode(dna_xor(encode(b, RULE[u]),
    encode(DNAKEY[u], (RULE[u] + 4) % 8)), RULE[u])``

    Each column is a bijection and the whole position map is an involution
    (encryption and decryption both use it). The reference
    ``encode -> dna_xor -> decode`` path is kept in the test suite, which
    asserts byte-for-byte equality with this table.
    """
    rule_arr = np.asarray(rule)
    key_arr = np.asarray(dnakey)
    if rule_arr.dtype != np.uint8 or rule_arr.shape != (STREAM_SAMPLES,):
        raise ValueError(f"rule must be a uint8 array of shape ({STREAM_SAMPLES},)")
    if key_arr.dtype != np.uint8 or key_arr.shape != (STREAM_SAMPLES,):
        raise ValueError(f"dnakey must be a uint8 array of shape ({STREAM_SAMPLES},)")
    if np.any(rule_arr > 7):
        raise ValueError("DNA rule values must be in [0, 7]")

    complementary = (rule_arr.astype(np.uint16) + 4).astype(np.uint8) % 8
    key_bases = dna_ops.encode(key_arr, complementary)

    table = np.empty((256, STREAM_SAMPLES), dtype=np.uint8)
    buffer = np.empty(STREAM_SAMPLES, dtype=np.uint8)
    for value in range(256):
        buffer.fill(value)
        encoded = dna_ops.encode(buffer, rule_arr)
        table[value] = dna_ops.decode(dna_ops.dna_xor(encoded, key_bases), rule_arr)
    return table


# ---------------------------------------------------------------------------
# Cached key material (plan section 4.3: "once per key, cached")
# ---------------------------------------------------------------------------

_STREAM_CACHE: dict[bytes, dict[str, object]] = {}


def key_material(root_key: bytes, use_cache: bool = True) -> dict[str, object]:
    """Everything the transform needs for one key, computed once and cached.

    Returns a dict with ``streams`` (raw 256-byte streams per channel/role),
    ``perm`` (3, 256), ``rule`` (3, 256), ``dnakey`` (3, 256), ``ks_row``
    (3, 256), ``ks_col`` (3, 256) and ``tab`` (3, 256, 256). Arrays are marked
    read-only: key material is shared, and accidental in-place modification
    would corrupt every later call. Copy explicitly if mutation is needed.
    """
    k0 = _require_key_bytes(root_key)
    if use_cache:
        cached = _STREAM_CACHE.get(k0)
        if cached is not None:
            return cached

    streams = derive_streams(k0)
    material: dict[str, object] = {"streams": streams}
    for name in ("perm", "rule", "dnakey", "ks_row", "ks_col"):
        stacked = np.stack([streams[c][name] for c in CHANNELS]).astype(np.uint8)
        if name == "rule":
            # plan section 4.3: RULE_c = S[c]["rule"] % 8
            stacked = (stacked % 8).astype(np.uint8)
        stacked.flags.writeable = False
        material[name] = stacked

    tables = np.stack(
        [
            build_dna_table(material["rule"][c], material["dnakey"][c])
            for c in CHANNELS
        ]
    ).astype(np.uint8)
    tables.flags.writeable = False
    material["tab"] = tables

    # P_c is derived from the perm orbit's word stream, which extends the same
    # orbit deterministically (see the module docstring).
    perms = np.stack([derive_permutation(k0, c) for c in CHANNELS]).astype(np.int64)
    perms.flags.writeable = False
    material["permutation"] = perms

    if use_cache:
        _STREAM_CACHE[k0] = material
    return material


def clear_cache() -> None:
    """Drop cached key material (tests and long-lived processes)."""
    _STREAM_CACHE.clear()
