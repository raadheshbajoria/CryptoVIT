"""Stage S1 gates for the ``cv_chaos_v3`` key schedule (plan sections 4.3-4.6, 5).

Covers the canonical root key, the nonce, the fifteen key-fixed streams, the
unbounded uint32 word supply, Fisher-Yates with rejection, the DNA table, and
the permutation-uniformity gate E3.

Gate statistics use the standard chi-square critical values at alpha = 0.05,
hard-coded so the suite needs no statistics dependency (scipy is not a declared
dependency of this project):

* df 23  -> 35.172   (24 equally likely permutations, gate E3 at n = 4)
* df 35  -> 49.802   (36-bucket first-swap distribution, gate E3 at n = 36)
* df 1260 -> 1343.7 (36 x 36 position-occupancy table, gate E3 at n = 36)
"""

from __future__ import annotations

import hashlib
import itertools

import numpy as np
import pytest

from cryptovit.crypto.chaos_v3 import generator as hc
from cryptovit.crypto.chaos_v3 import key_schedule as ks

CHI2_CRIT_DF23 = 35.172
CHI2_CRIT_DF35 = 49.802
CHI2_CRIT_DF1260 = 1343.7

# Preserved from S0: independent known answer for the canonical derivation.
KAT_KEY = "CV-P3-KAT-00"
KAT_K0_HEX = "1a6f6b6188be777c2b27323c25a3edea058743009ed06bc66b9c67df39fbafb2"


# ---------------------------------------------------------------------------
# Canonical root key (plan section 4.3, section 5.2 rule 6)
# ---------------------------------------------------------------------------

def test_derive_root_known_answer():
    """The S0 known-answer test survives the ownership transfer to S1."""
    assert ks.derive_root(KAT_KEY).hex() == KAT_K0_HEX
    assert ks.derive_root(KAT_KEY) == hashlib.sha256(
        b"CryptoViT/v3/root" + KAT_KEY.encode("utf-8")
    ).digest()


def test_derive_root_is_deterministic_and_domain_separated():
    first = ks.derive_root("CV-P3-S1-root")
    assert first == ks.derive_root("CV-P3-S1-root")
    assert len(first) == 32
    # Not the bare key hash: the domain prefix must be part of the input.
    assert first != hashlib.sha256(b"CV-P3-S1-root").digest()
    assert ks.derive_root("CV-P3-S1-root") != ks.derive_root("CV-P3-S1-roots")


def test_derive_root_accepts_bytes_and_str_equivalently():
    text = "CV-P3-S1-bytes"
    assert ks.derive_root(text) == ks.derive_root(text.encode("utf-8"))
    assert ks.derive_root(bytearray(b"CV-P3-S1-bytes")) == ks.derive_root(text)


@pytest.mark.parametrize("bad", ["", "   ", "\t\n", b"", b"  "])
def test_derive_root_rejects_empty_and_whitespace(bad):
    with pytest.raises(ValueError):
        ks.derive_root(bad)


@pytest.mark.parametrize("bad", [None, 123, 1.5, ["k"], {"k": 1}])
def test_derive_root_rejects_non_string_types(bad):
    with pytest.raises(TypeError):
        ks.derive_root(bad)  # type: ignore[arg-type]


def test_s0_harness_delegates_to_canonical_derivation():
    """No duplicate implementation survives: the S0 script uses this function."""
    import importlib.util
    import sys
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "scripts" / "verify_generator.py"
    spec = importlib.util.spec_from_file_location("verify_generator_s1check", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["verify_generator_s1check"] = module
    spec.loader.exec_module(module)

    assert module.root_key_for(KAT_KEY) == ks.derive_root(KAT_KEY)
    assert module.root_key_for(KAT_KEY).hex() == KAT_K0_HEX


# ---------------------------------------------------------------------------
# Reused primitives stay single-sourced
# ---------------------------------------------------------------------------

def test_map_ic_and_sample_to_byte_delegate_to_s0():
    root = ks.derive_root("CV-P3-S1-delegate")
    for channel in ks.CHANNELS:
        for role in ks.ROLES:
            assert np.array_equal(ks.map_ic(root, role, channel), hc.map_ic(root, role, channel))
    for value in (0.0, 0.123456789, -0.987654321, 22.9, -23.6):
        assert ks.sample_to_byte(value) == hc.sample_to_byte(value)


# ---------------------------------------------------------------------------
# Nonce (plan section 4.6, gate E2)
# ---------------------------------------------------------------------------

def test_nonce_is_deterministic_and_sized():
    root = ks.derive_root("CV-P3-S1-nonce")
    nonce = ks.derive_nonce(root, 0, 0)
    assert len(nonce) == ks.NONCE_BYTES == 16
    assert nonce == ks.derive_nonce(root, 0, 0)


def test_nonce_unique_within_and_across_splits():
    """E2: |{N_i}| = n per split, and no cross-split collision."""
    root = ks.derive_root("CV-P3-S1-nonce-unique")
    n = 2_000
    split0 = {ks.derive_nonce(root, 0, i) for i in range(n)}
    split1 = {ks.derive_nonce(root, 1, i) for i in range(n)}
    assert len(split0) == n
    assert len(split1) == n
    assert not (split0 & split1)


def test_nonce_depends_on_key_split_and_index():
    root_a = ks.derive_root("CV-P3-S1-nonce-a")
    root_b = ks.derive_root("CV-P3-S1-nonce-b")
    assert ks.derive_nonce(root_a, 0, 0) != ks.derive_nonce(root_b, 0, 0)
    assert ks.derive_nonce(root_a, 0, 0) != ks.derive_nonce(root_a, 1, 0)
    assert ks.derive_nonce(root_a, 0, 0) != ks.derive_nonce(root_a, 0, 1)


@pytest.mark.parametrize("split_id", [-1, 256, 1.5, "0", None, True])
def test_nonce_rejects_bad_split(split_id):
    root = ks.derive_root("CV-P3-S1-nonce-bad")
    with pytest.raises((ValueError, TypeError)):
        ks.derive_nonce(root, split_id, 0)  # type: ignore[arg-type]


@pytest.mark.parametrize("index", [-1, 1.5, "0", None, True, 1 << 64])
def test_nonce_rejects_bad_index(index):
    root = ks.derive_root("CV-P3-S1-nonce-bad")
    with pytest.raises((ValueError, TypeError)):
        ks.derive_nonce(root, 0, index)  # type: ignore[arg-type]


def test_nonce_accepts_full_uint64_range():
    """C6: 0 and 2**64 - 1 are valid; -1 and 2**64 are not."""
    root = ks.derive_root("CV-P3-S1-nonce-uint64")
    assert len(ks.derive_nonce(root, 0, 0)) == ks.NONCE_BYTES
    assert len(ks.derive_nonce(root, 0, (1 << 64) - 1)) == ks.NONCE_BYTES
    assert ks.derive_nonce(root, 0, (1 << 64) - 1) != ks.derive_nonce(root, 0, (1 << 64) - 2)
    with pytest.raises(ValueError):
        ks.derive_nonce(root, 0, -1)
    with pytest.raises(ValueError):
        ks.derive_nonce(root, 0, 1 << 64)


def test_nonce_rejects_bad_root_key():
    with pytest.raises(TypeError):
        ks.derive_nonce("not-bytes", 0, 0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ks.derive_nonce(b"", 0, 0)


# ---------------------------------------------------------------------------
# uint32 packing and the unbounded word supply (plan sections 4.3, 4.6)
# ---------------------------------------------------------------------------

def test_pack_uint32_le_known_vector():
    raw = np.array([0x01, 0x02, 0x03, 0x04, 0xFF, 0x00, 0x00, 0x80], dtype=np.uint8)
    words = ks.pack_uint32_le(raw)
    assert words.dtype == np.uint32
    assert [int(w) for w in words] == [0x04030201, 0x800000FF]


def test_pack_uint32_le_validation():
    with pytest.raises(TypeError):
        ks.pack_uint32_le(np.array([1, 2, 3, 4], dtype=np.int64))
    with pytest.raises(ValueError):
        ks.pack_uint32_le(np.zeros(6, dtype=np.uint8))
    assert ks.pack_uint32_le(np.zeros(0, dtype=np.uint8)).shape == (0,)


def test_uint32_source_first_block_matches_plan_stream():
    """The plan's ``uint32_le(S[c]["perm"])`` is exactly the first 64 words."""
    root = ks.derive_root("CV-P3-S1-words")
    ic = ks.map_ic(root, "perm", 0)
    source = ks.uint32_source(ic, block_words=64)
    words = np.array([next(source) for _ in range(64)], dtype=np.uint32)
    expected = ks.pack_uint32_le(hc.byte_stream(ic, 256))
    assert np.array_equal(words, expected)
    assert np.array_equal(words, hc.uint32_stream(ic, 64))


def test_uint32_source_extends_the_same_orbit():
    """Extension continues the orbit; it does not restart, truncate or cycle."""
    root = ks.derive_root("CV-P3-S1-words-ext")
    ic = ks.map_ic(root, "perm", 0)
    source = ks.uint32_source(ic, block_words=64)
    words = np.array([next(source) for _ in range(192)], dtype=np.uint32)
    full = hc.byte_stream(ic, 4 * 192)
    assert np.array_equal(words, ks.pack_uint32_le(full))
    # Blocks are consecutive, not repeated.
    assert not np.array_equal(words[:64], words[64:128])
    assert not np.array_equal(words[64:128], words[128:192])


def test_uint32_source_is_unbounded():
    root = ks.derive_root("CV-P3-S1-words-unbounded")
    source = ks.uint32_source(ks.map_ic(root, "perm", 0), block_words=8)
    words = [next(source) for _ in range(1_000)]
    assert len(words) == 1_000
    assert all(0 <= w < (1 << 32) for w in words)
    assert len(set(words)) > 990


def test_uint32_source_rejects_bad_block_size():
    with pytest.raises(ValueError):
        next(ks.uint32_source(np.zeros(4), block_words=0))


def test_patch_word_source_is_unbounded_and_nonce_keyed():
    root = ks.derive_root("CV-P3-S1-patch-words")
    nonce_a = ks.derive_nonce(root, 0, 0)
    nonce_b = ks.derive_nonce(root, 0, 1)
    a = [next(ks.patch_word_source(root, nonce_a)) for _ in range(1)]
    b = [next(ks.patch_word_source(root, nonce_b)) for _ in range(1)]
    assert a != b
    long = [w for _, w in zip(range(200), ks.patch_word_source(root, nonce_a))]
    assert len(long) == 200 and len(set(long)) > 195
    with pytest.raises(ValueError):
        next(ks.patch_word_source(root, b"short"))


# ---------------------------------------------------------------------------
# Fisher-Yates (plan sections 4.3, 4.6)
# ---------------------------------------------------------------------------

def test_fisher_yates_returns_permutations():
    rng = np.random.default_rng(0)
    for n in (1, 2, 3, 36, 256):
        words = rng.integers(0, 1 << 32, size=4 * n, dtype=np.uint64)
        result = ks.fisher_yates(n, (int(w) for w in words))
        assert result.shape == (n,)
        assert np.array_equal(np.sort(result), np.arange(n))


def test_fisher_yates_is_deterministic():
    rng = np.random.default_rng(1)
    words = [int(w) for w in rng.integers(0, 1 << 32, size=64, dtype=np.uint64)]
    assert np.array_equal(ks.fisher_yates(36, words), ks.fisher_yates(36, words))


def test_fisher_yates_hand_computed_case():
    """n=3 with words [2, 0]: i=2 keeps [0,1,2]; i=1 swaps 0 and 1."""
    assert list(ks.fisher_yates(3, [2, 0])) == [1, 0, 2]


def test_fisher_yates_rejects_words_at_or_above_the_limit():
    """For m = 3 the limit is 2**32 - 1, so 2**32 - 1 must be discarded."""
    limit = (1 << 32) - ((1 << 32) % 3)
    assert limit == (1 << 32) - 1
    assert list(ks.fisher_yates(3, [limit, 2, 0])) == [1, 0, 2]
    # The rejected value would otherwise pick j = 0 at i = 2 and change nothing,
    # so compare against a stream where the rejected draw is replaced by 2.
    assert list(ks.fisher_yates(3, [limit, 2, 0])) == list(ks.fisher_yates(3, [2, 0]))


def test_fisher_yates_raises_on_exhausted_supply():
    """Never truncate, reuse or cycle: an exhausted source is an error."""
    with pytest.raises(ValueError, match="exhausted"):
        ks.fisher_yates(256, iter([0] * 254))
    with pytest.raises(ValueError, match="exhausted"):
        ks.fisher_yates(3, iter([]))


@pytest.mark.parametrize("bad", [0, -1, 1.5, "4", None, True])
def test_fisher_yates_rejects_bad_n(bad):
    with pytest.raises((ValueError, TypeError)):
        ks.fisher_yates(bad, iter([0] * 100))  # type: ignore[arg-type]


def test_fisher_yates_rejects_bad_words():
    with pytest.raises(ValueError):
        ks.fisher_yates(3, [-(1)])
    with pytest.raises(ValueError):
        ks.fisher_yates(3, [1 << 32])
    with pytest.raises(TypeError):
        ks.fisher_yates(3, [1.0, 2.0])


def test_derive_patch_permutation_is_a_permutation_and_index_dependent():
    root = ks.derive_root("CV-P3-S1-q")
    q0 = ks.derive_patch_permutation(root, 0, 0)
    q1 = ks.derive_patch_permutation(root, 0, 1)
    assert q0.shape == (36,)
    assert np.array_equal(np.sort(q0), np.arange(36))
    assert not np.array_equal(q0, q1)
    assert np.array_equal(q0, ks.derive_patch_permutation(root, 0, 0))


# ---------------------------------------------------------------------------
# E3 -- permutation uniformity
# ---------------------------------------------------------------------------

def test_e3_permutation_uniformity_n4():
    """E3: all 24 permutations of n=4 occur uniformly over 1e5 word triples."""
    codes = {perm: index for index, perm in enumerate(itertools.permutations(range(4)))}
    rng = np.random.default_rng(20261122)
    draws = 100_000
    words = rng.integers(0, 1 << 32, size=(draws, 3), dtype=np.uint64)
    counts = np.zeros(24, dtype=np.int64)
    for row in words:
        perm = ks.fisher_yates(4, (int(w) for w in row))
        counts[codes[tuple(int(v) for v in perm)]] += 1
    expected = draws / 24
    statistic = float(np.sum((counts - expected) ** 2 / expected))
    assert counts.min() > 0, "some permutation never occurred"
    assert statistic < CHI2_CRIT_DF23, f"chi2={statistic:.2f} (critical {CHI2_CRIT_DF23})"


def test_e3_permutation_uniformity_n36():
    """E3: position occupancy of 20,000 permutations of n=36 is uniform."""
    rng = np.random.default_rng(20261122)
    draws = 20_000
    occupancy = np.zeros((36, 36), dtype=np.int64)
    for _ in range(draws):
        q = ks.fisher_yates(36, (int(w) for w in rng.integers(0, 1 << 32, size=120, dtype=np.uint64)))
        occupancy[np.arange(36), q] += 1
    expected = draws / 36
    statistic = float(np.sum((occupancy - expected) ** 2 / expected))
    assert statistic < CHI2_CRIT_DF1260, f"chi2={statistic:.1f} (critical {CHI2_CRIT_DF1260})"


def test_e3_first_swap_uniformity_n36():
    """E3: the first Fisher-Yates swap at i=35 is uniform over 36 buckets.

    Only the first swap touches position 35, so under ``out[j] = in[Q[j]]``
    the production result satisfies ``Q[35] == first_draw mod 36``. Reading
    ``ks.fisher_yates(36, ...)[35]`` therefore exercises the production
    permutation logic directly rather than a duplicate implementation.

    20,000 draws, 36 buckets, df = 35; the exact alpha=0.05 critical value is
    49.802 (not 53.4, which is the df = 38 value). Seed 20261122 is fixed.
    """
    rng = np.random.default_rng(20261122)
    draws = 20_000
    counts = np.zeros(36, dtype=np.int64)
    for _ in range(draws):
        words = (int(w) for w in rng.integers(0, 1 << 32, size=36, dtype=np.uint64))
        counts[int(ks.fisher_yates(36, words)[35])] += 1
    expected = draws / 36
    statistic = float(np.sum((counts - expected) ** 2 / expected))
    assert counts.min() > 0, "some first-swap bucket never occurred"
    assert statistic < CHI2_CRIT_DF35, f"chi2={statistic:.3f} (critical {CHI2_CRIT_DF35})"


# ---------------------------------------------------------------------------
# DNA table (plan section 4.4, gate E-D1)
# ---------------------------------------------------------------------------

def _reference_dna_path(values: np.ndarray, rule: np.ndarray, dnakey: np.ndarray) -> np.ndarray:
    """The plan's reference path: encode -> dna_xor -> decode, per position."""
    from cryptovit.crypto.chaos_v3 import dna as dna_ops

    positions = np.arange(len(rule))
    key_bases = dna_ops.encode(dnakey, ((rule + 4) % 8).astype(np.uint8))
    encoded = dna_ops.encode(values, rule)
    return dna_ops.decode(dna_ops.dna_xor(encoded, key_bases[positions]), rule)


def test_dna_table_matches_reference_path():
    """The production table must equal the reference path byte for byte."""
    rng = np.random.default_rng(3)
    rule = rng.integers(0, 8, 256).astype(np.uint8)
    dnakey = rng.integers(0, 256, 256).astype(np.uint8)
    table = ks.build_dna_table(rule, dnakey)
    for _ in range(64):
        values = rng.integers(0, 256, 256).astype(np.uint8)
        assert np.array_equal(table[values, np.arange(256)], _reference_dna_path(values, rule, dnakey))


def test_dna_table_is_a_per_position_involution_and_bijection():
    rng = np.random.default_rng(4)
    rule = rng.integers(0, 8, 256).astype(np.uint8)
    dnakey = rng.integers(0, 256, 256).astype(np.uint8)
    table = ks.build_dna_table(rule, dnakey)
    assert table.shape == (256, 256) and table.dtype == np.uint8
    identity = np.arange(256)
    for position in range(256):
        column = table[:, position]
        assert np.array_equal(np.sort(column), identity), f"column {position} is not a bijection"
        assert np.array_equal(column[column], identity), f"column {position} is not an involution"


def test_dna_table_rejects_bad_inputs():
    rule = np.zeros(256, dtype=np.uint8)
    dnakey = np.zeros(256, dtype=np.uint8)
    with pytest.raises(ValueError):
        ks.build_dna_table(rule.astype(np.int64), dnakey)
    with pytest.raises(ValueError):
        ks.build_dna_table(rule[:10], dnakey)
    bad_rule = rule.copy()
    bad_rule[0] = 8
    with pytest.raises(ValueError):
        ks.build_dna_table(bad_rule, dnakey)


# ---------------------------------------------------------------------------
# Cached key material (plan section 4.3: "once per key, cached")
# ---------------------------------------------------------------------------

def test_key_material_is_cached_and_identical_when_rebuilt():
    from cryptovit.crypto.chaos_v3 import transform as tf

    ks.clear_cache()
    key = "CV-P3-S1-cache"
    first = tf.StreamKey.for_key(key)
    second = tf.StreamKey.for_key(key)
    assert first.permutation is second.permutation          # cache hit, same object
    fresh = tf.StreamKey.for_key(key, use_cache=False)
    assert fresh.permutation is not first.permutation
    for name in ("permutation", "rule", "dnakey", "ks_row", "ks_col", "tab"):
        assert np.array_equal(getattr(fresh, name), getattr(first, name)), name


def test_key_material_shapes_and_read_only_arrays():
    from cryptovit.crypto.chaos_v3 import transform as tf

    material = ks.key_material(ks.derive_root("CV-P3-S1-shapes"))
    assert material["permutation"].shape == (3, 256)
    assert material["rule"].shape == (3, 256) and int(material["rule"].max()) <= 7
    assert material["dnakey"].shape == (3, 256)
    assert material["ks_row"].shape == (3, 256)
    assert material["ks_col"].shape == (3, 256)
    assert material["tab"].shape == (3, 256, 256)
    for name in ("permutation", "rule", "dnakey", "ks_row", "ks_col", "tab"):
        assert not material[name].flags.writeable, f"{name} must be read-only"
    # Each channel gets its own streams (plan section 4.8: domain separation).
    for name in ("rule", "dnakey", "ks_row", "ks_col"):
        assert not np.array_equal(material[name][0], material[name][1])
        assert not np.array_equal(material[name][1], material[name][2])


def test_raw_cached_streams_are_read_only():
    """C5: ``material['streams']`` and ``StreamKey.streams`` cannot be mutated."""
    from cryptovit.crypto.chaos_v3 import transform as tf

    material = ks.key_material(ks.derive_root("CV-P3-S1-frozen"))
    for channel in ks.CHANNELS:
        for role in ks.ROLES:
            stream = material["streams"][channel][role]
            assert stream.flags.writeable is False, f"{channel}/{role} is writable"
            with pytest.raises(ValueError):
                stream[0] = 0

    bundle = tf.StreamKey.for_key("CV-P3-S1-frozen")
    for channel in ks.CHANNELS:
        for role in ks.ROLES:
            stream = bundle.streams[channel][role]
            assert stream.flags.writeable is False
            with pytest.raises(ValueError):
                stream[0] ^= 0xFF


def test_streams_are_the_plan_orbit_bytes():
    k0 = ks.derive_root("CV-P3-S1-streams")
    streams = ks.derive_streams(k0)
    assert set(streams) == set(ks.CHANNELS)
    for channel in ks.CHANNELS:
        assert set(streams[channel]) == set(ks.ROLES)
        for role in ks.ROLES:
            stream = streams[channel][role]
            assert stream.shape == (256,) and stream.dtype == np.uint8
            assert np.array_equal(stream, hc.byte_stream(ks.map_ic(k0, role, channel), 256))
