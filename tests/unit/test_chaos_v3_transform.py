"""Stage S1 gates for the ``cv_chaos_v3`` transform (plan sections 4.1-4.7).

Gates implemented here: E1, E4, E5, E-D1, E-D2, E-N, E-Pa, E-Pb, E-Pd.

Gate E-Pc (token map) and E-Pe (model invariance I-1/I-2) are listed under
section 4.7 as "Stage S1" but are defined in terms of the KC-AViT-F token
encoder and attention stack, which Stage S1 is explicitly forbidden to
implement or modify. They are deferred to S3 and reported as such; E-Pa/E-Pb
pin the same patch-index convention one level below the token map.

E4 measures three distinct quantities, which must not be conflated:

* keystream **bit** difference rate: expected 0.5 for independent streams;
* keystream **byte** difference rate: expected ~0.996 for independent bytes;
* permutation-position change rate: expected ~1.0.

The designated key pair (``CV-P3-S1-transform`` versus its last-character flip)
measures a bit difference rate of 0.505501 (50.55%) over 30,720 bits, a byte
difference rate of 0.996094 and a permutation-position change rate of 0.998698.
The bit rate is approximately 0.05 percentage points outside the original
49.5-50.5% reporting window, but it lies well inside the approved binomial
4-sigma gate (0.5 +/- 0.011411), so the assertion below applies that 4-sigma
band. The original window is retained for honest reporting; it is not an
additional pass/fail threshold.
"""

from __future__ import annotations

import numpy as np
import pytest

from cryptovit.crypto.chaos_v3 import key_schedule as ks
from cryptovit.crypto.chaos_v3 import transform as tf

KEY = "CV-P3-S1-transform"
SPLIT = 0


@pytest.fixture(scope="module")
def stream_key() -> tf.StreamKey:
    return tf.StreamKey.for_key(KEY)


@pytest.fixture(scope="module")
def images() -> np.ndarray:
    rng = np.random.default_rng(20261122)
    return rng.integers(0, 256, size=(2_000, 96, 96, 3), dtype=np.uint8)


# ---------------------------------------------------------------------------
# E-D1 -- S-box and the miniature 2x2 golden vector (plan section 4.5)
# ---------------------------------------------------------------------------


def test_e_d1_sbox_matches_published_values():
    for value, expected in ((1, 0x7C), (2, 0x77), (3, 0x7B), (4, 0xF2), (0, 0x63)):
        assert int(tf.SBOX[value]) == expected
    assert len(set(tf.SBOX.tolist())) == 256


def test_e_d1_sbox_inverse_is_exact():
    identity = np.arange(256, dtype=np.uint8)
    assert np.array_equal(tf.SINV[tf.SBOX], identity)
    assert np.array_equal(tf.SBOX[tf.SINV], identity)


def test_e_d1_miniature_golden_vector():
    """The plan's 2x2 fixture: B = [[DD,91],[FA,57]], D = [[20,50],[79,81]]."""
    a = np.array([[0x01, 0x02], [0x03, 0x04]], dtype=np.uint8)
    kr = np.array([[0x10, 0x20], [0x30, 0x40]], dtype=np.uint8)
    kc = np.array([[0x50, 0x60], [0x70, 0x80]], dtype=np.uint8)

    b = tf.row_pass(a, kr)
    d = tf.col_pass(b, kc)
    assert b.tolist() == [[0xDD, 0x91], [0xFA, 0x57]]
    assert d.tolist() == [[0x20, 0x50], [0x79, 0x81]]
    assert np.array_equal(tf.row_unpass(tf.col_unpass(d, kc), kr), a)


# ---------------------------------------------------------------------------
# E-Pa, E-Pb, E-Pd -- patch convention (plan section 4.7)
# ---------------------------------------------------------------------------


def test_e_pa_patchify_round_trip_on_1000_images(images):
    for image in images[:1_000]:
        assert np.array_equal(tf.unpatchify(tf.patchify(image)), image)


def test_e_pb_patch_index_map():
    """Patch p filled with the constant p+1 must appear at index p."""
    image = np.empty((96, 96, 3), dtype=np.uint8)
    for p in range(36):
        row, col = divmod(p, 6)
        image[row * 16 : (row + 1) * 16, col * 16 : (col + 1) * 16, :] = p + 1
    patches = tf.patchify(image)
    for p in range(36):
        assert np.all(patches[p] == p + 1), f"patch {p} is not constant {p + 1}"
    assert np.array_equal(tf.unpatchify(patches), image)


def test_e_pb_patch_geometry_is_row_major():
    rng = np.random.default_rng(1)
    image = rng.integers(0, 256, (96, 96, 3), dtype=np.uint8)
    patches = tf.patchify(image)
    for row in range(6):
        for col in range(6):
            p = 6 * row + col
            expected = image[row * 16 : (row + 1) * 16, col * 16 : (col + 1) * 16, :]
            assert np.array_equal(patches[p].reshape(16, 16, 3), expected)


def test_e_pd_known_permutation_both_directions():
    """A cyclic shift pins the documented ``out[j] = in[Q[j]]`` convention."""
    patches = np.arange(36, dtype=np.uint8).reshape(36, 1, 1).repeat(2, axis=1).repeat(3, axis=2)
    q = np.roll(np.arange(36), -1)  # cyclic shift by one
    shuffled = tf.shuffle(patches, q)
    assert int(shuffled[0, 0, 0]) == 1 and int(shuffled[35, 0, 0]) == 0
    assert np.array_equal(tf.unshuffle(shuffled, q), patches)

    inverse = tf.invert_permutation(q)
    assert np.array_equal(inverse[q], np.arange(36))
    # Decryption assembles in Q^-1 order: out[j] = in[Q^-1[j]].
    assert np.array_equal(tf.unshuffle(shuffled, q), shuffled[inverse])


def test_e_pd_encrypt_with_injected_permutation():
    rng = np.random.default_rng(2)
    patches = rng.integers(0, 256, (36, 256, 3), dtype=np.uint8)
    key = tf.StreamKey.for_key("CV-P3-S1-injected")
    q = np.roll(np.arange(36), 5)
    cipher = tf.encrypt(patches, key, permutation=q)
    assert np.array_equal(tf.decrypt(cipher, key, permutation=q), patches)
    # A different Q must not decrypt.
    assert not np.array_equal(tf.decrypt(cipher, key, permutation=np.roll(q, 1)), patches)


# ---------------------------------------------------------------------------
# E-D2 -- 16x16 reversibility (plan sections 4.5, 11)
# ---------------------------------------------------------------------------


def test_e_d2_per_pass_inverse_on_1000_patches():
    rng = np.random.default_rng(3)
    patches = rng.integers(0, 256, size=(1_000, 16, 16), dtype=np.uint8)
    kr = rng.integers(0, 256, size=(16, 16), dtype=np.uint8)
    kc = rng.integers(0, 256, size=(16, 16), dtype=np.uint8)

    rows = tf.row_pass(patches, kr)
    assert np.array_equal(tf.row_unpass(rows, kr), patches)
    cols = tf.col_pass(rows, kc)
    assert np.array_equal(tf.col_unpass(cols, kc), rows)
    assert np.array_equal(tf.row_unpass(tf.col_unpass(cols, kc), kr), patches)
    assert not np.array_equal(cols, patches)


def test_e_d2_full_round_trip_on_1000_images(images, stream_key):
    mismatched = 0
    for index in range(1_000):
        image = images[index]
        cipher = tf.encrypt_image(image, KEY, SPLIT, index, stream_key=stream_key)
        recovered = tf.decrypt_image(cipher, KEY, SPLIT, index, stream_key=stream_key)
        mismatched += int(np.count_nonzero(recovered != image))
    assert mismatched == 0, f"{mismatched} mismatching bytes over 1,000 images"


# ---------------------------------------------------------------------------
# E1 -- exact round trip on 2,000 images
# ---------------------------------------------------------------------------


def test_e1_round_trip_on_2000_images(images, stream_key):
    mismatched = 0
    changed = 0
    for index in range(2_000):
        image = images[index]
        cipher = tf.encrypt_image(image, KEY, SPLIT, index, stream_key=stream_key)
        changed += int(not np.array_equal(cipher, image))
        recovered = tf.decrypt_image(cipher, KEY, SPLIT, index, stream_key=stream_key)
        mismatched += int(np.count_nonzero(recovered != image))
    assert mismatched == 0, f"{mismatched} mismatching bytes over 2,000 images"
    assert changed == 2_000, "every ciphertext must differ from its plaintext"


# ---------------------------------------------------------------------------
# E5 -- deterministic re-encryption (plan section 4.6.2)
# ---------------------------------------------------------------------------


def test_e5_reencryption_is_byte_identical(images, stream_key):
    for index in range(100):
        first = tf.encrypt_image(images[index], KEY, SPLIT, index, stream_key=stream_key)
        second = tf.encrypt_image(images[index], KEY, SPLIT, index, stream_key=stream_key)
        assert np.array_equal(first, second)


def test_nonce_changes_layout_not_content(images, stream_key):
    """Different indices give different layout; identical patches stay identical."""
    image = images[0]
    a = tf.patchify(tf.encrypt_image(image, KEY, SPLIT, 0, stream_key=stream_key))
    b = tf.patchify(tf.encrypt_image(image, KEY, SPLIT, 1, stream_key=stream_key))
    assert not np.array_equal(a, b)  # layout differs
    q0 = ks.derive_patch_permutation(stream_key.k0, SPLIT, 0)
    q1 = ks.derive_patch_permutation(stream_key.k0, SPLIT, 1)
    # Undo each image's own shuffle: the multiset of stored patches is identical.
    assert {p.tobytes() for p in tf.unshuffle(a, q0)} == {p.tobytes() for p in tf.unshuffle(b, q1)}


# ---------------------------------------------------------------------------
# E4 -- key diffusion (plan section 11)
# ---------------------------------------------------------------------------


def test_e4_one_bit_key_change_diffuses(stream_key):
    """E4 (designated pair): bit rate 0.505501, byte rate 0.996094, perm 0.998698.

    The bit rate is ~0.05 percentage points above the original 49.5-50.5%
    window and inside the approved 4-sigma band (0.5 +/- 0.011411).
    """
    other = tf.StreamKey.for_key(KEY[:-1] + chr(ord(KEY[-1]) ^ 1))
    assert other.k0 != stream_key.k0

    changed = float(
        np.mean([np.mean(other.permutation[c] != stream_key.permutation[c]) for c in range(3)])
    )
    assert changed >= 0.99, f"only {changed:.4f} of P_c positions changed"

    bits = np.concatenate(
        [
            np.unpackbits(other.streams[c][role]) != np.unpackbits(stream_key.streams[c][role])
            for c in range(3)
            for role in ks.ROLES
        ]
    )
    rate = float(bits.mean())
    sigma = (0.25 / bits.size) ** 0.5
    assert abs(rate - 0.5) < 4.0 * sigma, (
        f"keystream bit difference rate {rate:.4f} is outside 0.5 +/- 4 sigma ({sigma:.4f})"
    )

    byte_rate = float(
        np.mean(
            [
                np.mean(other.streams[c][role] != stream_key.streams[c][role])
                for c in range(3)
                for role in ks.ROLES
            ]
        )
    )
    assert byte_rate > 0.99, f"only {byte_rate:.4f} of keystream bytes differ"


# ---------------------------------------------------------------------------
# E-N -- permutation and nonce gates (plan section 4.6)
# ---------------------------------------------------------------------------


def test_e_n_derived_permutation_valid_and_invertible():
    q = ks.derive_patch_permutation(ks.derive_root(KEY), SPLIT, 7)
    assert q.shape == (36,)
    assert np.array_equal(np.sort(q), np.arange(36))
    inverse = tf.invert_permutation(q)
    assert np.array_equal(q[inverse], np.arange(36))
    assert np.array_equal(inverse[q], np.arange(36))


def test_e_n_wrong_index_or_key_cannot_decrypt(images, stream_key):
    image = images[0]
    cipher = tf.encrypt_image(image, KEY, SPLIT, 3, stream_key=stream_key)
    assert not np.array_equal(tf.decrypt_image(cipher, KEY, SPLIT, 4, stream_key=stream_key), image)
    assert not np.array_equal(tf.decrypt_image(cipher, KEY[:-1] + "X", SPLIT, 3), image)


# ---------------------------------------------------------------------------
# Diffusion radius (plan section 4.5 measured property)
# ---------------------------------------------------------------------------


def test_one_bit_plaintext_change_stays_in_its_patch(stream_key):
    rng = np.random.default_rng(5)
    image = rng.integers(0, 256, (96, 96, 3), dtype=np.uint8)
    flipped = image.copy()
    flipped[0, 0, 0] ^= 0x01

    a = tf.patchify(tf.encrypt_image(image, KEY, SPLIT, 0, stream_key=stream_key))
    b = tf.patchify(tf.encrypt_image(flipped, KEY, SPLIT, 0, stream_key=stream_key))
    differing = {p for p in range(36) if not np.array_equal(a[p], b[p])}
    q = ks.derive_patch_permutation(stream_key.k0, SPLIT, 0)
    # Plan section 4.6 semantics (out[j] = in[Q[j]]): plaintext patch p is
    # stored at position Q^-1[p]. Section 4.7 now consistently uses
    # C[j] = T[Q_i[j]], with plaintext patch p stored at Q_i^-1(p).
    stored = int(tf.invert_permutation(q)[0])
    assert differing == {stored}, f"a change in patch 0 reached stored patches {differing}"
    assert int(np.count_nonzero(a != b)) == int(np.count_nonzero(a[stored] != b[stored]))
    assert int(np.count_nonzero(a != b)) < 0.01 * a.size * 3


def test_key_bundle_mismatch_is_rejected_for_encryption(stream_key):
    """C4: a bundle built for one key must not be used with another key."""
    rng = np.random.default_rng(11)
    image = rng.integers(0, 256, (96, 96, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="does not match"):
        tf.encrypt_image(image, "CV-P3-S1-other", SPLIT, 0, stream_key=stream_key)


def test_key_bundle_mismatch_is_rejected_for_decryption(stream_key):
    """C4: decryption checks the same key/bundle consistency."""
    rng = np.random.default_rng(12)
    image = rng.integers(0, 256, (96, 96, 3), dtype=np.uint8)
    cipher = tf.encrypt_image(image, KEY, SPLIT, 0, stream_key=stream_key)
    with pytest.raises(ValueError, match="does not match"):
        tf.decrypt_image(cipher, "CV-P3-S1-other", SPLIT, 0, stream_key=stream_key)
    assert np.array_equal(tf.decrypt_image(cipher, KEY, SPLIT, 0, stream_key=stream_key), image)


def test_encrypt_image_rejects_non_bundle():
    image = np.zeros((96, 96, 3), np.uint8)
    with pytest.raises(TypeError):
        tf.encrypt_image(image, KEY, SPLIT, 0, stream_key="not-a-bundle")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Validation and error handling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((96, 96), np.uint8),
        np.zeros((96, 96, 4), np.uint8),
        np.zeros((32, 32, 3), np.uint8),
        np.zeros((96, 96, 3), np.float32),
    ],
)
def test_patchify_rejects_bad_images(bad):
    with pytest.raises((ValueError, TypeError)):
        tf.patchify(bad)


def test_unpatchify_rejects_bad_patches():
    with pytest.raises(ValueError):
        tf.unpatchify(np.zeros((35, 256, 3), np.uint8))
    with pytest.raises(TypeError):
        tf.unpatchify(np.zeros((36, 256, 3), np.int64))


def test_encrypt_requires_split_and_index_or_permutation(stream_key):
    patches = np.zeros((36, 256, 3), np.uint8)
    with pytest.raises(ValueError):
        tf.encrypt(patches, stream_key)
    with pytest.raises(ValueError):
        tf.decrypt(patches, stream_key)


def test_encrypt_rejects_invalid_permutation(stream_key):
    patches = np.zeros((36, 256, 3), np.uint8)
    with pytest.raises(ValueError):
        tf.encrypt(patches, stream_key, permutation=np.arange(35))
    bad = np.arange(36)
    bad[0] = 1
    with pytest.raises(ValueError):
        tf.encrypt(patches, stream_key, permutation=bad)


def test_shuffle_rejects_bad_permutation():
    patches = np.zeros((36, 256, 3), np.uint8)
    with pytest.raises(ValueError):
        tf.shuffle(patches, np.arange(37))
    with pytest.raises(TypeError):
        tf.shuffle(patches, [0] * 36)  # type: ignore[arg-type]


def test_diffusion_helpers_validate_inputs():
    matrix = np.zeros((16, 16), np.uint8)
    with pytest.raises(ValueError):
        tf.row_pass(matrix, np.zeros((16, 15), np.uint8))
    with pytest.raises(TypeError):
        tf.col_pass(matrix.astype(np.int64), np.zeros((16, 16), np.uint8))
    with pytest.raises(ValueError):
        tf.row_pass(np.zeros(16, np.uint8), np.zeros((16,), np.uint8))


def test_key_material_is_reused_across_images(stream_key):
    """The plan forbids per-image re-keying: one StreamKey serves many images."""
    rng = np.random.default_rng(9)
    image = rng.integers(0, 256, (96, 96, 3), dtype=np.uint8)
    a = tf.encrypt_image(image, KEY, SPLIT, 0, stream_key=stream_key)
    b = tf.encrypt_image(image, KEY, SPLIT, 0, stream_key=stream_key)
    assert np.array_equal(a, b)
    c = tf.encrypt_image(image, KEY, SPLIT, 1, stream_key=stream_key)
    assert not np.array_equal(a, c)
    # Same key and content: only the layout may differ (plan section 4.6.1).
    assert {p.tobytes() for p in tf.patchify(a)} == {p.tobytes() for p in tf.patchify(c)}
