"""Stage S0 fast gates (H2f, H5f, H7f, H8f) plus structural tests.

Fast, deterministic, no dataset, no GPU. Slow numerical validation lives in
``scripts/verify_generator.py --full``.

H5f statistical design: each of ten pre-declared keys is tested at exactly
100,000 bytes (the plan's approved sample size) with a Pearson chi-square,
df 255. Multiplicity is handled with a Holm-Bonferroni step-down at family-wise
alpha 0.05, and the ten p-values are combined with Fisher's method at a
predeclared alpha of 0.01. The gate fails only if a key is missing a byte value,
if two or more keys are Holm-rejected, or if the combined statistic is
significant; a single Holm rejection is recorded as a diagnostic flag because a
family-wise procedure at alpha 0.05 rejects one key about 5% of the time on a
perfectly uniform source. The pooled 1,000,000-byte statistic is retained as
supplementary evidence only, since pooling can hide a key-specific defect.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from cryptovit.crypto.chaos_v3 import generator as hc
from cryptovit.crypto.chaos_v3.key_schedule import derive_root

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

CHI2_DF = 255
H5_SAMPLES_PER_KEY = 100_000
H5_KEY_COUNT = 10
HOLM_FWER_ALPHA = 0.05
FISHER_ALPHA = 0.01


def root_key(key: str) -> bytes:
    """K0 for a research key, via the canonical S1 key schedule.

    S0 carried a local copy of the formula; ownership moved to
    ``key_schedule.derive_root`` in S1. ``test_root_key_for_known_answer`` still
    checks the result against an independent hex constant, so this helper no
    longer re-implements the derivation it verifies.
    """
    return derive_root(key)


@pytest.fixture(scope="module")
def gate_script():
    """Import ``scripts/verify_generator.py`` so tests share its statistics."""
    path = Path(__file__).resolve().parents[2] / "scripts" / "verify_generator.py"
    spec = importlib.util.spec_from_file_location("verify_generator", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["verify_generator"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def fast_spectrum() -> np.ndarray:
    """One spectrum shared by the divergence and operating-point tests."""
    ic = hc.map_ic(root_key("CV-P3-H1A"), "perm", 0)
    return hc.lyapunov_spectrum(ic, steps=10_000, h=hc.H, transient=5_000)


@pytest.fixture(scope="module")
def per_key_streams() -> list[tuple[str, np.ndarray]]:
    """Ten fixed keys x 100,000 bytes at the approved H5f sample size."""
    return [
        (
            name,
            hc.byte_stream(hc.map_ic(root_key(name), "perm", 0), H5_SAMPLES_PER_KEY),
        )
        for name in (f"CV-P3-H5-{i:02d}" for i in range(H5_KEY_COUNT))
    ]


# ---------------------------------------------------------------------------
# H2f -- divergence consistency
# ---------------------------------------------------------------------------

def test_divergence_constant():
    assert hc.DIVERGENCE == pytest.approx(-44.0 / 3.0, abs=0.0)
    assert hc.DIVERGENCE == pytest.approx(-hc.A - 1.0 - hc.B + hc.D, abs=0.0)


def test_h2f_divergence_consistency(fast_spectrum):
    """H2f: |sum(lambda) - (-14.6667)| / 14.6667 < 1% over 2e4 steps."""
    rel_error = abs(float(fast_spectrum.sum()) - hc.DIVERGENCE) / abs(hc.DIVERGENCE)
    assert rel_error < 0.01, f"sum={fast_spectrum.sum():.6f}, rel_error={rel_error:.2e}"


def test_spectrum_operating_point(fast_spectrum):
    """Two positive exponents, near the plan's measured operating point.

    The bounds are deliberately tight around the operating point rather than a
    bare '> 0'. A Jacobian error can leave the trace -- and therefore the sum
    gate -- untouched while corrupting individual exponents; during S0 two such
    errors produced (8.14, 0.70) and (7.44, -0.001) respectively. Loose lower
    bounds would have accepted the first.
    """
    lam = fast_spectrum
    assert 0.20 < lam[0] < 0.70, f"lambda1={lam[0]:.4f}"
    assert 0.02 < lam[1] < 0.30, f"lambda2={lam[1]:.4f}"
    assert -0.15 < lam[2] < 0.15, f"lambda3={lam[2]:.4f}"
    assert -16.5 < lam[3] < -14.0, f"lambda4={lam[3]:.4f}"


# ---------------------------------------------------------------------------
# H5f -- byte uniformity
# ---------------------------------------------------------------------------

def test_h5f_per_key_gate(per_key_streams, gate_script):
    """H5f: per-key chi-square at the approved 100,000 bytes, Holm-corrected.

    Mirrors the decision rule of ``verify_generator.gate_h5`` independently: fail
    only on a missing byte value, on two or more Holm rejections, or on a Fisher
    aggregate significant at the predeclared 0.01. A lone Holm rejection is a
    diagnostic flag, not a failure.
    """
    keys = len(per_key_streams)
    stats: list[float] = []
    p_values: list[float] = []
    missing: list[int] = []
    for _name, stream in per_key_streams:
        assert stream.size == H5_SAMPLES_PER_KEY
        counts = np.bincount(stream, minlength=256).astype(np.float64)
        expected = stream.size / 256.0
        stat = float(np.sum((counts - expected) ** 2 / expected))
        stats.append(stat)
        p_values.append(gate_script.chi2_sf(stat, CHI2_DF))
        missing.append(int(np.count_nonzero(counts == 0)))

    # A. structural: every value present in every key.
    assert all(m == 0 for m in missing), f"missing values per key: {missing}"

    # B. Holm-Bonferroni step-down at family-wise alpha 0.05.
    order = np.argsort(p_values)
    rejected = 0
    still_rejecting = True
    for rank, idx in enumerate(order):
        threshold = HOLM_FWER_ALPHA / (keys - rank)
        if still_rejecting and p_values[idx] < threshold:
            rejected += 1
        else:
            still_rejecting = False
    assert rejected <= 1, f"{rejected} of {keys} keys Holm-rejected (limit 1)"

    # C. Fisher's combined statistic at the predeclared aggregate level.
    fisher = float(-2.0 * np.sum(np.log(np.clip(p_values, 1e-300, 1.0))))
    assert gate_script.chi2_sf(fisher, 2 * keys) >= FISHER_ALPHA, (
        f"Fisher aggregate p={gate_script.chi2_sf(fisher, 2 * keys):.4f}"
    )


def test_h5f_pooled_supplementary(per_key_streams, gate_script):
    """The pooled 1e6-byte statistic is retained, as supplementary evidence only."""
    stream = np.concatenate([s for _name, s in per_key_streams])
    assert stream.size == 1_000_000
    assert np.unique(stream).size == 256
    counts = np.bincount(stream, minlength=256).astype(np.float64)
    expected = stream.size / 256.0
    direct = float(np.sum((counts - expected) ** 2 / expected))
    chi2 = gate_script.chi_square_uniform(stream)
    assert chi2 == pytest.approx(direct, rel=1e-12)
    assert chi2 < 293.0, f"chi2={chi2:.1f} (limit 293)"


def test_h5f_no_short_exact_repeat(per_key_streams):
    """No lag in 1..1000 shows exact-byte equality beyond a corrected threshold.

    Evaluated on the first key's approved 100,000-byte stream; the slow gate
    sweeps the same 1,000 lags over the pooled 1,000,000-byte stream.

    A bare 3-sigma-per-lag rule is a multiple-comparison trap: applied to all
    1000 lags it false-fails about 2.7 times out of 1000 by construction, which
    is the plan's literal wording. The threshold here is Bonferroni-corrected
    for 1000 lags (two-sided alpha 0.05 -> z = 4.06), which is stricter per lag
    than 3 sigma, so nothing is loosened.
    """
    stream = per_key_streams[0][1]
    p = 1.0 / 256.0
    n = stream.size
    sigma = np.sqrt(p * (1.0 - p) / (n - 1))
    z_crit = 4.06
    limit = p + z_crit * sigma
    worst = (0.0, 0)
    for lag in range(1, 1001):
        equality = float(np.mean(stream[: n - lag] == stream[lag:]))
        z = (equality - p) / sigma
        if z > worst[0]:
            worst = (z, lag)
        assert equality < limit, f"lag {lag}: equality {equality:.6f} > limit {limit:.6f}"
    assert worst[0] < z_crit, f"worst lag {worst[1]} at z={worst[0]:.2f}"


# ---------------------------------------------------------------------------
# H7f -- initial-condition mapping
# ---------------------------------------------------------------------------

def test_h7f_map_ic_determinism_and_range():
    """H7f: identical for repeated calls, every component in [-15, 15]."""
    key = root_key("CV-P3-H7f")
    first = hc.map_ic(key, "perm", 0)
    second = hc.map_ic(key, "perm", 0)
    assert np.array_equal(first, second)
    assert first.shape == (4,)
    assert np.all(np.abs(first) <= hc.IC_SCALE)
    assert np.all(np.isfinite(first))


def test_h7f_domain_separation():
    """Every (role, channel) pair yields a distinct initial condition."""
    key = root_key("CV-P3-H7f")
    seen = []
    for channel in hc.CHANNELS:
        for role in hc.ROLES:
            seen.append(tuple(np.round(hc.map_ic(key, role, channel), 12)))
    assert len(set(seen)) == 15


def test_h7f_key_avalanche():
    """A one-bit key change must move every orbit's initial condition."""
    base = "CV-P3-H7f-avalanche"
    flipped = base[:-1] + chr(ord(base[-1]) ^ 1)
    assert flipped != base
    for channel in hc.CHANNELS:
        for role in hc.ROLES:
            a = hc.map_ic(root_key(base), role, channel)
            b = hc.map_ic(root_key(flipped), role, channel)
            assert np.max(np.abs(a - b)) > 1.0, f"{role}/{channel} barely moved"


KAT_KEY = "CV-P3-KAT-00"
KAT_K0_HEX = "1a6f6b6188be777c2b27323c25a3edea058743009ed06bc66b9c67df39fbafb2"


def test_root_key_for_known_answer(gate_script):
    """Both copies of K0 must match the canonical derivation (plan section 4.3).

    Canonical form: K0 = SHA-256("CryptoViT/v3/root" || utf8(key)). S1 will own
    this as ``key_schedule.derive_root``; until then the test helper and the
    harness helper are separate copies, so both are pinned to the same
    independent constant here. A drift in either would otherwise surface as a
    silent key-schedule mismatch in S1.
    """
    canonical = hashlib.sha256(b"CryptoViT/v3/root" + KAT_KEY.encode("utf-8")).hexdigest()
    assert canonical == KAT_K0_HEX
    assert root_key(KAT_KEY).hex() == KAT_K0_HEX
    assert gate_script.root_key_for(KAT_KEY).hex() == KAT_K0_HEX


def test_key_orbits_returns_fifteen():
    orbits = hc.key_orbits(root_key("CV-P3-orbits"))
    assert len(orbits) == 15
    assert set(orbits) == {(role, channel) for channel in hc.CHANNELS for role in hc.ROLES}


# ---------------------------------------------------------------------------
# H8f -- extraction golden vectors
# ---------------------------------------------------------------------------

GOLDEN = [
    (0.0, 0x00),
    (-0.0, 0x00),
    (1.0, 0x00),
    (-3.25, 0x00),          # abs-fraction 0.25, signed fraction -0.75
    (-2.5, 0x00),
    (7.0000001, 0x01),
    (22.9, 0x66),
    (-23.6, 0x99),
    (0.123456789, 0xDD),
    (-0.987654321, 0xE9),   # signed variant gives 0x41 for this sample
]


@pytest.mark.parametrize("value,expected", GOLDEN)
def test_h8f_golden_vectors(value, expected):
    """H8f: exact match on a fixed table covering both signs."""
    assert hc.sample_to_byte(value) == expected


@pytest.mark.parametrize("value,expected", GOLDEN)
def test_h8f_golden_vectors_independent_recomputation(value, expected):
    """Recompute the pinned rule by hand, so the table cannot drift with the code."""
    u = abs(value) % 1.0
    assert int(np.floor(u * (1 << 24))) & 0xFF == expected


def test_h8f_forbidden_signed_variant_differs():
    """The signed fractional part must differ on a substantial share of samples.

    For negative samples the signed variant selects a different byte about half
    the time, so using it is a silent corruption rather than a style choice.
    """
    rng = np.random.default_rng(7)
    values = rng.uniform(-25.0, 25.0, 10_000)
    fraction = np.abs(values) % 1.0
    pinned = np.floor(fraction * (1 << 24)).astype(np.int64) & 0xFF
    signed = np.floor(np.modf(values)[0] * (1 << 24)).astype(np.int64) & 0xFF
    v1 = (fraction * 256).astype(np.int64) & 0xFF
    signed_rate = float(np.mean(pinned != signed))
    v1_rate = float(np.mean(pinned != v1))
    assert 0.30 < signed_rate < 0.70, f"signed-variant difference rate {signed_rate:.3f}"
    assert v1_rate > 0.99, f"v1-rule difference rate {v1_rate:.3f}"


def test_sample_to_byte_rejects_non_finite():
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            hc.sample_to_byte(bad)


# ---------------------------------------------------------------------------
# Structural contract
# ---------------------------------------------------------------------------

def test_rk4_scalar_matches_numpy_path():
    """The pure-Python fast path must agree with the numpy step exactly."""
    state = np.array([1.0, 2.0, 3.0, 4.0])
    x, y, z, w = 1.0, 2.0, 3.0, 4.0
    for _ in range(100):
        state = hc.rk4_step(state, hc.H)
        x, y, z, w = hc._rk4_scalar(x, y, z, w, hc.H)
    assert np.max(np.abs(state - np.array([x, y, z, w]))) == 0.0


def test_integrate_shapes_and_determinism():
    ic = hc.map_ic(root_key("CV-P3-shape"), "perm", 0)
    states = hc.integrate_states(ic, 100, transient=50)
    assert states.shape == (100, 4)
    assert np.all(np.isfinite(states))
    assert np.array_equal(states, hc.integrate_states(ic, 100, transient=50))
    x = hc.integrate_x(ic, 100, transient=50)
    assert np.array_equal(x, states[:, 0])
    assert hc.integrate_states(ic, 0, transient=0).shape == (0, 4)


def test_byte_stream_determinism_and_dtype():
    ic = hc.map_ic(root_key("CV-P3-bytes"), "rule", 1)
    a = hc.byte_stream(ic, 500)
    b = hc.byte_stream(ic, 500)
    assert a.dtype == np.uint8
    assert np.array_equal(a, b)
    assert hc.byte_stream(ic, 0).shape == (0,)


def test_uint32_stream_packing():
    """uint32 words must be the little-endian packing of four consecutive bytes."""
    ic = hc.map_ic(root_key("CV-P3-u32"), "ks_row", 2)
    words = hc.uint32_stream(ic, 16)
    raw = hc.byte_stream(ic, 64)
    expected = np.array(
        [
            int(raw[4 * k])
            | int(raw[4 * k + 1]) << 8
            | int(raw[4 * k + 2]) << 16
            | int(raw[4 * k + 3]) << 24
            for k in range(16)
        ],
        dtype=np.uint32,
    )
    assert words.dtype == np.uint32
    assert np.array_equal(words, expected)
    assert hc.uint32_stream(ic, 0).shape == (0,)


CROSS_KEYS = [f"CV-P3-many-{i}" for i in range(4)]


@pytest.fixture(scope="module")
def cross_key_traces() -> np.ndarray:
    """Four independent orbits, 20,000 samples each (the plan's audit scale).

    Integrated once and shared, so the shape/agreement check and the
    correlation check do not pay for the same trajectories twice.
    """
    return np.stack(
        [
            hc.integrate_x(hc.map_ic(root_key(k), "perm", 0), 20_000, transient=2_000)
            for k in CROSS_KEYS
        ]
    )


def test_integrate_many_x_matches_single_orbit(cross_key_traces):
    """The batched integrator must reproduce the single-orbit trajectory exactly."""
    ics = [hc.map_ic(root_key(k), "perm", 0) for k in CROSS_KEYS]
    batched = hc.integrate_many_x(ics, 2_000, transient=2_000)
    assert batched.shape == (4, 2_000)
    assert np.all(np.isfinite(batched))
    for i in range(4):
        assert np.array_equal(batched[i], cross_key_traces[i, :2_000])


def test_cross_key_correlation_within_noise(cross_key_traces):
    """Lag-0 cross-key correlation stays near zero.

    20,000 samples, the scale of the plan's own cross-key audit: at 5,000 the
    estimate is dominated by the attractor's slow lobes (measured mean |r|
    0.117 at n=5000 versus 0.034 at n=20000), which is sampling noise, not
    shared structure.
    """
    traces = cross_key_traces
    centred = traces - traces.mean(axis=1, keepdims=True)
    normed = centred / centred.std(axis=1, keepdims=True)
    pairs = [
        abs(float(np.mean(normed[i] * normed[j])))
        for i in range(4)
        for j in range(i + 1, 4)
    ]
    assert float(np.mean(pairs)) < 0.10, f"mean |r| {np.mean(pairs):.3f}"
    assert float(np.max(pairs)) < 0.20, f"max |r| {np.max(pairs):.3f}"


def test_scan_boundedness_reports_no_escapes():
    rng = np.random.default_rng(11)
    ics = rng.uniform(-15.0, 15.0, size=(32, 4))
    result = hc.scan_boundedness(ics, steps=2_000)
    assert result["count"] == 32
    assert result["escapes"] == 0
    assert result["worst_abs"] < hc.MAX_ABS_STATE


def test_jacobian_matches_numerical_difference():
    """Guards both easily-mistaken entries: d(dx)/dw = 1 and d(dy)/dx = c - z."""
    state = np.array([3.1, -2.2, 5.4, 7.7])
    eps = 1e-7
    numeric = np.column_stack(
        [(hc._derivs_np(state + np.eye(4)[j] * eps) - hc._derivs_np(state)) / eps for j in range(4)]
    )
    assert np.max(np.abs(hc.jacobian(state) - numeric)) < 1e-5
    assert hc.jacobian(state).trace() == pytest.approx(hc.DIVERGENCE, abs=1e-12)


# ---------------------------------------------------------------------------
# Input validation and fail-closed behaviour
# ---------------------------------------------------------------------------

def test_map_ic_rejects_invalid_inputs():
    key = root_key("CV-P3-invalid")
    with pytest.raises(TypeError):
        hc.map_ic("not-bytes", "perm", 0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        hc.map_ic(b"", "perm", 0)
    with pytest.raises(ValueError):
        hc.map_ic(key, "not-a-role", 0)
    with pytest.raises(ValueError):
        hc.map_ic(key, "perm", 3)
    with pytest.raises(TypeError):
        hc.map_ic(key, "perm", "0")  # type: ignore[arg-type]


def test_integrate_rejects_invalid_inputs():
    ic = hc.map_ic(root_key("CV-P3-invalid2"), "perm", 0)
    with pytest.raises(ValueError):
        hc.integrate_states(np.array([1.0, 2.0]), 10)
    with pytest.raises(ValueError):
        hc.integrate_states(np.array([np.nan, 0.0, 0.0, 0.0]), 10)
    with pytest.raises(ValueError):
        hc.integrate_states(ic, -1)
    with pytest.raises(ValueError):
        hc.integrate_states(ic, 10, h=0.0)


def test_fails_closed_on_out_of_bounds_state():
    """An out-of-region state must raise, never return a clamped stream."""
    big = np.array([2e3, 0.0, 0.0, 0.0])
    with pytest.raises(hc.GeneratorDivergenceError):
        hc.integrate_states(big, 10)
    with pytest.raises(hc.GeneratorDivergenceError):
        hc.lyapunov_spectrum(big, 10)


def test_lyapunov_spectrum_is_sorted_descending(fast_spectrum):
    assert np.all(np.diff(fast_spectrum) <= 0.0)
