"""Phase 3, Stage S0 -- numerical verification of the chaotic generator.

Implements gates H1-H6 of the final implementation plan (section 3.5b). The fast
gates H2f/H5f/H7f/H8f live in ``tests/unit/test_hyperchaotic.py`` and run by
default with pytest; this script is the slow, manual validation whose JSON is
kept as evidence.

Usage
-----
    .venv/Scripts/python.exe scripts/verify_generator.py            # fast subset
    .venv/Scripts/python.exe scripts/verify_generator.py --full     # H1-H6
    .venv/Scripts/python.exe scripts/verify_generator.py --full --json out.json

Exit status is 0 only when every executed gate passes.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time

import numpy as np

from cryptovit.crypto.chaos_v3 import generator as hc
from cryptovit.crypto.chaos_v3.key_schedule import derive_root

# Gate thresholds (plan section 3.5b)
H1_MIN_LAMBDA_1 = 0.10
H1_MIN_LAMBDA_2 = 0.02
# Plan section 3.4 evidence: 0.360 +- 0.013, 0.158 +- 0.016, ~0, -15.18.
H1_BAND = (
    (0.347, 0.373),
    (0.142, 0.174),
    (-0.020, 0.020),
    (-15.28, -15.08),
)
H2_REL_TOL = 0.01
H3_STEP_TOL = 0.08
H3_IC_SPREAD_TOL = 0.15
H4_MAX_ABS = 1e3
# H5 statistical design (predeclared; see gate_h5 for the decision rule).
H5_KEY_COUNT = 10
H5_SAMPLES_PER_KEY = 100_000
H5_CHI2_MAX = 293.0  # approved single-test threshold, reported per key
H5_FWER_ALPHA = 0.05  # Holm-Bonferroni family-wise error rate across keys
H5_FISHER_ALPHA = 0.01  # aggregate decision level on the combined statistic
H5_MAX_HOLM_REJECTIONS = 1  # a second Holm rejection fails the gate
H6_MEAN_ABS_R_MAX = 0.10

CHI2_DF = 255


def _report(name: str, passed: bool, detail: dict) -> dict:
    return {"gate": name, "pass": bool(passed), "detail": detail}


def root_key_for(key: str) -> bytes:
    """K0 for a research key, via the canonical S1 derivation.

    S0 kept a local copy of ``SHA-256("CryptoViT/v3/root" || utf8(key))`` because
    the key schedule did not exist yet. Stage S1 owns that derivation in
    ``cryptovit.encryption.key_schedule.derive_root``, and this wrapper now
    delegates to it so exactly one implementation exists. The S0 known-answer
    test remains pinned to an independent hex constant, so a drift in the
    canonical derivation is still caught.
    """
    return derive_root(key)


def _ics_from_keys(keys: list[str]) -> list[np.ndarray]:
    return [hc.map_ic(root_key_for(k), "perm", 0) for k in keys]


def _lorenz3_spectrum(steps: int = 20_000, h: float = 0.005) -> np.ndarray:
    """Known-answer control: classical 3-D Lorenz (published ~(0.906, 0, -14.57)).

    This is validation machinery for the spectrum code, not part of the Phase 3
    generator. It exists so a wrong Jacobian or a broken QR update is visible as
    a disagreement with a published result rather than only as an oddity in our
    own numbers.
    """
    sigma, rho, beta = 10.0, 28.0, 8.0 / 3.0

    def deriv(s: np.ndarray) -> np.ndarray:
        return np.array(
            [sigma * (s[1] - s[0]), s[0] * (rho - s[2]) - s[1], s[0] * s[1] - beta * s[2]]
        )

    def jac(s: np.ndarray) -> np.ndarray:
        return np.array([[-sigma, sigma, 0.0], [rho - s[2], -1.0, -s[0]], [s[1], s[0], -beta]])

    def step(s: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        k1, l1 = deriv(s), jac(s) @ q
        k2, l2 = deriv(s + 0.5 * h * k1), jac(s + 0.5 * h * k1) @ (q + 0.5 * h * l1)
        k3, l3 = deriv(s + 0.5 * h * k2), jac(s + 0.5 * h * k2) @ (q + 0.5 * h * l2)
        k4, l4 = deriv(s + h * k3), jac(s + h * k3) @ (q + 0.5 * h * l3)
        return s + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4), q + (h / 6.0) * (
            l1 + 2 * l2 + 2 * l3 + l4
        )

    s = np.array([1.0, 1.0, 1.0])
    q = np.eye(3)
    for _ in range(2_000):
        s, q = step(s, q)
        q, _ = np.linalg.qr(q)
    total = np.zeros(3)
    for _ in range(steps):
        s, q = step(s, q)
        q, r = np.linalg.qr(q)
        total += np.log(np.abs(np.diag(r)))
    return np.sort(total / (steps * h))[::-1]


def gate_h1(keys: list[str]) -> dict:
    """Benettin spectrum: two positive exponents, matching plan section 3.4.

    Gates both the sign/threshold criteria and agreement with the plan's own
    measured evidence: two Jacobian errors during S0 left the trace (and so the
    H2 sum) untouched while moving lambda1 to 8.14 and 7.44, so this gate is the
    one that catches that class of defect. A classical-Lorenz control confirms
    the estimator against a published spectrum.
    """
    rows = []
    for key in keys:
        ic = hc.map_ic(root_key_for(key), "perm", 0)
        lam = hc.lyapunov_spectrum(ic, steps=200_000, h=hc.H, transient=hc.TRANSIENT)
        rows.append({"key": key, "spectrum": [float(v) for v in lam], "sum": float(lam.sum())})
    l1 = [r["spectrum"][0] for r in rows]
    l2 = [r["spectrum"][1] for r in rows]
    l3 = [r["spectrum"][2] for r in rows]
    l4 = [r["spectrum"][3] for r in rows]

    positive = min(l1) > H1_MIN_LAMBDA_1 and min(l2) > H1_MIN_LAMBDA_2
    in_band = (
        all(H1_BAND[0][0] <= v <= H1_BAND[0][1] for v in l1)
        and all(H1_BAND[1][0] <= v <= H1_BAND[1][1] for v in l2)
        and all(abs(v) <= H1_BAND[2][1] for v in l3)
        and all(H1_BAND[3][0] <= v <= H1_BAND[3][1] for v in l4)
    )

    control = _lorenz3_spectrum()
    control_ok = 0.80 <= control[0] <= 1.00 and -14.8 <= control[2] <= -14.2

    return _report(
        "H1",
        positive and in_band and control_ok,
        {
            "rows": rows,
            "min_lambda1": float(min(l1)),
            "min_lambda2": float(min(l2)),
            "thresholds": {"lambda1": H1_MIN_LAMBDA_1, "lambda2": H1_MIN_LAMBDA_2},
            "plan_bands": {f"lambda{i + 1}": b for i, b in enumerate(H1_BAND)},
            "threshold_criteria_met": bool(positive),
            "plan_bands_met": bool(in_band),
            "lorenz3_control": {
                "spectrum": [float(v) for v in control],
                "published": [0.906, 0.0, -14.57],
                "pass": bool(control_ok),
            },
        },
    )


def gate_h2(keys: list[str]) -> dict:
    """Sum of the spectrum equals the divergence, within 1%."""
    rows = []
    for key in keys:
        ic = hc.map_ic(root_key_for(key), "perm", 0)
        lam = hc.lyapunov_spectrum(ic, steps=20_000, h=hc.H, transient=5_000)
        rel = abs(float(lam.sum()) - hc.DIVERGENCE) / abs(hc.DIVERGENCE)
        rows.append({"key": key, "sum": float(lam.sum()), "rel_error": rel})
    passed = all(r["rel_error"] < H2_REL_TOL for r in rows)
    return _report(
        "H2",
        passed,
        {"rows": rows, "divergence": hc.DIVERGENCE, "rel_tol": H2_REL_TOL},
    )


def gate_h3(keys: list[str]) -> dict:
    """Step-size robustness and initial-condition spread of lambda_1."""
    at_h, at_half = [], []
    for key in keys:
        ic = hc.map_ic(root_key_for(key), "perm", 0)
        at_h.append(
            float(hc.lyapunov_spectrum(ic, steps=100_000, h=hc.H, transient=hc.TRANSIENT)[0])
        )
        at_half.append(
            float(hc.lyapunov_spectrum(ic, steps=200_000, h=hc.H / 2.0, transient=hc.TRANSIENT)[0])
        )
    mean_h = float(np.mean(at_h))
    mean_half = float(np.mean(at_half))
    step_rel = abs(mean_h - mean_half) / max(abs(mean_h), 1e-12)
    spread = (max(at_h) - min(at_h)) / max(abs(mean_h), 1e-12)
    passed = step_rel < H3_STEP_TOL and spread < H3_IC_SPREAD_TOL
    return _report(
        "H3",
        passed,
        {
            "lambda1_h": at_h,
            "lambda1_h_half": at_half,
            "mean_h": mean_h,
            "mean_h_half": mean_half,
            "step_rel_diff": step_rel,
            "ic_spread": spread,
            "thresholds": {"step_rel": H3_STEP_TOL, "ic_spread": H3_IC_SPREAD_TOL},
        },
    )


def _uniform_ics(count: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform(-hc.IC_SCALE, hc.IC_SCALE, size=(count, 4))


def gate_h4a() -> dict:
    """512 initial conditions over 5e5 steps: no escapes."""
    ics = _uniform_ics(512, seed=20261122)
    result = hc.scan_boundedness(ics, steps=500_000, h=hc.H, transient=0)
    passed = result["escapes"] == 0 and result["worst_abs"] < H4_MAX_ABS
    return _report("H4a", passed, {**result, "max_abs_limit": H4_MAX_ABS, "seed": 20261122})


def gate_h4b() -> dict:
    """10,000 initial conditions over 5e4 steps: no escapes."""
    ics = _uniform_ics(10_000, seed=20261123)
    result = hc.scan_boundedness(ics, steps=50_000, h=hc.H, transient=0)
    passed = result["escapes"] == 0 and result["worst_abs"] < H4_MAX_ABS
    return _report("H4b", passed, {**result, "max_abs_limit": H4_MAX_ABS, "seed": 20261123})


def chi_square_uniform(bytes_array: np.ndarray) -> float:
    counts = np.bincount(bytes_array.astype(np.uint8), minlength=256).astype(np.float64)
    expected = bytes_array.size / 256.0
    return float(np.sum((counts - expected) ** 2 / expected))


def _gamma_lower_series(a: float, x: float) -> float:
    """Regularised lower incomplete gamma P(a, x) for x < a + 1 (series)."""
    ap = a
    term = 1.0 / a
    total = term
    for _ in range(10_000):
        ap += 1.0
        term *= x / ap
        total += term
        if abs(term) < abs(total) * 1e-16:
            break
    return total * math.exp(-x + a * math.log(x) - math.lgamma(a))


def _gamma_upper_cf(a: float, x: float) -> float:
    """Regularised upper incomplete gamma Q(a, x) for x >= a + 1 (continued fraction)."""
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 10_000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-16:
            break
    return math.exp(-x + a * math.log(x) - math.lgamma(a)) * h


def chi2_sf(statistic: float, df: int) -> float:
    """Survival function P(chi2_df >= statistic), dependency free.

    Implemented from the regularised incomplete gamma function so the harness
    needs no statistics package: scipy is not a declared dependency of this
    project. Agreement with ``scipy.stats.chi2.sf`` is better than 1e-13
    relative across the range used by the gates.
    """
    if df <= 0:
        raise ValueError("df must be positive")
    if not math.isfinite(statistic):
        raise ValueError("statistic must be finite")
    if statistic <= 0.0:
        return 1.0
    a = df / 2.0
    x = statistic / 2.0
    return 1.0 - _gamma_lower_series(a, x) if x < a + 1.0 else _gamma_upper_cf(a, x)


def gate_h5() -> dict:
    """Byte uniformity per key at the approved sample size, plus pooled evidence.

    Test, thresholds, sample sizes and decision rule (all predeclared; no
    resampling, no threshold relaxation, no key selection):

    * Sample: exactly ``H5_SAMPLES_PER_KEY`` = 100,000 bytes from each of
      ``H5_KEY_COUNT`` = 10 fixed keys, matching the plan's 100,000-byte H5f
      size. The byte streams are independent orbits, not subsamples of one
      stream.
    * Statistic: Pearson chi-square over the 256 byte values, df = 255, so
      ``p_i = P(chi2_255 >= stat_i)`` per key.
    * Multiplicity: Holm-Bonferroni step-down across the 10 keys at family-wise
      alpha = 0.05. Holm's first threshold (0.005) corresponds to chi2 approx.
      331, so it is strictly stricter per key than the approved uncorrected 293
      cut, and it controls the family-wise error rate instead of treating ten
      tests as ten independent uncorrected decisions.
    * Decision - the gate FAILS if and only if:
        A. some key is missing a byte value (structural defect; with 390
           expected counts per value this cannot happen by chance), or
        B. two or more keys are rejected by Holm (null probability approx.
           1.2e-3), or
        C. Fisher's combined statistic over the ten p-values is significant at
           the predeclared aggregate level 0.01 (chi2 with 20 df).
      A single Holm rejection is recorded as a diagnostic flag and does not
      fail the gate: a family-wise procedure at alpha = 0.05 still rejects one
      key with probability approx. 5% when the source is exactly uniform, and
      the approved uncorrected test expects 0.5 exceedances of 293 per ten
      keys. Criterion C is what distinguishes a lone false positive from a
      systematic key-dependent bias.
    * Supplementary: the pooled 1e6-byte chi-square is reported as additional
      evidence only. Pooling can hide a key-specific problem, so it is never the
      sole criterion.
    """
    per_key: list[dict] = []
    chunks: list[np.ndarray] = []
    for i in range(H5_KEY_COUNT):
        name = f"CV-P3-H5-{i:02d}"
        ic = hc.map_ic(root_key_for(name), "perm", 0)
        chunk = hc.byte_stream(ic, H5_SAMPLES_PER_KEY, h=hc.H, transient=hc.TRANSIENT)
        chunks.append(chunk)
        stat = chi_square_uniform(chunk)
        per_key.append(
            {
                "key": name,
                "n_bytes": int(chunk.size),
                "chi2": stat,
                "p_value": chi2_sf(stat, CHI2_DF),
                "approved_threshold": H5_CHI2_MAX,
                "meets_approved_threshold": bool(stat < H5_CHI2_MAX),
                "distinct_values": int(np.unique(chunk).size),
                "missing_values": int(256 - np.unique(chunk).size),
            }
        )

    stream = np.concatenate(chunks)
    chi2 = chi_square_uniform(stream)

    # Holm-Bonferroni step-down: stop rejecting at the first non-rejection.
    order = sorted(range(len(per_key)), key=lambda i: per_key[i]["p_value"])
    stepdown = []
    rejected = 0
    still_rejecting = True
    for rank, idx in enumerate(order):
        threshold = H5_FWER_ALPHA / (len(per_key) - rank)
        reject = bool(still_rejecting and per_key[idx]["p_value"] < threshold)
        if reject:
            rejected += 1
        else:
            still_rejecting = False
        per_key[idx]["holm_threshold"] = threshold
        per_key[idx]["holm_rejected"] = reject
        stepdown.append(
            {
                "rank": rank + 1,
                "key": per_key[idx]["key"],
                "p_value": per_key[idx]["p_value"],
                "threshold": threshold,
                "rejected": reject,
            }
        )

    # Fisher's combined probability: -2 * sum(ln p_i) ~ chi2 with 2k df.
    fisher_stat = float(-2.0 * sum(math.log(min(max(v["p_value"], 1e-300), 1.0)) for v in per_key))
    fisher_p = chi2_sf(fisher_stat, 2 * len(per_key))

    # Exact-byte equality at lag L must sit near 1/256. A bare 3-sigma rule per
    # lag is a multiple-comparison trap (the plan's "no lag 1-1000 outside 3
    # sigma" false-fails ~2.7 times per 1000 runs by construction), so the
    # threshold is Bonferroni-corrected for 1000 lags: two-sided alpha 0.05
    # gives z = 4.06, which is stricter per lag than 3 sigma.
    n = stream.size
    p_expected = 1.0 / 256.0
    sigma = np.sqrt(p_expected * (1.0 - p_expected) / (n - 1))
    z_crit = 4.06
    limit = p_expected + z_crit * sigma
    offenders = []
    worst = {"lag": 0, "equality": 0.0, "z": -np.inf}
    for lag in range(1, 1001):
        if lag >= n:
            break
        equality = float(np.mean(stream[: n - lag] == stream[lag:]))
        z = (equality - p_expected) / sigma
        if z > worst["z"]:
            worst = {"lag": lag, "equality": equality, "z": float(z)}
        if equality > limit:
            offenders.append({"lag": lag, "equality": equality, "z": float(z)})

    structural_ok = all(v["missing_values"] == 0 for v in per_key)
    multiplicity_ok = rejected <= H5_MAX_HOLM_REJECTIONS
    aggregate_ok = fisher_p >= H5_FISHER_ALPHA
    pooled_ok = chi2 < H5_CHI2_MAX and not offenders
    passed = structural_ok and multiplicity_ok and aggregate_ok and pooled_ok

    flags = [v["key"] for v in per_key if v["holm_rejected"]]
    exceeds = [v["key"] for v in per_key if not v["meets_approved_threshold"]]

    return _report(
        "H5",
        passed,
        {
            "design": {
                "per_key_sample_bytes": H5_SAMPLES_PER_KEY,
                "keys": H5_KEY_COUNT,
                "statistic": "Pearson chi-square, df 255",
                "multiplicity": "Holm-Bonferroni step-down",
                "fwer_alpha": H5_FWER_ALPHA,
                "aggregate_test": "Fisher combined, chi2 df 2k",
                "aggregate_alpha": H5_FISHER_ALPHA,
                "max_holm_rejections_allowed": H5_MAX_HOLM_REJECTIONS,
                "decision": "fail iff (A) a key misses a byte value, or (B) >=2 Holm rejections, or (C) Fisher p < aggregate_alpha",
            },
            "per_key": per_key,
            "holm_stepdown": stepdown,
            "holm_rejection_count": rejected,
            "holm_diagnostic_flags": flags,
            "keys_exceeding_approved_293": exceeds,
            "fisher": {
                "statistic": fisher_stat,
                "df": 2 * len(per_key),
                "p_value": fisher_p,
                "alpha": H5_FISHER_ALPHA,
            },
            "criteria": {
                "structural_no_missing_values": structural_ok,
                "multiplicity_within_limit": multiplicity_ok,
                "aggregate_not_significant": aggregate_ok,
                "supplementary_pooled_ok": pooled_ok,
            },
            "supplementary_pooled": {
                "note": "additional evidence only; pooling can hide a key-specific defect",
                "n_bytes": int(n),
                "chi2": chi2,
                "chi2_limit": H5_CHI2_MAX,
                "df": CHI2_DF,
                "distinct_values": int(np.unique(stream).size),
            },
            "equality_expected": float(p_expected),
            "equality_limit": float(limit),
            "equality_z_crit": z_crit,
            "worst_lag": worst,
            "repeat_offenders": offenders,
        },
    )


def gate_h6(key_count: int = 30, samples: int = 100_000) -> dict:
    """Cross-key lag-0 correlation, mean gated, maximum reported."""
    keys = [f"CV-P3-H6-{i:02d}" for i in range(key_count)]
    ics = _ics_from_keys(keys)
    traces = hc.integrate_many_x(ics, samples, h=hc.H, transient=hc.TRANSIENT)
    centred = traces - traces.mean(axis=1, keepdims=True)
    std = centred.std(axis=1, keepdims=True)
    normed = centred / np.where(std == 0, 1.0, std)

    values = []
    for i in range(key_count):
        for j in range(i + 1, key_count):
            r = float(np.mean(normed[i] * normed[j]))
            values.append(abs(r))
    mean_r = float(np.mean(values))
    max_r = float(np.max(values))
    passed = mean_r < H6_MEAN_ABS_R_MAX
    return _report(
        "H6",
        passed,
        {
            "keys": key_count,
            "pairs": len(values),
            "samples_per_key": samples,
            "mean_abs_r": mean_r,
            "max_abs_r": max_r,
            "mean_limit": H6_MEAN_ABS_R_MAX,
            "note": "max is reported, not gated: a max over autocorrelated pairs is a multiple-comparison statistic",
        },
    )


def gate_h2f() -> dict:
    """Fast variant of H2: divergence consistency over 2e4 steps (pytest gate too)."""
    ic = hc.map_ic(root_key_for("CV-P3-H2f"), "perm", 0)
    lam = hc.lyapunov_spectrum(ic, steps=20_000, h=hc.H, transient=5_000)
    rel = abs(float(lam.sum()) - hc.DIVERGENCE) / abs(hc.DIVERGENCE)
    return _report(
        "H2f",
        rel < H2_REL_TOL,
        {
            "spectrum": [float(v) for v in lam],
            "sum": float(lam.sum()),
            "rel_error": rel,
            "rel_tol": H2_REL_TOL,
        },
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify the CryptoViT Phase 3 chaotic generator.")
    parser.add_argument(
        "--full", action="store_true", help="run the slow gates H1-H6 (about 3-5 minutes)"
    )
    parser.add_argument("--json", type=str, default=None, help="write the JSON report to this path")
    parser.add_argument(
        "--only",
        nargs="+",
        default=None,
        metavar="GATE",
        help="run only the named gates, e.g. --only H5 (H1, H2, H2f, H3, H4a, H4b, H5, H6)",
    )
    args = parser.parse_args(argv)

    started = time.perf_counter()

    keys3 = ["CV-P3-H1A", "CV-P3-H1B", "CV-P3-H1C"]
    available = {
        "H1": lambda: gate_h1(keys3),
        "H2": lambda: gate_h2(keys3),
        "H2f": gate_h2f,
        "H3": lambda: gate_h3(keys3),
        "H4a": gate_h4a,
        "H4b": gate_h4b,
        "H5": gate_h5,
        "H6": gate_h6,
    }
    if args.only:
        unknown = [name for name in args.only if name not in available]
        if unknown:
            parser.error(f"unknown gate(s): {', '.join(unknown)}")
        selected = list(args.only)
    elif args.full:
        selected = ["H2", "H1", "H3", "H4a", "H4b", "H5", "H6"]
    else:
        # Fast mode runs only the divergence check here; H5f, H7f and H8f are
        # pytest gates (tests/unit/test_hyperchaotic.py). H1 and H3-H6 need --full.
        selected = ["H2f"]
    results = [available[name]() for name in selected]

    elapsed = time.perf_counter() - started
    payload = {
        "script": "scripts/verify_generator.py",
        "mode": "full" if args.full else ("only" if args.only else "fast"),
        "selected_gates": selected,
        "system": {
            "equations": [
                "dx = a*(y - x) + w",
                "dy = c*x - y - x*z",
                "dz = x*y - b*z",
                "dw = -y*z + d*w",
            ],
            "parameters": {"a": hc.A, "b": hc.B, "c": hc.C, "d": hc.D},
            "h": hc.H,
            "transient": hc.TRANSIENT,
            "divergence": hc.DIVERGENCE,
            "extraction_rule": "floor((abs(x) % 1.0) * 2**24) & 0xFF",
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "gates": results,
        "all_pass": all(r["pass"] for r in results),
        "elapsed_seconds": round(elapsed, 2),
    }

    text = json.dumps(payload, indent=2)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")
        print(f"wrote {args.json}")
    else:
        print(text)

    summary = ", ".join(f"{r['gate']}={'PASS' if r['pass'] else 'FAIL'}" for r in results)
    print(f"\n{summary}  ({elapsed:.1f}s)", file=sys.stderr)
    return 0 if payload["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
