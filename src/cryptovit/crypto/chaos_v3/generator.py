"""cryptovit/crypto/chaos_v3/generator.py
========================================
Phase 3 (S0) chaotic source for the `cv_chaos_v3` transform.

System (plan §3.1)
------------------
    dx/dt = a (y - x) + w
    dy/dt = c x - y - x z
    dz/dt = x y - b z
    dw/dt = - y z + d w

    a = 10,  b = 8/3,  c = 28,  d = -1

The linear feedback term enters ``dx`` (not ``dy``). That placement is
load-bearing: adding ``w`` to ``dy`` instead removes both positive Lyapunov
exponents (measured, plan §3.4).

    div f = -a - 1 - b + d = -14.6666... = -44/3

Integration (plan §3.2)
-----------------------
Classical RK4 on the coupled state system, ``h = 0.005``, ``float64``
throughout, 2000 transient steps discarded. Fifteen domain-separated orbits
per key (3 channels x {perm, rule, dnakey, ks_row, ks_col}), 256 samples each.

Fails closed: any non-finite state, or ``max|s| > 1e3``, raises
:class:`GeneratorDivergenceError`. A partial or clamped stream is never
returned.

Byte extraction (plan §3.6) -- the single normative rule
--------------------------------------------------------
    u = abs(x) % 1.0                      # non-negative fractional part
    byte = int(floor(u * 2**24)) & 0xFF

Signed fractional parts (``np.modf``, ``x - int(x)``, ``uint8(frac * 256)``)
are forbidden: they differ on roughly half of all samples for negative ``x``.

Scope note
----------
This module is a keystream source for a research transform. It is not a
cryptosystem, and it provides no confidentiality, authentication or semantic
security. Chaos is not cryptography.
"""

from __future__ import annotations

import hashlib
import hmac
from typing import Iterable

import numpy as np

# ---------------------------------------------------------------------------
# Pinned system constants (plan §3.1, §3.2)
# ---------------------------------------------------------------------------

A: float = 10.0
B: float = 8.0 / 3.0
C: float = 28.0
D: float = -1.0

H: float = 0.005
TRANSIENT: int = 2000

IC_SCALE: float = 15.0
MAX_ABS_STATE: float = 1e3

ROLES: tuple[str, ...] = ("perm", "rule", "dnakey", "ks_row", "ks_col")
CHANNELS: tuple[int, ...] = (0, 1, 2)

#: Sum of the Lyapunov exponents, which equals -div(f).
DIVERGENCE: float = -A - 1.0 - B + D

_BYTE_SCALE: int = 1 << 24
_U64_MAX: int = (1 << 64) - 1


class GeneratorDivergenceError(RuntimeError):
    """Raised when the trajectory leaves the bounded attractor or goes non-finite."""


# ---------------------------------------------------------------------------
# Vector field
# ---------------------------------------------------------------------------


def derivatives(x: float, y: float, z: float, w: float) -> tuple[float, float, float, float]:
    """Return (dx, dy, dz, dw) for one state."""
    return (
        A * (y - x) + w,
        C * x - y - x * z,
        x * y - B * z,
        -y * z + D * w,
    )


def _derivatives_batch(states: np.ndarray) -> np.ndarray:
    """Vectorised derivative for an (M, 4) float64 array."""
    x = states[:, 0]
    y = states[:, 1]
    z = states[:, 2]
    w = states[:, 3]
    out = np.empty_like(states)
    out[:, 0] = A * (y - x) + w
    out[:, 1] = C * x - y - x * z
    out[:, 2] = x * y - B * z
    out[:, 3] = -y * z + D * w
    return out


def jacobian(state: np.ndarray) -> np.ndarray:
    """Analytic Jacobian at ``state`` (4,). Used by the Lyapunov diagnostics.

    Two entries are easy to get wrong and both leave the trace unaffected, so
    gate H2 (the sum of exponents) cannot detect them -- only H1 can:

    * row 0 is ``[-a, a, 0, 1]``, because the feedback ``w`` enters ``dx``;
    * row 1 column 0 is ``c - z``, not ``c``, because ``dy = c x - y - x z``
      differentiates to ``c - z`` with respect to ``x``.
    """
    x, y, z, _ = np.asarray(state, dtype=np.float64)
    return np.array(
        [
            [-A, A, 0.0, 1.0],
            [C - z, -1.0, -x, 0.0],
            [y, x, -B, 0.0],
            [0.0, -z, -y, D],
        ],
        dtype=np.float64,
    )


def _rk4_scalar(
    x: float, y: float, z: float, w: float, h: float
) -> tuple[float, float, float, float]:
    """One classical RK4 step, pure-Python float64 (fast path for single orbits)."""
    k1x, k1y, k1z, k1w = derivatives(x, y, z, w)
    k2x, k2y, k2z, k2w = derivatives(
        x + 0.5 * h * k1x, y + 0.5 * h * k1y, z + 0.5 * h * k1z, w + 0.5 * h * k1w
    )
    k3x, k3y, k3z, k3w = derivatives(
        x + 0.5 * h * k2x, y + 0.5 * h * k2y, z + 0.5 * h * k2z, w + 0.5 * h * k2w
    )
    k4x, k4y, k4z, k4w = derivatives(x + h * k3x, y + h * k3y, z + h * k3z, w + h * k3w)
    sixth = h / 6.0
    return (
        x + sixth * (k1x + 2.0 * k2x + 2.0 * k3x + k4x),
        y + sixth * (k1y + 2.0 * k2y + 2.0 * k3y + k4y),
        z + sixth * (k1z + 2.0 * k2z + 2.0 * k3z + k4z),
        w + sixth * (k1w + 2.0 * k2w + 2.0 * k3w + k4w),
    )


def rk4_step(state: np.ndarray, h: float = H) -> np.ndarray:
    """One classical RK4 step on a (4,) state."""
    s = np.asarray(state, dtype=np.float64)
    if s.shape != (4,):
        raise ValueError(f"state must have shape (4,), got {s.shape}")
    _require_positive_step(h)
    k1 = _derivs_np(s)
    k2 = _derivs_np(s + 0.5 * h * k1)
    k3 = _derivs_np(s + 0.5 * h * k2)
    k4 = _derivs_np(s + h * k3)
    return s + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def _derivs_np(s: np.ndarray) -> np.ndarray:
    x, y, z, w = s
    return np.array(
        [A * (y - x) + w, C * x - y - x * z, x * y - B * z, -y * z + D * w],
        dtype=np.float64,
    )


def rk4_state_and_tangent(
    state: np.ndarray, tangent: np.ndarray, h: float = H
) -> tuple[np.ndarray, np.ndarray]:
    """RK4 on the coupled (state, tangent) system.

    The tangent is propagated with the same RK4 stages as the state, i.e. it is
    the linearisation of the *discrete* RK4 map. A first-order update
    ``Q <- (I + h J) Q`` is not accurate here, because the most negative exponent
    implies a per-step contraction near ``e**-0.075`` and the error shows up as
    spurious positive exponents.
    """
    s = np.asarray(state, dtype=np.float64)
    q = np.asarray(tangent, dtype=np.float64)
    if s.shape != (4,) or q.shape != (4, 4):
        raise ValueError("expected state (4,) and tangent (4, 4)")
    _require_positive_step(h)

    k1 = _derivs_np(s)
    l1 = jacobian(s) @ q
    s2 = s + 0.5 * h * k1
    k2 = _derivs_np(s2)
    l2 = jacobian(s2) @ (q + 0.5 * h * l1)
    s3 = s + 0.5 * h * k2
    k3 = _derivs_np(s3)
    l3 = jacobian(s3) @ (q + 0.5 * h * l2)
    s4 = s + h * k3
    k4 = _derivs_np(s4)
    l4 = jacobian(s4) @ (q + h * l3)

    new_state = s + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    new_tangent = q + (h / 6.0) * (l1 + 2.0 * l2 + 2.0 * l3 + l4)
    return new_state, new_tangent


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _require_positive_step(h: float) -> None:
    if not isinstance(h, (int, float)) or isinstance(h, bool):
        raise TypeError(f"h must be a real number, got {type(h).__name__}")
    if not np.isfinite(h) or h <= 0.0:
        raise ValueError(f"h must be finite and positive, got {h!r}")


def _require_count(value: int, name: str, allow_zero: bool = True) -> None:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if value < 0 or (value == 0 and not allow_zero):
        raise ValueError(
            f"{name} must be {'non-negative' if allow_zero else 'positive'}, got {value}"
        )


def _check_state(state: np.ndarray, which: str = "state") -> tuple[float, float, float, float]:
    s = np.asarray(state, dtype=np.float64)
    if s.shape != (4,):
        raise ValueError(f"{which} must have shape (4,), got {s.shape}")
    if not np.all(np.isfinite(s)):
        raise ValueError(f"{which} must be finite")
    if float(np.max(np.abs(s))) > MAX_ABS_STATE:
        raise GeneratorDivergenceError(
            f"{which} exceeds the boundedness limit {MAX_ABS_STATE:g}: max|s|={float(np.max(np.abs(s))):g}"
        )
    return (float(s[0]), float(s[1]), float(s[2]), float(s[3]))


# ---------------------------------------------------------------------------
# Initial conditions (plan §3.3)
# ---------------------------------------------------------------------------


def map_ic(root_key: bytes, role: str, channel: int) -> np.ndarray:
    """Derive the initial state for one (role, channel) orbit of a key.

    ``seed = HMAC-SHA256(K0, "orbit" || role || byte(channel))``
    ``d    = SHA-256(seed)[:32]``
    ``IC_j = (u64(d[8j:8j+8]) / (2**64 - 1)) * 2 * 15 - 15``

    All 256 bits of ``root_key`` enter through HMAC, so two keys sharing a long
    prefix still produce different orbits. The result lies in ``[-15, 15]**4``.
    """
    if not isinstance(root_key, (bytes, bytearray)):
        raise TypeError(f"root_key must be bytes, got {type(root_key).__name__}")
    root_key = bytes(root_key)
    if len(root_key) == 0:
        raise ValueError("root_key must not be empty")
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}, got {role!r}")
    if not isinstance(channel, (int, np.integer)) or isinstance(channel, bool):
        raise TypeError(f"channel must be an integer, got {type(channel).__name__}")
    if int(channel) not in CHANNELS:
        raise ValueError(f"channel must be in {CHANNELS}, got {channel!r}")

    message = b"orbit" + role.encode("ascii") + bytes([int(channel)])
    seed = hmac.new(root_key, message, hashlib.sha256).digest()
    digest = hashlib.sha256(seed).digest()

    components = [
        (int.from_bytes(digest[8 * i : 8 * i + 8], "big") / _U64_MAX) * 2.0 * IC_SCALE - IC_SCALE
        for i in range(4)
    ]
    ic = np.array(components, dtype=np.float64)

    # The origin is a fixed point; never start there.
    if np.all(np.abs(ic) < 1e-10):
        ic = ic + 1.0
    return ic


# ---------------------------------------------------------------------------
# Integration
# ---------------------------------------------------------------------------


def integrate_states(
    ic: np.ndarray,
    n: int,
    h: float = H,
    transient: int = TRANSIENT,
) -> np.ndarray:
    """Integrate one orbit and return the ``n`` post-transient states, shape (n, 4)."""
    x, y, z, w = _check_state(ic, "ic")
    _require_count(n, "n")
    _require_count(transient, "transient")
    _require_positive_step(h)

    for _ in range(transient):
        x, y, z, w = _rk4_scalar(x, y, z, w, h)
        if not (
            -MAX_ABS_STATE <= x <= MAX_ABS_STATE
            and -MAX_ABS_STATE <= y <= MAX_ABS_STATE
            and -MAX_ABS_STATE <= z <= MAX_ABS_STATE
            and -MAX_ABS_STATE <= w <= MAX_ABS_STATE
        ):
            raise GeneratorDivergenceError(
                f"trajectory left the bounded region during the transient: {(x, y, z, w)}"
            )

    states = np.empty((n, 4), dtype=np.float64)
    for i in range(n):
        x, y, z, w = _rk4_scalar(x, y, z, w, h)
        if not (
            -MAX_ABS_STATE <= x <= MAX_ABS_STATE
            and -MAX_ABS_STATE <= y <= MAX_ABS_STATE
            and -MAX_ABS_STATE <= z <= MAX_ABS_STATE
            and -MAX_ABS_STATE <= w <= MAX_ABS_STATE
        ):
            raise GeneratorDivergenceError(
                f"trajectory left the bounded region at sample {i}: {(x, y, z, w)}"
            )
        states[i, 0] = x
        states[i, 1] = y
        states[i, 2] = z
        states[i, 3] = w
    return states


def integrate_x(
    ic: np.ndarray,
    n: int,
    h: float = H,
    transient: int = TRANSIENT,
) -> np.ndarray:
    """Convenience wrapper returning only the ``x`` component, shape (n,)."""
    return integrate_states(ic, n, h=h, transient=transient)[:, 0]


def integrate_many_x(
    ics: Iterable[np.ndarray],
    n: int,
    h: float = H,
    transient: int = TRANSIENT,
) -> np.ndarray:
    """Integrate several orbits in lockstep and return their ``x`` traces, shape (M, n).

    Used by the cross-key correlation diagnostic. Raises if any orbit leaves the
    bounded region, so a corrupted stream is never returned.
    """
    states = np.asarray(list(ics), dtype=np.float64)
    if states.ndim != 2 or states.shape[1] != 4:
        raise ValueError(f"ics must be an (M, 4) array, got shape {states.shape}")
    if states.shape[0] == 0:
        raise ValueError("ics must contain at least one initial condition")
    if not np.all(np.isfinite(states)):
        raise ValueError("ics must be finite")
    if float(np.max(np.abs(states))) > MAX_ABS_STATE:
        raise GeneratorDivergenceError("an initial condition exceeds the boundedness limit")
    _require_count(n, "n")
    _require_count(transient, "transient")
    _require_positive_step(h)

    for _ in range(transient):
        states = _rk4_batch_step(states, h)
        if float(np.max(np.abs(states))) > MAX_ABS_STATE:
            raise GeneratorDivergenceError(
                "a trajectory left the bounded region during the transient"
            )

    out = np.empty((states.shape[0], n), dtype=np.float64)
    for i in range(n):
        states = _rk4_batch_step(states, h)
        if float(np.max(np.abs(states))) > MAX_ABS_STATE:
            raise GeneratorDivergenceError(f"a trajectory left the bounded region at sample {i}")
        out[:, i] = states[:, 0]
    return out


def _rk4_batch_step(states: np.ndarray, h: float) -> np.ndarray:
    k1 = _derivatives_batch(states)
    k2 = _derivatives_batch(states + 0.5 * h * k1)
    k3 = _derivatives_batch(states + 0.5 * h * k2)
    k4 = _derivatives_batch(states + h * k3)
    return states + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def scan_boundedness(
    ics: np.ndarray,
    steps: int,
    h: float = H,
    transient: int = 0,
) -> dict:
    """Check that a batch of initial conditions stays bounded.

    Returns ``{"count", "escapes", "worst_abs", "steps"}``. An escaped trajectory
    is counted once and then frozen (set to NaN) so the remaining ones continue.
    This is a diagnostic for gate H4 and does not produce streams.
    """
    states = np.asarray(ics, dtype=np.float64)
    if states.ndim != 2 or states.shape[1] != 4:
        raise ValueError(f"ics must be an (M, 4) array, got shape {states.shape}")
    if not np.all(np.isfinite(states)):
        raise ValueError("ics must be finite")
    _require_count(steps, "steps")
    _require_count(transient, "transient")
    _require_positive_step(h)

    for _ in range(transient):
        states = _rk4_batch_step(states, h)

    escapes = 0
    worst = 0.0
    for _ in range(steps):
        states = _rk4_batch_step(states, h)
        alive = ~np.isnan(states[:, 0])
        if not np.any(alive):
            break
        peak = np.max(np.abs(states[alive]), axis=1)
        worst = max(worst, float(peak.max()))
        blown = alive.copy()
        blown[alive] = peak > MAX_ABS_STATE
        if np.any(blown):
            escapes += int(np.count_nonzero(blown))
            states[blown] = np.nan
    return {
        "count": int(states.shape[0]),
        "escapes": escapes,
        "worst_abs": worst,
        "steps": int(steps),
    }


# ---------------------------------------------------------------------------
# Lyapunov spectrum (gate support: H1, H2, H2f, H3)
# ---------------------------------------------------------------------------


def lyapunov_spectrum(
    ic: np.ndarray,
    steps: int,
    h: float = H,
    transient: int = TRANSIENT,
) -> np.ndarray:
    """Full Lyapunov spectrum by Benettin's method with per-step QR re-orthonormalisation.

    Returns four exponents in decreasing order. ``sum(spectrum)`` must equal
    :data:`DIVERGENCE`; the fast gate H2f checks exactly that.
    """
    state = np.asarray(ic, dtype=np.float64)
    if state.shape != (4,):
        raise ValueError(f"ic must have shape (4,), got {state.shape}")
    if not np.all(np.isfinite(state)):
        raise ValueError("ic must be finite")
    _require_count(steps, "steps", allow_zero=False)
    _require_count(transient, "transient")
    _require_positive_step(h)

    for _ in range(transient):
        state = rk4_step(state, h)
        if float(np.max(np.abs(state))) > MAX_ABS_STATE:
            raise GeneratorDivergenceError(
                "trajectory left the bounded region during the transient"
            )

    tangent = np.eye(4, dtype=np.float64)
    accumulated = np.zeros(4, dtype=np.float64)
    for _ in range(steps):
        state, tangent = rk4_state_and_tangent(state, tangent, h)
        if float(np.max(np.abs(state))) > MAX_ABS_STATE:
            raise GeneratorDivergenceError(
                "trajectory left the bounded region during the spectrum run"
            )
        tangent, qr = np.linalg.qr(tangent)
        diagonal = np.diag(qr).copy()
        diagonal[np.abs(diagonal) < 1e-300] = 1e-300
        accumulated += np.log(np.abs(diagonal))

    exponents = accumulated / (steps * h)
    return np.sort(exponents)[::-1]


# ---------------------------------------------------------------------------
# Byte extraction and streams (plan §3.6)
# ---------------------------------------------------------------------------


def sample_to_byte(value: float) -> int:
    """Map one sample to a byte. This is the only permitted extraction rule.

        u    = abs(x) % 1.0
        byte = floor(u * 2**24) & 0xFF

    Signed fractional parts are forbidden; they select a different byte for
    roughly half of all negative samples.
    """
    x = float(value)
    if not np.isfinite(x):
        raise ValueError(f"sample must be finite, got {x!r}")
    u = abs(x) % 1.0
    return int(np.floor(u * _BYTE_SCALE)) & 0xFF


def byte_stream(
    ic: np.ndarray,
    n: int,
    h: float = H,
    transient: int = TRANSIENT,
) -> np.ndarray:
    """Integrate one orbit and return ``n`` extracted bytes as uint8."""
    return np.array(
        [sample_to_byte(v) for v in integrate_x(ic, n, h=h, transient=transient)],
        dtype=np.uint8,
    )


def uint32_stream(
    ic: np.ndarray,
    n_words: int,
    h: float = H,
    transient: int = TRANSIENT,
) -> np.ndarray:
    """Return ``n_words`` uint32 words packed little-endian from 4 bytes each.

    ``word[k] = b[4k] | b[4k+1] << 8 | b[4k+2] << 16 | b[4k+3] << 24``

    The caller decides how many words it needs, so the primitive is not capped
    at the 256 samples of one default orbit. Consumers (Fisher-Yates) must still
    supply enough draws; see the S1 note in the S0 completion report.
    """
    _require_count(n_words, "n_words")
    raw = byte_stream(ic, 4 * n_words, h=h, transient=transient).astype(np.uint32)
    if n_words == 0:
        return np.empty(0, dtype=np.uint32)
    words = (
        raw[0::4]
        | (raw[1::4] << np.uint32(8))
        | (raw[2::4] << np.uint32(16))
        | (raw[3::4] << np.uint32(24))
    )
    return words.astype(np.uint32)


# ---------------------------------------------------------------------------
# Convenience: the fifteen orbits of one key
# ---------------------------------------------------------------------------


def key_orbits(root_key: bytes) -> dict[tuple[str, int], np.ndarray]:
    """Return ``{(role, channel): initial_state}`` for the fifteen orbits of a key."""
    return {
        (role, channel): map_ic(root_key, role, channel) for channel in CHANNELS for role in ROLES
    }
