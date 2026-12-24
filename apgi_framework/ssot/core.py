"""Canonical APGI SSOT v1.2 equations and the 15-step single-scale pipeline.

Every other module in this package that computes a drive, a propensity, a threshold
update or a hazard calls the functions here, so there is one implementation of each
equation. The EQ-* identifiers are those of the APGI Single Source of Truth v1.2.

The functions accept floats or NumPy arrays (element-wise). ``core_step`` works on
scalars and is checked step by step against the 50-digit golden trajectories in
``tests/data/ssot_v1_2/golden_vectors.json``.

Time is in seconds. ``AU`` is the arbitrary unit of S and theta.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.special import expit

SSOT_VERSION = "1.2"

#: E|z| for z ~ N(0, 1); subtracting it centers the drive (EQ-EXCESS-1).
M0: float = math.sqrt(2.0 / math.pi)
EPS_STAB: float = 1e-8
THETA_FLOOR: float = 0.0
PI_MIN: float = 0.1
PI_MAX: float = 10.0
#: Largest admissible |gamma_NE| * g_NE (EQ-NE-1).
NE_BOUND: float = 0.5
#: Bounds of the somatic-marker estimate M-hat (EQ-SM-1).
M_HAT_BOUND: float = 2.0
#: Canonical range of beta_SM.
BETA_SM_RANGE: Tuple[float, float] = (0.1, 1.2)
#: Regime labels for theta_0. theta may leave this band; it is never clipped to it.
THETA0_BAND: Tuple[float, float] = (0.25, 0.85)

K_B: float = 1.380649e-23  # J/K, exact (SI 2019)
T_ENV: float = 310.0  # K
DG_ATP: float = 8.3e-20  # J per ATP molecule
#: Registered retirement band for kappa (ATP/bit). A decision band, not an estimate.
KAPPA_BAND: Tuple[float, float] = (10.0, 1.0e4)

#: Defaults of CFG-CORE. ``gamma_sig``, ``rho_retain`` and ``r_max`` are fitted
#: quantities in the specification; the values here are placeholders that let the loop
#: run and are not estimates.
CORE_DEFAULTS: Dict[str, float] = {
    "dt": 0.01,
    "tau_S": 0.3,
    "theta0": 0.35,
    "tau_theta": 20.0,
    "theta_floor": THETA_FLOOR,
    "eta_theta": 0.0,
    "delta_reset": 0.0,
    "rho_retain": 0.3,
    "gamma_sig": 5.0,
    "r_max": 1.0,
    "c1": 0.0,
    "c2": 0.0,
    "v1": 0.0,
    "v2": 0.0,
    "g_ach": 1.0,
    "g_ne": 1.0,
    "gamma_ne": 0.0,
    "beta_sm": 0.0,
    "m_hat": 0.0,
    "beta_da": 0.0,
    "beta_5ht": 0.0,
    "kappa_up": 0.0,
    "u_urg": 0.0,
    "tau_ref": 0.3,
    "delta_ref": 0.0,
    "pi_min": PI_MIN,
    "pi_max": PI_MAX,
    "pi_bar_e": 1.0,
    "pi_bar_i": 1.0,
    "eta_pred_e": 0.0,
    "eta_pred_i": 0.0,
    "T_e": 5.0,
    "T_i": 10.0,
    "eps_stab": EPS_STAB,
}

#: The declared v1.2 design operating point (B-13). Use it, and name it, for any run
#: reported as a model prediction.
OP_V12: Dict[str, float] = {"gamma_sig": 7.5, "theta0": 0.62, "r_max": 10.0}


class NonFiniteInputError(ValueError):
    """TC-13: a caller-supplied input is NaN, infinite or not a real number."""


class NonFiniteStateError(OverflowError):
    """TC-13: a step would leave a non-finite state from finite inputs."""


# --------------------------------------------------------------- estimators


def leak_gain(dt: Any, tau: Any) -> Any:
    """EQ-LEAK-1: lambda = 1 - exp(-dt/tau)."""
    return -np.expm1(-(np.asarray(dt, dtype=float) / tau))[()]


def leak_step(S: Any, s_inst: Any, lam: Any) -> Any:
    """EQ-LEAK-1: S <- (1 - lambda) S + lambda S_inst."""
    return (1.0 - lam) * S + lam * s_inst


#: EQ-EMA-2 has the same exponential form as the leak gain.
ema_alpha = leak_gain


def ema_update(mu: Any, sigma2: Any, eps: Any, alpha: Any) -> Tuple[Any, Any]:
    """EQ-EMA-1/2: the variance residual uses the mean from before eps enters it."""
    return (1.0 - alpha) * mu + alpha * eps, (1.0 - alpha) * sigma2 + alpha * (eps - mu) ** 2


def standardize(eps: Any, mu_ref: Any, sigma_ref: Any, eps_stab: float = EPS_STAB) -> Any:
    """EQ-STD-1. The reference statistics must exclude eps itself."""
    return (eps - mu_ref) / (sigma_ref + eps_stab)


def window_stats(window: Sequence[float]) -> Tuple[float, float]:
    """Mean and population SD of a reference window; N(0, 1) until it holds two samples."""
    if len(window) < 2:
        return 0.0, 1.0
    mu = sum(window) / len(window)
    return mu, math.sqrt(sum((w - mu) ** 2 for w in window) / len(window))


# ---------------------------------------------------------------- precision


def prec_clamp(x: Any, lo: float = PI_MIN, hi: float = PI_MAX) -> Any:
    """The hard precision clamp [Pi_min, Pi_max], applied after every modulation."""
    return np.clip(x, lo, hi)


def precision_from_variance(sigma2: Any, eps_stab: float = EPS_STAB) -> Any:
    """EQ-PREC-2: Pi = clip(1 / (Sigma + eps_stab))."""
    return prec_clamp(1.0 / (np.asarray(sigma2, dtype=float) + eps_stab))[()]


def ne_clamp(gamma_ne: float, g_ne: Any, bound: float = NE_BOUND) -> Any:
    """EQ-NE-1: rescale g_NE so that |gamma_NE| g_NE <= bound."""
    if gamma_ne == 0.0:
        return g_ne
    return np.minimum(g_ne, bound / abs(gamma_ne))


def ne_factor(gamma_ne: float, g_ne: Any, bound: float = NE_BOUND) -> Any:
    """EQ-NE-1: 1 + gamma_NE g_NE after the clamp."""
    return 1.0 + gamma_ne * ne_clamp(gamma_ne, g_ne, bound)


def somatic_marker(gamma_v: float, bold: float, gamma_a: float, scr: float) -> float:
    """EQ-SM-1: M-hat = clip(gamma_V BOLD + gamma_A SCR, -2, 2)."""
    return float(np.clip(gamma_v * bold + gamma_a * scr, -M_HAT_BOUND, M_HAT_BOUND))


def somatic_gain(beta_sm: float, m_hat: Any) -> Any:
    """The factor exp(beta_SM M-hat) of EQ-PREC-SM-1, with M-hat clipped to [-2, 2]."""
    return np.exp(beta_sm * np.clip(m_hat, -M_HAT_BOUND, M_HAT_BOUND))


def prec_eff(g_ne: Any, pi_base: Any, beta_sm: float, m_hat: Any) -> Any:
    """EQ-PREC-SM-1 before the clamp: g_NE Pi_i exp(beta_SM M-hat)."""
    return g_ne * pi_base * somatic_gain(beta_sm, m_hat)


# -------------------------------------------------------------------- drive


def excess(z: Any, m: float = M0) -> Any:
    """EQ-EXCESS-1: |z| - m0. Signed; never rectified."""
    return np.abs(z) - m


def drive(pi_rel_e: Any, z_e: Any, pi_rel_i: Any, z_i_eff: Any, m: float = M0) -> Any:
    """EQ-DRIVE-1: S_inst = Pi_e_rel (|z_e| - m0) + Pi_i_rel (|z_i_eff| - m0)."""
    return pi_rel_e * excess(z_e, m) + pi_rel_i * excess(z_i_eff, m)


# ---------------------------------------------------------------- threshold


def decay_step(theta: Any, theta0: Any, dt: Any, tau: float) -> Any:
    """EQ-DECAY-1: the exact mean-reversion step towards theta_0."""
    return theta0 + (theta - theta0) * np.exp(-(dt / tau))


def allostatic_step(theta: Any, eta: float, C: Any, V: Any, delta: float, B: Any) -> Any:
    """EQ-ALLO-1, first line: theta + eta (C - V) + delta_reset B."""
    return theta + eta * (C - V) + delta * B


def threshold_step(
    theta: Any,
    theta0: Any,
    eta: float,
    C: Any,
    V: Any,
    delta: float,
    B: Any,
    dt: Any,
    tau: float,
    floor: float = THETA_FLOOR,
) -> Any:
    """EQ-ALLO-1: allostatic step, then exact decay, then the positivity floor."""
    return np.maximum(
        floor, decay_step(allostatic_step(theta, eta, C, V, delta, B), theta0, dt, tau)
    )


def allostatic_drive_reduced(
    gamma_m: float, s_met: Any, gamma_a: float, arousal: Any, dt: Any
) -> Any:
    """EQ-ALLO-R1 over one step: dt (gamma_M (1 - S_met) + gamma_A A).

    This parameterizes the same quantity as eta_theta (C - V). Use one or the other.
    """
    return dt * (gamma_m * (1.0 - s_met) + gamma_a * arousal)


def theta_eff(
    theta: Any,
    gamma_ne: float = 0.0,
    g_ne: Any = 1.0,
    kappa_up: float = 0.0,
    lower_ignited: Any = False,
    r: Any = 0.0,
    beta_5ht: float = 0.0,
    u: Any = 0.0,
) -> Any:
    """EQ-THEFF-1. Read-out only: the result is never written back to theta."""
    gate = 1.0 - kappa_up * np.asarray(lower_ignited, dtype=float)
    return (theta * ne_factor(gamma_ne, g_ne) * gate + r + beta_5ht - u)[()]


def cost(S: Any, b_prev: Any, c1: float, c2: float) -> Any:
    """EQ-COST-1: C = c1 S + c2 B(t-1)."""
    return c1 * S + c2 * b_prev


def info_value(z_e: Any, z_i_eff: Any, v1: float, v2: float) -> Any:
    """EQ-VAL-1: V = v1 |z_e| + v2 |z_i_eff|."""
    return v1 * np.abs(z_e) + v2 * np.abs(z_i_eff)


# ----------------------------------------------------------------- ignition


def ignites(S: Any, theta: Any) -> Any:
    """EQ-IGN-1, the hard-threshold limit. The inequality is strict."""
    return S > theta


def ignition_prob(gamma_sig: float, S: Any, theta: Any) -> Any:
    """EQ-IGN-2: propensity B_t = sigma(gamma_sig (S - theta_eff)). Not a per-step probability."""
    return expit(gamma_sig * (np.asarray(S, dtype=float) - theta))[()]


def hazard_prob(r_max: float, propensity: Any, dt: Any) -> Any:
    """EQ-HAZARD-1: P(ignition within dt) = 1 - exp(-r_max B_t dt)."""
    return -np.expm1(-(r_max * np.asarray(propensity, dtype=float) * dt))[()]


def p_hit(r_max: float, propensities: Any, dt: float) -> float:
    """EQ-OBS-1: probability of at least one ignition in the window."""
    return float(-np.expm1(-(r_max * float(np.sum(propensities)) * dt)))


def p_report(phit: float, guess: float, lapse: float) -> float:
    """EQ-OBS-2: g + (1 - g - lapse) P(hit)."""
    return guess + (1.0 - guess - lapse) * phit


def reset(S: Any, B: Any, rho: float) -> Any:
    """EQ-RESET-1: S <- rho_retain S on an ignition, exactly once."""
    return np.where(B, rho * np.asarray(S, dtype=float), S)[()]


def refractory_step(r: Any, B: Any, dt: Any, tau_ref: float, delta_ref: float) -> Any:
    """EQ-REF-1: r <- r exp(-dt/tau_ref) + delta_ref B."""
    return r * np.exp(-(dt / tau_ref)) + delta_ref * B


def step_rule(dt: float, *taus: float) -> bool:
    """EQ-STEP-1: dt <= min(tau)/10."""
    return dt <= min(taus) / 10.0


def operating_point(gamma_sig: float, theta0: float, r_max: float) -> Dict[str, float]:
    """TC-14 report: gamma_sig theta_0, the soft floor and the stimulus-free event rate (1/s).

    The rate is evaluated at S = 0, before noise in S.
    """
    floor = float(ignition_prob(gamma_sig, 0.0, theta0))
    return {
        "gamma_sig_theta0": gamma_sig * theta0,
        "propensity_floor": floor,
        "baseline_rate_hz": r_max * floor,
    }


# ------------------------------------------------- declared extensions used here


def psi(a_plus: float, a_minus: float, g_plus: float, g_minus: float, z: float) -> float:
    """EQ-PSI-1 (extension): signed valence transform."""
    return a_plus * math.tanh(g_plus * z) if z >= 0 else a_minus * math.tanh(g_minus * z)


def euler_step(x: float, u: float, dt: float, tau: float) -> float:
    """EQ-EULER-1: x + (dt/tau)(u - x)."""
    return x + (dt / tau) * (u - x)


def cusp_potential(a: float, theta: float, x: Any) -> Any:
    """EQ-CUSP-1: x^4/4 + a x^2/2 + theta x (the sign of theta is +)."""
    return x**4 / 4 + a * x**2 / 2 + theta * x


def cusp_equilibria(a: float, theta: float, imag_tol: float = 1e-9) -> List[float]:
    """Real roots of x^3 + a x + theta, sorted, with duplicates merged."""
    roots = np.roots([1.0, 0.0, a, theta])
    scale = max(1.0, abs(a), abs(theta))
    merged: List[float] = []
    for root in sorted(float(r.real) for r in roots if abs(r.imag) <= imag_tol * scale):
        if not merged or abs(root - merged[-1]) > 1e-7 * scale:
            merged.append(root)
    return merged


# --------------------------------------------------------- energetic bridge


def landauer(temperature_k: float = T_ENV) -> float:
    """EQ-LAND-1: minimum erasure energy per bit, k_B T ln 2 (2.97e-21 J at 310 K)."""
    return K_B * temperature_k * math.log(2.0)


def kappa_atp_per_bit(energy_per_bit_j: float, dg_atp_j: float = DG_ATP) -> float:
    """EQ-BR-2: kappa = e_bit / |dG_ATP|, in ATP molecules per bit."""
    return energy_per_bit_j / abs(dg_atp_j)


def erasure_ratio(energy_j: float, bits_erased: float, temperature_k: float = T_ENV) -> float:
    """EQ-BR-3: R_L = E / (N_erase k_B T ln 2). A consistency check, not kappa."""
    return energy_j / (bits_erased * landauer(temperature_k))


def kappa_verdict(intervals: Iterable[Tuple[float, float]]) -> str:
    """Registered calibration rule over 95 % intervals from independent datasets."""
    lo_b, hi_b = KAPPA_BAND
    items = list(intervals)
    if sum(1 for lo, hi in items if hi < lo_b or hi_b < lo) >= 2:
        return "retired"
    if len(items) >= 2 and all(lo_b <= lo and hi <= hi_b for lo, hi in items):
        return "bridge-consistent"
    return "indeterminate"


# ----------------------------------------------------------------- pipeline

_STATE_FLOATS = ("S", "theta", "r", "xhat_e", "xhat_i", "mu_e", "s2_e", "mu_i", "s2_i")


def core_params(overrides: Optional[Mapping[str, float]] = None) -> Dict[str, float]:
    """CORE_DEFAULTS with overrides. Unknown names are rejected."""
    extra = dict(overrides or {})
    unknown = sorted(set(extra) - set(CORE_DEFAULTS))
    if unknown:
        raise KeyError(f"unknown core parameter(s): {', '.join(unknown)}")
    return {**CORE_DEFAULTS, **extra}


def core_state(params: Optional[Mapping[str, float]] = None) -> Dict[str, Any]:
    """Initial state: mu = 0, Sigma = 1, theta = theta_0, S = 0, empty reference windows."""
    p = core_params(params)
    return {
        "S": 0.0,
        "theta": p["theta0"],
        "r": 0.0,
        "B_prev": 0,
        "xhat_e": 0.0,
        "xhat_i": 0.0,
        "mu_e": 0.0,
        "s2_e": 1.0,
        "mu_i": 0.0,
        "s2_i": 1.0,
        "ref_e": [],
        "ref_i": [],
    }


def require_finite(name: str, x: Any) -> float:
    """TC-13: reject NaN, infinities, booleans and non-numbers before computing."""
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.floating, np.integer)):
        raise NonFiniteInputError(f"{name} must be a real number, got {type(x).__name__}")
    value = float(x)
    if not math.isfinite(value):
        raise NonFiniteInputError(f"{name} must be finite, got {value!r}")
    return value


def core_step(
    state: Mapping[str, Any],
    x_e: float,
    x_i: float,
    params: Optional[Mapping[str, float]] = None,
    u: float = 1.0,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """One timestep of the canonical pipeline (SSOT section 10). Returns (state, log).

    ``u`` is the uniform draw for the hazard sampler; ``u = 1`` never ignites. The input
    state is not mutated, so a rejected step changes nothing.
    """
    x_e, x_i, u = require_finite("x_e", x_e), require_finite("x_i", x_i), require_finite("u", u)
    p = core_params(params)
    try:
        with np.errstate(over="raise", invalid="raise"):
            new_state, log = _core_step(state, x_e, x_i, p, u)
    except (FloatingPointError, OverflowError) as exc:
        raise NonFiniteStateError(f"core_step overflowed: {exc}") from exc
    bad = [k for k in _STATE_FLOATS if not math.isfinite(new_state[k])]
    if bad:
        raise NonFiniteStateError("core_step would leave a non-finite state: " + ", ".join(bad))
    return new_state, log


def _core_step(
    state: Mapping[str, Any], x_e: float, x_i: float, p: Dict[str, float], u: float
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    s = {**state, "ref_e": list(state["ref_e"]), "ref_i": list(state["ref_i"])}
    dt, stab, lo, hi = p["dt"], p["eps_stab"], p["pi_min"], p["pi_max"]

    # 2-3: signed errors, standardized against windows that exclude them
    eps_e, eps_i = x_e - s["xhat_e"], x_i - s["xhat_i"]
    z_e = standardize(eps_e, *window_stats(s["ref_e"]), stab)
    z_i = standardize(eps_i, *window_stats(s["ref_i"]), stab)
    # 4: precision from the separate EMA variance
    raw_e, raw_i = 1.0 / (s["s2_e"] + stab), 1.0 / (s["s2_i"] + stab)
    pi_e, pi_i = float(prec_clamp(raw_e, lo, hi)), float(prec_clamp(raw_i, lo, hi))
    # 5: neuromodulatory gains and somatic marker
    g_ne = float(ne_clamp(p["gamma_ne"], p["g_ne"]))
    mod_e = p["g_ach"] * pi_e
    mod_i = float(prec_eff(g_ne, pi_i, p["beta_sm"], p["m_hat"]))
    pi_e_eff, pi_i_eff = float(prec_clamp(mod_e, lo, hi)), float(prec_clamp(mod_i, lo, hi))
    z_i_eff = z_i + p["beta_da"]
    # 6: drive
    s_inst = float(drive(pi_e_eff / p["pi_bar_e"], z_e, pi_i_eff / p["pi_bar_i"], z_i_eff))
    # 7-9: read-out threshold, propensity from the existing S, hazard sample
    th_eff = float(
        theta_eff(
            s["theta"],
            p["gamma_ne"],
            g_ne,
            p["kappa_up"],
            False,
            s["r"],
            p["beta_5ht"],
            p["u_urg"],
        )
    )
    b_prop = float(ignition_prob(p["gamma_sig"], s["S"], th_eff))
    b = int(u < hazard_prob(p["r_max"], b_prop, dt))
    # 10: threshold
    c_t = cost(s["S"], s["B_prev"], p["c1"], p["c2"])
    v_t = float(info_value(z_e, z_i_eff, p["v1"], p["v2"]))
    s["theta"] = float(
        threshold_step(
            s["theta"],
            p["theta0"],
            p["eta_theta"],
            c_t,
            v_t,
            p["delta_reset"],
            b,
            dt,
            p["tau_theta"],
            p["theta_floor"],
        )
    )
    # 11-13: refractory term, single reset, accumulation
    s["r"] = float(refractory_step(s["r"], b, dt, p["tau_ref"], p["delta_ref"]))
    s["S"] = float(leak_step(reset(s["S"], b, p["rho_retain"]), s_inst, leak_gain(dt, p["tau_S"])))
    # 14: statistics and predictions
    for ch, eps, window in (("e", eps_e, p["T_e"]), ("i", eps_i, p["T_i"])):
        alpha = float(ema_alpha(dt, window))
        s["mu_" + ch], s["s2_" + ch] = ema_update(s["mu_" + ch], s["s2_" + ch], eps, alpha)
        s["ref_" + ch].append(eps)
        del s["ref_" + ch][: -max(2, round(window / dt))]
    s["xhat_e"] += p["eta_pred_e"] * pi_e * eps_e
    s["xhat_i"] += p["eta_pred_i"] * pi_i * eps_i
    # 15
    s["B_prev"] = b
    log = {
        "clamp_pi": any(not lo <= x <= hi for x in (raw_e, raw_i, mod_e, mod_i)),
        "clamp_ne": g_ne != p["g_ne"],
        "eps_e": eps_e,
        "eps_i": eps_i,
        "z_e": z_e,
        "z_i": z_i,
        "z_i_eff": z_i_eff,
        "pi_e": pi_e,
        "pi_i": pi_i,
        "pi_e_eff": pi_e_eff,
        "pi_i_eff": pi_i_eff,
        "g_ne": g_ne,
        "S_inst": s_inst,
        "theta_eff": th_eff,
        "B_prop": b_prop,
        "B": b,
        "C": c_t,
        "V": v_t,
        "S_decided": state["S"],
        "theta_decided": state["theta"],
    }
    return s, log


def clamp_report(logs: Sequence[Mapping[str, Any]]) -> Dict[str, float]:
    """TC-10: how often the precision clamp and the NE clamp were active."""
    n = len(logs)
    return {
        "steps": n,
        "precision_clamped_fraction": sum(bool(g["clamp_pi"]) for g in logs) / n if n else 0.0,
        "ne_clamped_fraction": sum(bool(g["clamp_ne"]) for g in logs) / n if n else 0.0,
    }


def run_core(
    x_e: Iterable[float],
    x_i: Iterable[float],
    u: Iterable[float],
    params: Optional[Mapping[str, float]] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, float]]:
    """Run the pipeline over inputs and uniform draws; return (state, logs, clamp report)."""
    state = core_state(params)
    logs: List[Dict[str, Any]] = []
    for a, b, c in zip(x_e, x_i, u, strict=True):
        state, log = core_step(state, a, b, params, c)
        logs.append(log)
    return state, logs, clamp_report(logs)
