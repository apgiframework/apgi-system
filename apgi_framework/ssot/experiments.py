"""In-silico experiments on the canonical APGI v1.2 pipeline.

Each function runs :func:`apgi_framework.ssot.core.run_core` on seeded synthetic input and
returns what the simulation produced. The numbers describe the model under that input. They
are not empirical data and carry no evidential weight for or against the theory.
"""

from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np

from . import core

SOURCE = "in-silico simulation of the APGI v1.2 core; synthetic input, not empirical data"


def simulate_session(
    params: Optional[Mapping[str, float]] = None, duration_s: float = 30.0, seed: int = 0
) -> Dict[str, Any]:
    """Drive the core with unit-variance Gaussian input on both channels.

    Returns the decision-time traces plus the ignition rate over the session.
    """
    if duration_s <= 0:
        raise ValueError("duration_s must be positive")
    p = {**core.OP_V12, **dict(params or {})}
    dt = core.core_params(p)["dt"]
    n = max(1, round(duration_s / dt))
    rng = np.random.default_rng(seed)
    x_e, x_i, u = rng.standard_normal(n), rng.standard_normal(n), rng.random(n)
    _, logs, clamps = core.run_core(x_e, x_i, u, p)
    trace = {
        name: np.array([log[key] for log in logs], dtype=float)
        for name, key in (
            ("z_e", "z_e"),
            ("z_i", "z_i"),
            ("signal", "S_decided"),
            ("threshold", "theta_decided"),
            ("propensity", "B_prop"),
            ("ignition", "B"),
        )
    }
    return {
        "time_s": np.arange(n) * dt,
        **trace,
        "ignition_rate_hz": float(trace["ignition"].sum() / (n * dt)),
        # Mean hazard rate: the same quantity without the sampling noise of the few events.
        "hazard_rate_hz": float(core.core_params(p)["r_max"] * trace["propensity"].mean()),
        "clamp_fractions": clamps,
        "seed": seed,
    }


def _sweep(
    name: str,
    parameter: str,
    values: Sequence[float],
    base: Mapping[str, float],
    duration_s: float,
    replicates: int,
    seed: int,
) -> Dict[str, Any]:
    if replicates < 2:
        raise ValueError("replicates must be at least 2")
    samples: Dict[str, List[float]] = {}
    for value in values:
        # The same seeds are used in every condition, so conditions are paired.
        samples[f"{parameter}={value:g}"] = [
            simulate_session({**base, parameter: value}, duration_s, seed + k)["hazard_rate_hz"]
            for k in range(replicates)
        ]
    means = {label: float(np.mean(rates)) for label, rates in samples.items()}
    labels = list(samples)
    return {
        "test": name,
        "source": SOURCE,
        "parameters": {
            **core.OP_V12,
            **base,
            "swept": parameter,
            "values": [float(v) for v in values],
            "duration_s": duration_s,
            "replicates": replicates,
            "seed": seed,
        },
        "results": {"hazard_rate_hz": samples},
        "metrics": {
            **{f"mean_rate_hz[{label}]": mean for label, mean in means.items()},
            "rate_change_hz": means[labels[-1]] - means[labels[0]],
        },
    }


def threshold_effects(
    theta0: float = core.OP_V12["theta0"],
    duration_s: float = 20.0,
    replicates: int = 3,
    seed: int = 0,
) -> Dict[str, Any]:
    """Mean hazard rate as the threshold setpoint moves from half to 1.5 times ``theta0``."""
    values = [theta0 * k for k in (0.5, 0.75, 1.0, 1.25, 1.5)]
    return _sweep("Threshold Effects", "theta0", values, {}, duration_s, replicates, seed)


def somatic_marker_effects(
    beta_sm: float = 0.5,
    duration_s: float = 20.0,
    replicates: int = 3,
    seed: int = 0,
) -> Dict[str, Any]:
    """Mean hazard rate as the somatic marker estimate spans its range [-2, 2]."""
    return _sweep(
        "Somatic Markers",
        "m_hat",
        (-2.0, -1.0, 0.0, 1.0, 2.0),
        {"beta_sm": beta_sm},
        duration_s,
        replicates,
        seed,
    )


def precision_effects(
    duration_s: float = 20.0, replicates: int = 3, seed: int = 0
) -> Dict[str, Any]:
    """Mean hazard rate as cholinergic gain scales exteroceptive precision."""
    return _sweep(
        "Precision Effects", "g_ach", (0.5, 1.0, 1.5, 2.0), {}, duration_s, replicates, seed
    )


def interoceptive_gating(
    duration_s: float = 20.0, replicates: int = 3, seed: int = 0
) -> Dict[str, Any]:
    """Mean hazard rate as noradrenergic gain scales interoceptive precision."""
    return _sweep(
        "Interoceptive Gating", "g_ne", (0.5, 1.0, 1.5, 2.0), {}, duration_s, replicates, seed
    )


def dynamic_threshold(
    theta0: float = core.OP_V12["theta0"],
    eta_theta: float = 0.0001,
    c1: float = 1.0,
    c2: float = 1.0,
    v1: float = 0.5,
    v2: float = 0.5,
    duration_s: float = 60.0,
    seed: int = 0,
) -> Dict[str, Any]:
    """Threshold trajectory of one session with allostatic adaptation switched on.

    ``eta_theta``, ``c1``, ``c2``, ``v1`` and ``v2`` are illustrative. The SSOT gives them no
    fitted value, and the core defaults of 0 keep the threshold at its setpoint.
    """
    adaptation = {"eta_theta": eta_theta, "c1": c1, "c2": c2, "v1": v1, "v2": v2}
    run = simulate_session({"theta0": theta0, **adaptation}, duration_s, seed)
    theta = run["threshold"]
    return {
        "test": "Dynamic Threshold",
        "source": SOURCE,
        "parameters": {
            **core.OP_V12,
            "theta0": theta0,
            **adaptation,
            "duration_s": duration_s,
            "seed": seed,
        },
        "results": {"time_s": run["time_s"].tolist(), "threshold": theta.tolist()},
        "metrics": {
            "threshold_initial": float(theta[0]),
            "threshold_final": float(theta[-1]),
            "threshold_mean": float(theta.mean()),
            "threshold_sd": float(theta.std()),
            "ignition_rate_hz": run["ignition_rate_hz"],
            "hazard_rate_hz": run["hazard_rate_hz"],
        },
    }


def paired_effect_size(results: Mapping[str, Any]) -> Dict[str, Any]:
    """Cohen's d_z between the last and first condition of a sweep.

    The replicates are paired by seed. ``None`` is returned for d when the paired
    differences do not vary, because the statistic is then undefined.
    """
    samples = results.get("hazard_rate_hz")
    if not isinstance(samples, Mapping) or len(samples) < 2:
        raise ValueError("effect sizes need the per-replicate rates of a parameter sweep")
    labels = list(samples)
    diff = np.asarray(samples[labels[-1]], float) - np.asarray(samples[labels[0]], float)
    sd = float(diff.std(ddof=1))
    return {
        "comparison": f"{labels[-1]} vs {labels[0]}",
        "mean_difference_hz": float(diff.mean()),
        "cohens_dz": float(diff.mean() / sd) if sd > 0 else None,
        "n_pairs": int(diff.size),
        "source": SOURCE,
    }


EXPERIMENTS: Dict[str, Callable[..., Dict[str, Any]]] = {
    "threshold_effects": threshold_effects,
    "somatic_marker_effects": somatic_marker_effects,
    "precision_effects": precision_effects,
    "interoceptive_gating": interoceptive_gating,
    "dynamic_threshold": dynamic_threshold,
}
