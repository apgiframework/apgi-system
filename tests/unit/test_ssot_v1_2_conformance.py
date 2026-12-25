"""APGI SSOT v1.2 conformance: golden vectors and the software-side TC tests (section 24)."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

from apgi_framework.ignition.threshold import IgnitionThreshold
from apgi_framework.ssot import core

DATA = Path(__file__).resolve().parents[1] / "data" / "ssot_v1_2"
GOLDEN: Dict[str, Any] = json.loads((DATA / "golden_vectors.json").read_text(encoding="utf-8"))


def close(want: Any) -> Any:
    return pytest.approx(float(want), rel=1e-9, abs=1e-12)


class FixedDraws:
    """Stands in for a Generator and returns prescribed uniform draws."""

    def __init__(self, draws: Any) -> None:
        self._draws = iter(draws)

    def random(self, size: int = 1) -> np.ndarray:
        return np.full(size, next(self._draws))


def make_gate(draws: Any = None, batch: int = 1, dt_ms: float = 10.0, **ignition: Any) -> Any:
    config = {
        "active_inference": {"batch_size": batch},
        "system": {"timestep_ms": dt_ms},
        "ignition": ignition,
    }
    rng = np.random.default_rng(0) if draws is None else FixedDraws(draws)
    return IgnitionThreshold(config, rng=rng)  # type: ignore[arg-type]


def gate_step(gate: Any, k: int, e: float, i: float, dt_ms: float = 10.0, **kw: Any) -> Any:
    return gate.compute_ignition_signal(
        extero_error=np.array([[e]]),
        extero_precision=np.array([kw.pop("pi_e", 1.0)]),
        intero_error=np.array([[i]]),
        intero_precision=np.array([kw.pop("pi_i", 1.0)]),
        somatic_marker_gain=np.array([kw.pop("gain", 1.0)]),
        current_time=k * dt_ms,
        **kw,
    )


# --- TC-18: golden vectors ------------------------------------------------------------


def test_vendored_vectors_match_their_provenance_record() -> None:
    record = json.loads((DATA / "PROVENANCE.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256((DATA / "golden_vectors.json").read_bytes()).hexdigest()
    assert digest == record["sha256"]
    assert set(record["families_used_here"]) == set(GOLDEN) - {"_meta"}


@pytest.mark.parametrize("v", GOLDEN["ignition_prob"])
def test_golden_ignition_prob(v: Any) -> None:
    assert core.ignition_prob(v["k"], v["S"], v["theta"]) == close(v["expected"])


@pytest.mark.parametrize("v", GOLDEN["cusp_V"])
def test_golden_cusp_potential(v: Any) -> None:
    assert core.cusp_potential(v["a"], v["theta"], v["x"]) == close(v["expected"])


@pytest.mark.parametrize("v", GOLDEN["cusp_equilibria"])
def test_golden_cusp_equilibria(v: Any) -> None:
    got = core.cusp_equilibria(v["a"], v["theta"])
    assert len(got) == len(v["expected"])
    assert all(g == close(w) for g, w in zip(got, v["expected"]))


@pytest.mark.parametrize("v", GOLDEN["landauer"])
def test_golden_landauer(v: Any) -> None:
    assert core.landauer(v["T"]) == pytest.approx(float(v["expected"]), rel=1e-9, abs=0)


@pytest.mark.parametrize("v", GOLDEN["euler_step"])
def test_golden_euler_step(v: Any) -> None:
    assert core.euler_step(v["x"], v["u"], v["dt"], v["tau"]) == close(v["expected"])


@pytest.mark.parametrize("v", GOLDEN["decay_step"])
def test_golden_decay_step(v: Any) -> None:
    assert core.decay_step(v["theta"], v["theta0"], v["dt"], v["tau"]) == close(v["expected"])


@pytest.mark.parametrize("v", GOLDEN["hazard_prob"])
def test_golden_hazard_prob(v: Any) -> None:
    assert core.hazard_prob(v["r_max"], v["B"], v["dt"]) == close(v["expected"])


@pytest.mark.parametrize("v", GOLDEN["leak_step"])
def test_golden_leak_step(v: Any) -> None:
    lam = core.leak_gain(v["dt"], v["tau"])
    assert core.leak_step(v["S"], v["S_inst"], lam) == close(v["expected"])


@pytest.mark.parametrize("v", GOLDEN["ne_clamp"])
def test_golden_ne_clamp(v: Any) -> None:
    assert core.ne_clamp(v["gamma_ne"], v["g_ne"]) == close(v["expected"])
    assert core.ne_factor(v["gamma_ne"], v["g_ne"]) == close(v["factor"])


@pytest.mark.parametrize("v", GOLDEN["threshold_step"])
def test_golden_threshold_step(v: Any) -> None:
    got = core.threshold_step(
        *(v[k] for k in ("theta", "theta0", "eta", "C", "V", "delta", "B", "dt", "tau"))
    )
    assert got == close(v["expected"])


@pytest.mark.parametrize("v", GOLDEN["psi"])
def test_golden_psi(v: Any) -> None:
    got = core.psi(v["a_plus"], v["a_minus"], v["g_plus"], v["g_minus"], v["z"])
    assert got == close(v["expected"])


@pytest.mark.parametrize("v", GOLDEN["prec_eff"])
def test_golden_prec_eff(v: Any) -> None:
    raw = core.prec_eff(v["g_ne"], v["pi_base"], v["beta_sm"], v["m_hat"])
    assert raw == close(v["expected"])
    assert core.prec_clamp(raw) == close(v["clamped"])


@pytest.mark.parametrize("v", GOLDEN["ema_update"])
def test_golden_ema_update(v: Any) -> None:
    alpha = core.ema_alpha(v["dt"], v["T_window"])
    assert alpha == close(v["alpha"])
    mu, sigma2 = core.ema_update(v["mu"], v["sigma2"], v["eps"], alpha)
    assert mu == close(v["mu_next"]) and sigma2 == close(v["sigma2_next"])


@pytest.mark.parametrize("v", GOLDEN["trajectory"], ids=lambda v: v["config"])
def test_golden_trajectory_through_core_step(v: Any) -> None:
    rows = v["steps"]
    assert hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest() == v["sha256"]
    state = core.core_state(v["params"])
    for x_e, x_i, u, row in zip(v["x_e"], v["x_i"], v["u"], rows, strict=True):
        state, log = core.core_step(state, x_e, x_i, v["params"], u)
        assert log["B"] == row["B"] and log["B_prop"] == close(row["B_prop"])
        assert all(state[key] == close(row[key]) for key in ("S", "theta", "r"))


@pytest.mark.parametrize("v", GOLDEN["trajectory"], ids=lambda v: v["config"])
def test_golden_trajectory_through_the_application_gate(v: Any) -> None:
    """The class the simulator runs reproduces the vectors, not only the reference core."""
    p = v["params"]
    gate = make_gate(
        v["u"],
        dt_ms=1000.0 * p["dt"],
        baseline_threshold=p["theta0"],
        sigmoid_alpha=p["gamma_sig"],
        r_max=p["r_max"],
        tau_S_ms=1000.0 * p["tau_S"],
        tau_theta_ms=1000.0 * p["tau_theta"],
        tau_ref_ms=1000.0 * p["tau_ref"],
        **{k: p[k] for k in "rho_retain delta_reset delta_ref eta_theta c1 c2 v1 v2".split()},
    )
    state = core.core_state(p)
    for k, row in enumerate(v["steps"]):
        state, log = core.core_step(state, v["x_e"][k], v["x_i"][k], p, v["u"][k])
        ignited, info = gate_step(
            gate, k, log["eps_e"], log["eps_i"], pi_e=log["pi_e"], pi_i=log["pi_i"]
        )
        assert int(ignited[0]) == row["B"], k
        assert info["probability"][0] == close(row["B_prop"]), k
        assert info["total_signal"][0] == close(row["S"]), k
        assert info["threshold"][0] == close(row["theta"]), k
        assert info["refractory"][0] == close(row["r"]), k


# --- Drive ----------------------------------------------------------------------------


def test_stimulus_free_drive_is_centered() -> None:
    z = np.random.default_rng(1).standard_normal((2, 400_000))
    assert abs(float(np.mean(core.drive(1.0, z[0], 1.0, z[1])))) < 0.01
    assert core.M0 == pytest.approx(math.sqrt(2 / math.pi))


def test_drive_is_signed_and_symmetric_in_error_sign() -> None:
    assert core.drive(1.0, 0.0, 1.0, 0.0) == pytest.approx(-2 * core.M0)
    assert core.drive(1.3, -0.8, 0.7, -0.5) == core.drive(1.3, 0.8, 0.7, 0.5)


def test_gate_keeps_negative_accumulated_signal() -> None:
    gate = make_gate(r_max=0.0)
    for k in range(50):
        _, info = gate_step(gate, k, 0.0, 0.0)
    assert info["total_signal"][0] < 0


# --- Time step, leak and hazard -------------------------------------------------------


@pytest.mark.parametrize("refine", [2, 5, 20])
def test_decay_leak_and_hazard_do_not_depend_on_the_step(refine: int) -> None:
    dt, small = 0.02, 0.02 / refine
    theta = s = 1.3
    survive = 1.0
    for _ in range(refine):
        theta = core.decay_step(theta, 0.35, small, 20.0)
        s = core.leak_step(s, 0.4, core.leak_gain(small, 0.3))
        survive *= 1.0 - core.hazard_prob(10.0, 0.7, small)
    assert theta == pytest.approx(core.decay_step(1.3, 0.35, dt, 20.0), rel=1e-12)
    assert s == pytest.approx(core.leak_step(1.3, 0.4, core.leak_gain(dt, 0.3)), rel=1e-12)
    assert 1.0 - survive == pytest.approx(core.hazard_prob(10.0, 0.7, dt), rel=1e-12)


def test_gate_event_rate_does_not_depend_on_the_step() -> None:
    """Per-step Bernoulli(B_t) would fail this by a factor of the step ratio."""
    rates = []
    for dt_ms in (2.0, 10.0):
        gate = make_gate(
            batch=2000, dt_ms=dt_ms, baseline_threshold=0.0, sigmoid_alpha=1e-9, r_max=5.0
        )
        steps = int(2000 / dt_ms)
        zeros = np.zeros((2000, 1))
        ones = np.ones(2000)
        for k in range(steps):
            gate.compute_ignition_signal(zeros, ones, zeros, ones, ones, k * dt_ms)
        rates.append(gate.get_statistics()["ignition_rate"])
    assert rates[0] == pytest.approx(2.5, rel=0.05)
    assert rates[1] == pytest.approx(rates[0], rel=0.05)


def test_large_steps_are_reported() -> None:
    gate = make_gate(dt_ms=100.0)
    with pytest.warns(RuntimeWarning, match="EQ-STEP-1"):
        gate_step(gate, 0, 0.0, 0.0, dt_ms=100.0)


def test_operating_point_report() -> None:
    report = make_gate(
        baseline_threshold=core.OP_V12["theta0"],
        sigmoid_alpha=core.OP_V12["gamma_sig"],
        r_max=core.OP_V12["r_max"],
    ).operating_point()
    assert report == core.operating_point(7.5, 0.62, 10.0)
    assert all(math.isfinite(x) for x in report.values())


# --- Threshold ------------------------------------------------------------------------


def test_threshold_returns_to_baseline_and_never_goes_below_zero() -> None:
    gate = make_gate(baseline_threshold=0.35, r_max=0.0)
    gate.current_threshold[:] = 2.0
    for _ in range(100):
        gate._update_threshold(2.0)
    assert gate.current_threshold[0] == pytest.approx(0.35, abs=1e-3)
    assert core.threshold_step(0.1, 0.35, 10.0, 0.0, 5.0, 0.0, 0, 0.01, 20.0) == 0.0


def test_threshold_has_no_ceiling() -> None:
    got = core.threshold_step(500.0, 0.35, 0.0, 0.0, 0.0, 0.0, 0, 0.01, 20.0)
    assert got > 499.0


def test_effective_threshold_is_a_read_out() -> None:
    plain = make_gate(r_max=0.0)
    modulated = make_gate(r_max=0.0, gamma_NE=0.3)
    for k in range(30):
        _, a = gate_step(plain, k, 0.1 * k, 0.0)
        _, b = gate_step(modulated, k, 0.1 * k, 0.0, g_ne=1.5)
    assert b["threshold_effective"][0] == pytest.approx(
        b["threshold"][0] * core.ne_factor(0.3, 1.5)
    )
    assert b["threshold"][0] == a["threshold"][0]


def test_noradrenergic_threshold_effect_has_no_default_sign() -> None:
    assert core.CORE_DEFAULTS["gamma_ne"] == 0.0
    assert core.ne_factor(0.0, 3.0) == 1.0


def test_the_two_allostatic_forms_cannot_both_be_configured() -> None:
    with pytest.raises(ValueError, match="not both"):
        make_gate(eta_theta=0.01, gamma_M_theta=0.01)


# --- Precision, somatic marker, reset -------------------------------------------------


def test_somatic_gain_enters_the_gate_once() -> None:
    gate = make_gate(r_max=0.0)
    gain = float(core.somatic_gain(0.5, 1.0))
    _, info = gate_step(gate, 0, 0.0, 2.0, gain=gain)
    assert info["intero_signal"][0] == pytest.approx(gain * core.excess(2.0), rel=1e-6)
    assert info["extero_signal"][0] == pytest.approx(core.excess(0.0), rel=1e-6)


def test_precision_clamp_is_reported() -> None:
    gate = make_gate(r_max=0.0)
    gate_step(gate, 0, 0.0, 0.0, pi_e=1000.0)
    assert gate.get_statistics()["precision_clamped_fraction"] == 0.5


def test_the_current_error_does_not_enter_its_own_reference_window() -> None:
    gate = make_gate(r_max=0.0)
    for k in range(20):
        gate_step(gate, k, (-1.0) ** k, 0.0)
    _, info = gate_step(gate, 20, 50.0, 0.0)
    assert info["extero_signal"][0] == pytest.approx(core.excess(50.0), rel=1e-6)


def test_one_ignition_applies_one_reset() -> None:
    gate = make_gate([0.0], r_max=1e9, rho_retain=0.3, delta_reset=0.05)
    gate.current_signal[:] = 2.0
    ignited, info = gate_step(gate, 0, 0.0, 0.0)
    lam = core.leak_gain(0.01, 0.3)
    assert ignited[0]
    assert info["total_signal"][0] == pytest.approx(core.leak_step(0.6, -2 * core.M0, lam))
    assert info["threshold"][0] == pytest.approx(core.decay_step(0.40, 0.35, 0.01, 20.0))


# --- Non-finite input and reproducibility ---------------------------------------------


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_non_finite_input_is_rejected(bad: float) -> None:
    with pytest.raises(core.NonFiniteInputError):
        core.core_step(core.core_state(), bad, 0.0, None, 0.5)
    with pytest.raises(core.NonFiniteInputError):
        gate_step(make_gate(), 0, bad, 0.0)


def test_unknown_parameter_names_are_rejected() -> None:
    with pytest.raises(KeyError, match="theta_0"):
        core.core_params({"theta_0": 0.4})


def test_seeded_gate_runs_are_identical() -> None:
    def run() -> List[Any]:
        gate = make_gate(r_max=50.0)
        noise = np.random.default_rng(3).standard_normal((200, 2))
        return [gate_step(gate, k, a, b)[1]["total_signal"][0] for k, (a, b) in enumerate(noise)]

    assert run() == run()


# --- Energetics -----------------------------------------------------------------------


def test_kappa_and_erasure_ratio_are_different_quantities() -> None:
    joules = 1e-17
    assert core.kappa_atp_per_bit(joules) == pytest.approx(joules / core.DG_ATP)
    assert core.erasure_ratio(joules, 1.0) == pytest.approx(joules / core.landauer())
    assert "kappa" not in core.CORE_DEFAULTS


# --- TC-05: boundary ------------------------------------------------------------------


@pytest.mark.parametrize("theta", [0.0, 0.35, 0.62])
def test_propensity_is_one_half_at_threshold_and_saturates(theta: float) -> None:
    assert core.ignition_prob(7.5, theta, theta) == 0.5
    assert core.ignition_prob(7.5, theta + 20, theta) == pytest.approx(1.0, abs=1e-12)
    assert core.ignition_prob(7.5, theta - 20, theta) == pytest.approx(0.0, abs=1e-12)
