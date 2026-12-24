"""Vectorized ignition gate for the simulation loop (APGI SSOT v1.2, steps 3-13).

The equations come from :mod:`apgi_framework.ssot.core`; this class adds batching,
multi-dimensional error vectors and a millisecond clock. With one agent and one error
dimension per channel it reproduces the SSOT golden trajectories
(``tests/unit/test_ssot_v1_2_conformance.py``).

Two choices here are this application's, not the specification's:

- A channel's excess is averaged over its error dimensions. Each dimension is
  standardized against its own reference window, so the stimulus-free mean stays zero.
- ``z_guard`` caps |z|. It is a numerical guard for near-constant simulated inputs,
  whose reference SD approaches zero. It is off unless configured, and
  ``get_statistics`` reports how often it was active.
"""

import warnings
from collections import deque
from typing import Any, Deque, Dict, Optional, Tuple, Union

import numpy as np

from ..ssot import core
from ..types import ConfigDict, FloatArray

#: exp(beta_SM * M_hat) at the canonical limits; anything larger is a caller error.
MAX_SOMATIC_GAIN = float(np.exp(core.BETA_SM_RANGE[1] * core.M_HAT_BOUND))


class _ReferenceWindow:
    """Sliding mean and SD over the last ``span_s`` seconds, one per error dimension."""

    _REFRESH_EVERY = 4096

    def __init__(self, span_s: float) -> None:
        self.span_s = span_s
        self._items: Deque[Tuple[float, np.ndarray]] = deque()
        self._sum: Any = 0.0
        self._sum_sq: Any = 0.0
        self._pushes = 0

    def stats(self, like: np.ndarray) -> Tuple[Any, Any]:
        """Statistics of past samples only; N(0, 1) until two samples exist."""
        if self._items and self._items[0][1].shape != like.shape:
            self.clear()
        n = len(self._items)
        if n < 2:
            return 0.0, 1.0
        mean = self._sum / n
        variance = self._sum_sq / n - mean**2
        # Below this the subtraction has lost its significant digits.
        if np.any(variance <= 1e-9 * (mean**2 + 1e-300)):
            variance = np.var(np.stack([v for _, v in self._items]), axis=0)
        return mean, np.sqrt(np.maximum(variance, 0.0))

    def push(self, time_s: float, value: np.ndarray, dt_s: float) -> None:
        self._items.append((time_s, value.copy()))
        self._sum = self._sum + value
        self._sum_sq = self._sum_sq + value**2
        while len(self._items) > 2 and time_s - self._items[0][0] > self.span_s - 0.5 * dt_s:
            _, old = self._items.popleft()
            self._sum = self._sum - old
            self._sum_sq = self._sum_sq - old**2
        self._pushes += 1
        if self._pushes % self._REFRESH_EVERY == 0:
            stacked = np.stack([v for _, v in self._items])
            self._sum, self._sum_sq = stacked.sum(axis=0), (stacked**2).sum(axis=0)

    def clear(self) -> None:
        self._items.clear()
        self._sum = self._sum_sq = 0.0


class IgnitionThreshold:
    """Batched accumulator, dynamic threshold and hazard-sampled ignition.

    Configuration (``ignition`` section; times in ms, S and theta in AU):

    - ``baseline_threshold``: theta_0. ``sigmoid_alpha``: gamma_sig.
    - ``r_max``: maximal ignition rate, 1/s.
    - ``tau_S_ms``, ``tau_theta_ms``, ``tau_ref_ms``.
    - ``rho_retain``, ``delta_reset``, ``delta_ref``.
    - ``eta_theta`` with ``c1, c2, v1, v2`` (EQ-ALLO-1), or ``gamma_M_theta`` and
      ``gamma_A_theta`` (EQ-ALLO-R1). The second pair approximates the first term, so
      configuring both is an error.
    - ``gamma_NE``, ``beta_DA``, ``beta_5HT``: zero unless declared.
    - ``pi_bar``: a number, or ``"causal"`` for the running mean of past clamped
      precision over the reference window.
    - ``z_guard``: optional cap on abs(z).
    """

    def __init__(self, config: ConfigDict, rng: Optional[np.random.Generator] = None) -> None:
        self.config = config
        self.batch_size = config.get("active_inference", {}).get("batch_size", 1)
        cfg: Dict[str, Any] = config.get("ignition", {})
        defaults = core.CORE_DEFAULTS

        self.baseline_threshold: float = cfg.get("baseline_threshold", defaults["theta0"])
        self.sigmoid_alpha: float = cfg.get("sigmoid_alpha", defaults["gamma_sig"])
        self.r_max: float = cfg.get("r_max", defaults["r_max"])
        self.tau_S: float = cfg.get("tau_S_ms", 1000.0 * defaults["tau_S"])
        self.tau_theta: float = cfg.get("tau_theta_ms", 1000.0 * defaults["tau_theta"])
        self.tau_ref: float = cfg.get("tau_ref_ms", 1000.0 * defaults["tau_ref"])
        self.rho_retain: float = cfg.get("rho_retain", defaults["rho_retain"])
        self.delta_reset: float = cfg.get("delta_reset", defaults["delta_reset"])
        self.delta_ref: float = cfg.get("delta_ref", defaults["delta_ref"])
        self.eta_theta: float = cfg.get("eta_theta", defaults["eta_theta"])
        self.c1: float = cfg.get("c1", defaults["c1"])
        self.c2: float = cfg.get("c2", defaults["c2"])
        self.v1: float = cfg.get("v1", defaults["v1"])
        self.v2: float = cfg.get("v2", defaults["v2"])
        self.gamma_m_theta: float = cfg.get("gamma_M_theta", 0.0)
        self.gamma_a_theta: float = cfg.get("gamma_A_theta", 0.0)
        self.gamma_ne: float = cfg.get("gamma_NE", defaults["gamma_ne"])
        self.beta_da: float = cfg.get("beta_DA", defaults["beta_da"])
        self.beta_5ht: float = cfg.get("beta_5HT", defaults["beta_5ht"])
        self.pi_bar: Union[float, str] = cfg.get("pi_bar", 1.0)
        self.z_guard: Optional[float] = cfg.get("z_guard")
        self.dt_ms: float = config.get("system", {}).get("timestep_ms", 1000.0 * defaults["dt"])

        if self.eta_theta and (self.gamma_m_theta or self.gamma_a_theta):
            raise ValueError(
                "Set eta_theta (EQ-ALLO-1) or gamma_M_theta/gamma_A_theta (EQ-ALLO-R1), not both: "
                "they parameterize the same threshold drive."
            )
        if not 0.0 <= self.rho_retain <= 1.0:
            raise ValueError("rho_retain must be in [0, 1]")
        if isinstance(self.pi_bar, str) and self.pi_bar != "causal":
            raise ValueError("pi_bar must be a positive number or 'causal'")
        if not isinstance(self.pi_bar, str) and self.pi_bar <= 0:
            raise ValueError("pi_bar must be positive")

        self.rng = rng if rng is not None else np.random.default_rng()

        b = self.batch_size
        self.current_threshold = np.full(b, float(self.baseline_threshold))
        self.current_signal = np.zeros(b)
        self.refractory = np.zeros(b)
        self.previous_ignition = np.zeros(b, dtype=bool)
        self.ignition_probability = np.zeros(b)
        self.hazard_probability = np.zeros(b)
        self.extero_signal = np.zeros(b)
        self.intero_signal = np.zeros(b)
        self.last_ignition_time = np.full(b, -np.inf)
        self.metabolic_reserves = np.ones(b)
        self.allostatic_load = np.zeros(b)

        self._clear_history()

    def _clear_history(self) -> None:
        d = core.CORE_DEFAULTS
        self._ref_e = _ReferenceWindow(d["T_e"])
        self._ref_i = _ReferenceWindow(d["T_i"])
        self._pibar_e = _ReferenceWindow(d["T_e"])
        self._pibar_i = _ReferenceWindow(d["T_i"])
        self._last_time_ms: Optional[float] = None
        self._elapsed_ms = 0.0
        self._ignition_count = 0
        self._steps = 0
        self._guarded_steps = 0
        self._clamped_steps = 0
        self._step_rule_warned = False
        self.signal_history: Deque[np.ndarray] = deque(maxlen=1000)
        self.threshold_history: Deque[np.ndarray] = deque(maxlen=1000)
        self.recent_ignitions: Deque[float] = deque(maxlen=100)

    @staticmethod
    def _validate(**arrays: Any) -> None:
        for name, value in arrays.items():
            if not isinstance(value, np.ndarray):
                raise TypeError(f"{name} must be np.ndarray, got {type(value)}")
            if not np.all(np.isfinite(value)):
                raise core.NonFiniteInputError(f"{name} must be finite")

    def _relative_gain(
        self, base: np.ndarray, gain: Any, window: _ReferenceWindow
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Clamped precision before modulation, and Pi_eff / Pi_bar."""
        clamped = np.broadcast_to(core.prec_clamp(base), (self.batch_size,)).astype(float)
        effective = core.prec_clamp(clamped * gain)
        if np.any(clamped != base) or np.any(effective != clamped * gain):
            self._clamped_steps += 1
        if self.pi_bar != "causal":
            return clamped, effective / float(self.pi_bar)
        past = window.stats(clamped)[0] if len(window._items) >= 2 else clamped
        return clamped, effective / past

    def _excess(self, error: np.ndarray, window: _ReferenceWindow, bias: float = 0.0) -> np.ndarray:
        z = core.standardize(error, *window.stats(error)) + bias
        if self.z_guard is not None:
            if np.any(np.abs(z) > self.z_guard):
                self._guarded_steps += 1
            z = np.clip(z, -self.z_guard, self.z_guard)
        return np.asarray(np.abs(z))

    def compute_ignition_signal(
        self,
        extero_error: FloatArray,
        extero_precision: np.ndarray,
        intero_error: FloatArray,
        intero_precision: np.ndarray,
        somatic_marker_gain: np.ndarray,
        current_time: float = 0.0,
        g_ach: float = 1.0,
        g_ne: float = 1.0,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """Advance every agent by one step and sample ignition.

        Args:
            extero_error: Signed errors, shape (B, D) or (D,).
            extero_precision: Precision from an estimator separate from this class's
                reference windows, shape (B,) or (1,).
            intero_error: Signed errors, shape (B, D) or (D,).
            intero_precision: As above, before the somatic gain.
            somatic_marker_gain: exp(beta_SM * M_hat). Applied here and nowhere else.
            current_time: Clock in ms. The first call uses the configured timestep.
            g_ach: Cholinergic gain on exteroceptive precision.
            g_ne: Noradrenergic gain on interoceptive precision and, when gamma_NE is
                non-zero, on the effective threshold.

        Returns:
            Boolean ignitions of shape (B,), and the per-agent quantities.
            ``probability`` is the propensity B_t; ``hazard_probability`` is the chance of
            ignition within this step. ``total_signal`` and ``threshold`` are the updated
            states; ``signal_decided`` and ``threshold_effective`` entered the decision.
        """
        self._validate(
            extero_error=extero_error,
            extero_precision=extero_precision,
            intero_error=intero_error,
            intero_precision=intero_precision,
            somatic_marker_gain=somatic_marker_gain,
        )
        if np.any(extero_precision < 0) or np.any(intero_precision < 0):
            raise ValueError("extero_precision and intero_precision must be non-negative")
        if np.any(somatic_marker_gain <= 0) or np.any(somatic_marker_gain > MAX_SOMATIC_GAIN):
            raise ValueError(f"somatic_marker_gain must be in (0, {MAX_SOMATIC_GAIN:.2f}]")

        eps_e = np.atleast_2d(extero_error)
        eps_i = np.atleast_2d(intero_error)

        dt_ms = (
            self.dt_ms
            if self._last_time_ms is None
            else max(0.0, float(current_time) - self._last_time_ms)
        )
        self._last_time_ms = float(current_time)
        dt = dt_ms / 1000.0
        self._elapsed_ms += dt_ms
        self._steps += 1
        if not self._step_rule_warned and not core.step_rule(dt_ms, self.tau_S, self.tau_theta):
            warnings.warn(
                f"Step of {dt_ms:g} ms exceeds min(tau_S, tau_theta)/10; "
                "results depend on the step size (EQ-STEP-1).",
                RuntimeWarning,
                stacklevel=2,
            )
            self._step_rule_warned = True

        # Steps 3-6: standardize against past samples, weight, center.
        abs_z_e = self._excess(eps_e, self._ref_e)
        abs_z_i = self._excess(eps_i, self._ref_i, self.beta_da)
        g_ne = float(core.ne_clamp(self.gamma_ne, g_ne))
        pi_e, rel_e = self._relative_gain(extero_precision, g_ach, self._pibar_e)
        pi_i, rel_i = self._relative_gain(
            intero_precision, g_ne * somatic_marker_gain, self._pibar_i
        )
        self.extero_signal = rel_e * np.mean(abs_z_e - core.M0, axis=1)
        self.intero_signal = rel_i * np.mean(abs_z_i - core.M0, axis=1)

        # Steps 7-9: decide on the signal accumulated up to the previous step.
        decided = self.current_signal.copy()
        theta_effective = np.asarray(
            core.theta_eff(
                self.current_threshold,
                self.gamma_ne,
                g_ne,
                r=self.refractory,
                beta_5ht=self.beta_5ht,
            )
        )
        self.ignition_probability = np.asarray(
            core.ignition_prob(self.sigmoid_alpha, decided, theta_effective)
        )
        self.hazard_probability = np.asarray(
            core.hazard_prob(self.r_max, self.ignition_probability, dt)
        )
        ignited = np.asarray(self.rng.random(size=self.batch_size) < self.hazard_probability)

        # Steps 10-13: threshold, refractory term, one reset, accumulation.
        cost = core.cost(decided, self.previous_ignition, self.c1, self.c2)
        value = core.info_value(
            np.mean(abs_z_e, axis=1), np.mean(abs_z_i, axis=1), self.v1, self.v2
        )
        self._update_threshold(dt, cost, value, ignited)
        self.refractory = core.refractory_step(
            self.refractory, ignited, dt, self.tau_ref / 1000.0, self.delta_ref
        )
        self.current_signal = core.leak_step(
            core.reset(decided, ignited, self.rho_retain),
            self.extero_signal + self.intero_signal,
            core.leak_gain(dt, self.tau_S / 1000.0),
        )

        # Step 14: only now may this step's errors enter the reference statistics.
        now_s = self._elapsed_ms / 1000.0
        self._ref_e.push(now_s, eps_e, dt)
        self._ref_i.push(now_s, eps_i, dt)
        if self.pi_bar == "causal":
            self._pibar_e.push(now_s, pi_e, dt)
            self._pibar_i.push(now_s, pi_i, dt)

        self.previous_ignition = ignited
        self.signal_history.append(self.current_signal.copy())
        self.threshold_history.append(self.current_threshold.copy())
        if np.any(ignited):
            self._ignition_count += int(np.sum(ignited))
            self.last_ignition_time[ignited] = current_time
            self.recent_ignitions.append(float(current_time))

        return ignited, {
            "total_signal": self.current_signal.copy(),
            "threshold": self.current_threshold.copy(),
            "probability": self.ignition_probability.copy(),
            "hazard_probability": self.hazard_probability.copy(),
            "signal_decided": decided,
            "threshold_effective": theta_effective.copy(),
            "refractory": self.refractory.copy(),
            "extero_signal": self.extero_signal.copy(),
            "intero_signal": self.intero_signal.copy(),
        }

    def _update_threshold(
        self, dt_s: float, cost: Any = 0.0, value: Any = 0.0, ignited: Any = 0.0
    ) -> None:
        """Allostatic step, exact decay to theta_0, floor at zero.

        In the reduced form, metabolic reserves supply S_met and allostatic load supplies
        the arousal input. Using load as that input is this application's mapping.
        """
        theta = self.current_threshold + core.allostatic_drive_reduced(
            self.gamma_m_theta,
            self.metabolic_reserves,
            self.gamma_a_theta,
            self.allostatic_load,
            dt_s,
        )
        self.current_threshold = core.threshold_step(
            theta,
            self.baseline_threshold,
            self.eta_theta,
            cost,
            value,
            self.delta_reset,
            ignited,
            dt_s,
            self.tau_theta / 1000.0,
        )

    def update_metabolic_state(self, reserves: np.ndarray, allostatic_load: np.ndarray) -> None:
        """Set normalized reserves and load, each clipped to [0, 1]."""
        shape = (self.batch_size,)
        self.metabolic_reserves = np.broadcast_to(np.clip(reserves, 0.0, 1.0), shape).astype(float)
        self.allostatic_load = np.broadcast_to(np.clip(allostatic_load, 0.0, 1.0), shape).astype(
            float
        )

    def operating_point(self) -> Dict[str, float]:
        """TC-14 report for this configuration."""
        return core.operating_point(self.sigmoid_alpha, self.baseline_threshold, self.r_max)

    def get_statistics(self) -> Dict[str, float]:
        """Signal summary, event rate per agent (1/s), and how often each clamp was active."""
        if not self.signal_history:
            return {"mean_signal": 0.0, "recent_ignitions": 0, "ignition_rate": 0.0}

        signals = np.stack(self.signal_history)
        seconds = self._elapsed_ms / 1000.0
        return {
            "mean_signal": float(np.mean(signals)),
            "std_signal": float(np.std(signals)),
            "mean_threshold": float(np.mean(self.current_threshold)),
            "recent_ignitions": len(self.recent_ignitions),
            "ignition_rate": (
                self._ignition_count / (seconds * self.batch_size) if seconds > 0 else 0.0
            ),
            "precision_clamped_fraction": self._clamped_steps / (2 * self._steps),
            "z_guarded_fraction": self._guarded_steps / (2 * self._steps),
        }

    def reset(self) -> None:
        """Return every agent to theta_0, S = 0 and empty reference windows."""
        self.current_threshold[:] = self.baseline_threshold
        self.current_signal = np.zeros(self.batch_size)
        self.refractory = np.zeros(self.batch_size)
        self.previous_ignition = np.zeros(self.batch_size, dtype=bool)
        self.last_ignition_time.fill(-np.inf)
        self.metabolic_reserves = np.ones(self.batch_size)
        self.allostatic_load = np.zeros(self.batch_size)
        self._clear_history()
