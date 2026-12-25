"""
Unit tests for ignition dynamics components.

Tests specific threshold scenarios, broadcasting mechanics, and temporal orchestration
for IgnitionThreshold, GlobalWorkspace, and IgnitionTimeline components.
"""

from typing import Any, Dict

import numpy as np
import pytest

from apgi_framework.ignition.global_workspace import GlobalWorkspace, WorkspaceState
from apgi_framework.ignition.threshold import MAX_SOMATIC_GAIN, IgnitionThreshold
from apgi_framework.ssot import core


def advance(
    threshold: IgnitionThreshold,
    steps: int,
    error: float = 0.0,
    gain: float = 1.0,
    start: int = 0,
) -> list[Dict[str, np.ndarray]]:
    """Alternate ``+error`` and ``-error`` around zero in both channels, 10 ms per step."""
    out = []
    for i in range(start, start + steps):
        value = np.array([[error if i % 2 else -error]])
        ignited, state = threshold.compute_ignition_signal(
            extero_error=value,
            extero_precision=np.array([1.0]),
            intero_error=value,
            intero_precision=np.array([1.0]),
            somatic_marker_gain=np.array([gain]),
            current_time=10.0 * i,
        )
        out.append({**state, "ignited": ignited})
    return out


class TestIgnitionThreshold:
    """IgnitionThreshold against the closed forms of APGI SSOT v1.2."""

    @pytest.fixture
    def threshold(self) -> IgnitionThreshold:
        return IgnitionThreshold({}, rng=np.random.default_rng(0))

    def test_initialization_uses_the_v12_defaults(self, threshold) -> None:
        assert threshold.baseline_threshold == 0.35
        assert threshold.sigmoid_alpha == 5.0
        assert threshold.r_max == 1.0
        assert threshold.tau_S == 300.0 and threshold.tau_theta == 20_000.0
        assert threshold.rho_retain == 0.3
        assert np.all(threshold.current_threshold == 0.35)
        assert np.all(threshold.current_signal == 0.0)

    def test_drive_is_centered(self, threshold) -> None:
        """A zero error lies below the expected magnitude, so it lowers the signal."""
        (state,) = advance(threshold, 1, error=0.0)
        assert state["extero_signal"][0] == pytest.approx(-core.M0)
        gain = 1.0 - np.exp(-0.01 / 0.3)
        assert state["total_signal"][0] == pytest.approx(-2.0 * core.M0 * gain)

    def test_probability_uses_the_signal_before_this_step(self, threshold) -> None:
        first, second = advance(threshold, 2, error=2.0)
        assert first["signal_decided"][0] == 0.0
        assert second["signal_decided"][0] == first["total_signal"][0]
        expected = 1.0 / (
            1.0 + np.exp(-5.0 * (second["signal_decided"] - second["threshold_effective"]))
        )
        assert second["probability"][0] == pytest.approx(expected[0])

    def test_hazard_scales_with_the_step(self, threshold) -> None:
        state = advance(threshold, 1)[0]
        expected = 1.0 - np.exp(-1.0 * state["probability"][0] * 0.01)
        assert state["hazard_probability"][0] == pytest.approx(expected)

    def test_ignition_rate_follows_the_hazard(self) -> None:
        """B near 1 gives about r_max ignitions per second, not one per step."""
        config = {
            "ignition": {"baseline_threshold": -5.0, "r_max": 5.0, "rho_retain": 1.0},
            "active_inference": {"batch_size": 200},
        }
        threshold = IgnitionThreshold(config, rng=np.random.default_rng(1))
        # A threshold below zero would be floored, so hold it there for this test only.
        threshold._update_threshold = lambda *args, **kwargs: None  # type: ignore[method-assign]
        advance(threshold, 200, error=1.0)
        assert threshold.get_statistics()["ignition_rate"] == pytest.approx(5.0, rel=0.1)

    def test_one_reset_per_ignition(self) -> None:
        """After an ignition the signal keeps rho_retain of its value, then leaks once."""
        threshold = IgnitionThreshold({"ignition": {"r_max": 1e6}}, rng=np.random.default_rng(0))
        threshold.current_signal[:] = 2.0
        (state,) = advance(threshold, 1)
        assert state["ignited"][0]
        decay = np.exp(-0.01 / 0.3)
        expected = 0.3 * 2.0 * decay - 2.0 * core.M0 * (1.0 - decay)
        assert state["total_signal"][0] == pytest.approx(expected)

    def test_refractory_term_raises_the_effective_threshold_and_decays(self) -> None:
        threshold = IgnitionThreshold(
            {"ignition": {"r_max": 1e6, "delta_ref": 0.5, "delta_reset": 0.0}},
            rng=np.random.default_rng(0),
        )
        assert advance(threshold, 1)[0]["ignited"][0]
        threshold.r_max = 0.0
        states = advance(threshold, 100, start=1)
        excess = [
            float((s["threshold_effective"] - threshold.current_threshold)[0]) for s in states
        ]
        assert excess[0] == pytest.approx(0.5, rel=0.1)
        assert all(a > b for a, b in zip(excess, excess[1:]))
        # The refractory term is never written back into theta.
        assert threshold.current_threshold[0] == pytest.approx(0.35)

    def test_threshold_returns_to_baseline(self, threshold) -> None:
        threshold.current_threshold[:] = 1.35
        threshold._update_threshold(20.0)
        assert threshold.current_threshold[0] == pytest.approx(0.35 + np.exp(-1.0))

    def test_metabolic_state_modulation(self) -> None:
        """Depleted reserves raise the threshold when the reduced allostatic form is set."""

        def after(reserves: float) -> float:
            threshold = IgnitionThreshold({"ignition": {"gamma_M_theta": 0.1}})
            threshold.update_metabolic_state(np.array([reserves]), np.array([0.0]))
            threshold._update_threshold(1.0)
            return float(threshold.current_threshold[0])

        assert after(0.2) > after(1.0)

    def test_somatic_gain_scales_the_interoceptive_drive_only(self) -> None:
        low, high = (
            advance(IgnitionThreshold({}), 1, error=2.0, gain=gain)[0] for gain in (0.6, 1.8)
        )
        assert high["intero_signal"][0] == pytest.approx(3.0 * low["intero_signal"][0])
        assert high["extero_signal"][0] == low["extero_signal"][0]

    @pytest.mark.parametrize(
        "change,error",
        [
            ({"extero_error": [1.0, 2.0]}, TypeError),
            ({"extero_error": np.array([[np.nan]])}, core.NonFiniteInputError),
            ({"extero_precision": np.array([-1.0])}, ValueError),
            ({"somatic_marker_gain": np.array([0.0])}, ValueError),
            ({"somatic_marker_gain": np.array([MAX_SOMATIC_GAIN * 1.01])}, ValueError),
        ],
    )
    def test_input_validation(self, threshold, change, error) -> None:
        arguments: Dict[str, Any] = {
            "extero_error": np.array([[1.0]]),
            "extero_precision": np.array([1.0]),
            "intero_error": np.array([[0.5]]),
            "intero_precision": np.array([1.0]),
            "somatic_marker_gain": np.array([1.0]),
        }
        with pytest.raises(error):
            threshold.compute_ignition_signal(**{**arguments, **change})

    def test_statistics_computation(self, threshold) -> None:
        assert threshold.get_statistics()["mean_signal"] == 0.0
        signals = [s["total_signal"] for s in advance(threshold, 10, error=1.0)]
        stats = threshold.get_statistics()
        assert stats["mean_signal"] == pytest.approx(np.mean(signals))
        assert {"std_signal", "mean_threshold", "ignition_rate"} <= set(stats)

    def test_step_longer_than_the_rule_allows_warns(self, threshold) -> None:
        threshold.dt_ms = 100.0
        with pytest.warns(RuntimeWarning, match="EQ-STEP-1"):
            advance(threshold, 1)

    def test_probability_responds_to_tiny_input_changes(self) -> None:
        a, b = (
            advance(IgnitionThreshold({}), 2, error=error)[1]["probability"][0]
            for error in (2.0, 2.0 + 1e-10)
        )
        assert a != b

    def test_reset_functionality(self, threshold: IgnitionThreshold) -> None:
        """Test reset restores initial state."""
        # Modify state
        threshold.metabolic_reserves[0] = 0.5
        threshold.allostatic_load[0] = 0.3
        threshold.current_signal[0] = 5.0

        # Reset
        threshold.reset()

        # Check restoration
        assert np.all(threshold.current_threshold == threshold.baseline_threshold)
        assert np.all(threshold.current_signal == 0.0)
        assert np.all(threshold.metabolic_reserves == 1.0)
        assert np.all(threshold.allostatic_load == 0.0)


class TestGlobalWorkspace:
    """Unit tests for GlobalWorkspace component."""

    @pytest.fixture
    def workspace_config(self) -> Dict[str, Any]:
        """Configuration for workspace tests."""
        return {"ignition": {"amplification_duration_ms": 300, "workspace_dim": 256}}

    @pytest.fixture
    def workspace(self, workspace_config: Dict[str, Any]) -> GlobalWorkspace:
        """Create GlobalWorkspace instance."""
        return GlobalWorkspace(workspace_config)

    def test_initialization(self, workspace: GlobalWorkspace) -> None:
        """Test proper initialization of GlobalWorkspace."""
        assert workspace.amplification_duration_ms == 300
        assert np.all(workspace.states == WorkspaceState.IDLE.value)
        assert workspace.current_content.shape == (1, 256)
        assert np.all(workspace.state_times == 0.0)

    def test_idle_to_igniting_transition(self, workspace: GlobalWorkspace) -> None:
        """Test transition from IDLE to IGNITING state."""
        # Set candidate
        candidate = np.random.randn(1, 256)

        # Idle update
        state = workspace.update(ignition_mask=np.array([False]), candidates=candidate)
        assert state["states"][0] == WorkspaceState.IDLE.value

        # Trigger ignition
        state = workspace.update(ignition_mask=np.array([True]))
        assert state["states"][0] == WorkspaceState.IGNITING.value
        assert workspace.state_times[0] >= 0.0

    def test_competition_resolution(self, workspace: GlobalWorkspace) -> None:
        """Test winner selection (simple in this version)."""
        candidate = np.random.randn(1, 256)

        # Trigger ignition
        workspace.update(ignition_mask=np.array([True]), candidates=candidate)

        # Progress through igniting phase (50ms)
        for _ in range(60):
            state = workspace.update(ignition_mask=np.array([False]), dt=1.0)
            if state["states"][0] == WorkspaceState.BROADCASTING.value:
                break

        # Should have transitioned to broadcasting
        assert state["states"][0] == WorkspaceState.BROADCASTING.value
        # Content should be non-zero (account for amplification/noise)
        assert np.linalg.norm(state["content"][0]) > 0

    def test_broadcasting_phase(self, workspace: GlobalWorkspace) -> None:
        """Test broadcasting phase mechanics."""
        candidate = np.random.randn(1, 256)
        workspace.update(ignition_mask=np.array([True]), candidates=candidate)

        # Progress to broadcasting
        for _ in range(60):
            state = workspace.update(ignition_mask=np.array([False]), dt=1.0)
            if state["states"][0] == WorkspaceState.BROADCASTING.value:
                break

        # Should be broadcasting and reportable
        assert state["states"][0] == WorkspaceState.BROADCASTING.value
        assert state["is_reportable"][0]

    def test_state_machine_progression(self, workspace: GlobalWorkspace) -> None:
        """Test complete state machine progression."""
        candidate = np.random.randn(1, 256)
        workspace.update(ignition_mask=np.array([True]), candidates=candidate)

        # Should be IGNITING
        assert workspace.states[0] == WorkspaceState.IGNITING.value

        # Progress through IGNITING (50ms)
        for _ in range(100):
            state = workspace.update(ignition_mask=np.array([False]), dt=1.0)
            if state["states"][0] != WorkspaceState.IGNITING.value:
                break
        assert state["states"][0] == WorkspaceState.BROADCASTING.value

        # Progress through BROADCASTING (300ms)
        for _ in range(400):
            state = workspace.update(ignition_mask=np.array([False]), dt=1.0)
            if state["states"][0] != WorkspaceState.BROADCASTING.value:
                break
        assert state["states"][0] == WorkspaceState.MAINTAINING.value

        # Progress through MAINTAINING (1000ms)
        for _ in range(1100):
            state = workspace.update(ignition_mask=np.array([False]), dt=1.0)
            if state["states"][0] != WorkspaceState.MAINTAINING.value:
                break
        assert state["states"][0] == WorkspaceState.FADING.value

        # Progress through FADING (200ms)
        for _ in range(300):
            state = workspace.update(ignition_mask=np.array([False]), dt=1.0)
            if state["states"][0] != WorkspaceState.FADING.value:
                break
        assert state["states"][0] == WorkspaceState.IDLE.value

    def test_reset_functionality(self, workspace: GlobalWorkspace):
        """Test reset restores initial state."""
        workspace.states[0] = WorkspaceState.BROADCASTING.value
        workspace.state_times[0] = 100.0
        workspace.current_content[0] = np.random.randn(256)

        workspace.reset()

        assert workspace.states[0] == WorkspaceState.IDLE.value
        assert np.all(workspace.current_content == 0.0)
        assert workspace.state_times[0] == 0.0
