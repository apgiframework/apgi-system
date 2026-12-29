"""Trials of the ignition-scored tasks must not depend on the trials before them."""

from typing import Any, List

import numpy as np
import pytest

from apgi_framework.experiments.tasks._records import (
    STIMULUS_DIM,
    WARMUP_MS,
    present_stimulus,
    scaled_timestep,
    start_fresh_trial,
)
from apgi_framework.experiments.tasks.attentional_blink import STEPS_PER_ITEM, AttentionalBlinkTask
from apgi_framework.experiments.tasks.masking_paradigm import MaskingParadigmTask


def _background() -> np.ndarray:
    return np.full(STIMULUS_DIM, 0.01)


class _ScriptedSystem:
    """Ignites at chosen steps, counted from the end of the warm-up."""

    def __init__(self, ignite_at: List[int]) -> None:
        self.timestep_ms = 1.0
        self.ignite_at = ignite_at
        self.resets = 0
        self.steps = 0

    def reset(self) -> None:
        self.resets += 1
        self.steps = 0
        self.elapsed_ms = 0.0

    def step(self, observation: np.ndarray) -> Any:
        in_trial = self.elapsed_ms >= WARMUP_MS
        ignited = in_trial and self.steps in self.ignite_at
        self.steps += in_trial
        self.elapsed_ms += self.timestep_ms
        return {"ignition": {"ignition_occurred": np.array([ignited]), "total_signal": 0.0}}


def test_fresh_trial_forgets_earlier_input(apgi_framework: Any) -> None:
    present_stimulus(apgi_framework, np.full(STIMULUS_DIM, 5.0), 20)
    apgi_framework.body_model.set_arousal(0.4)

    start_fresh_trial(apgi_framework, _background)

    window = apgi_framework.ignition_threshold._ref_e
    assert max(float(np.max(np.abs(value))) for _, value in window._items) < 1.0
    assert apgi_framework.time == pytest.approx(WARMUP_MS)
    assert apgi_framework.timestep_ms == 1.0
    assert float(np.max(apgi_framework.body_model.arousal_level)) == pytest.approx(0.4)


def test_precision_has_settled_when_the_trial_starts(apgi_framework: Any) -> None:
    """A gain still climbing after the reset would inflate detection."""
    noise = np.random.default_rng(0)
    start_fresh_trial(apgi_framework, lambda: 0.2 * noise.standard_normal(STIMULUS_DIM))
    gate = apgi_framework.ignition_threshold
    current = gate._pibar_e._items[-1][1]
    assert float(current[0] / gate._pibar_e.stats(current)[0][0]) == pytest.approx(1.0, abs=0.05)


def _detection_probability(system: Any, task: AttentionalBlinkTask, item: np.ndarray) -> float:
    """Chance of an ignition within 300 ms of ``item``, on a settled system."""
    start_fresh_trial(system, task._generate_distractor)
    survival = 1.0
    with scaled_timestep(system, 25.0):
        for frame in (item, task._generate_distractor(), task._generate_distractor()):
            for _ in range(4):
                present_stimulus(system, frame, 1)
                survival *= 1.0 - float(system.ignition_threshold.hazard_probability[0])
    return 1.0 - survival


def test_target_raises_ignition_probability_whatever_came_before(apgi_framework: Any) -> None:
    task = AttentionalBlinkTask(lags=[3], num_trials_per_lag=1, seed=1)
    target = [
        _detection_probability(apgi_framework, task, task._generate_target(1)) for _ in range(6)
    ]
    nothing = [
        _detection_probability(apgi_framework, task, task._generate_distractor()) for _ in range(6)
    ]
    assert np.mean(target) > 2.0 * np.mean(nothing)
    # The last trials follow five others with the same target and must not have faded
    assert np.mean(target[3:]) > 2.0 * np.mean(nothing)


def test_ignition_after_target_offset_counts_as_detection() -> None:
    task = AttentionalBlinkTask(lags=[4], num_trials_per_lag=1, stream_length=10, seed=0)
    trial = task.trials[0]
    # Last step of the 300 ms window, two items after the target left the screen
    last = trial.t1_position * STEPS_PER_ITEM + 3 * STEPS_PER_ITEM - 1

    result = task.run_trial(_ScriptedSystem([last]), trial)
    assert result.t1_detected and not result.t2_detected and result.blink_occurred
    assert result.t1_ignition_time == pytest.approx(100.0 * trial.t1_position + 300.0)

    assert not task.run_trial(_ScriptedSystem([last + 1]), trial).t1_detected


def test_t1_window_ends_when_t2_appears() -> None:
    task = AttentionalBlinkTask(lags=[1], num_trials_per_lag=1, stream_length=10, seed=0)
    trial = task.trials[0]
    result = task.run_trial(_ScriptedSystem([trial.t2_position * STEPS_PER_ITEM]), trial)
    assert not result.t1_detected
    assert result.t2_detected


def test_t2_at_the_end_of_the_stream_gets_a_full_window() -> None:
    task = AttentionalBlinkTask(lags=[7], num_trials_per_lag=1, stream_length=8, seed=0)
    trial = task.trials[0]
    assert trial.t2_position == 7
    last = (trial.t2_position + 3) * STEPS_PER_ITEM - 1
    assert task.run_trial(_ScriptedSystem([last]), trial).t2_detected


def test_masking_trials_start_fresh() -> None:
    task = MaskingParadigmTask(soas=[40, 80], num_trials_per_condition=2, seed=0)
    system = _ScriptedSystem([])
    task.run_all_trials(system)
    assert system.resets == len(task.trials) == 4
