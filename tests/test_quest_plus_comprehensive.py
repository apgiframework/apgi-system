"""QUEST+ staircase: psychometric function, Bayesian update, stimulus choice, state."""

import numpy as np
import pytest
from scipy.stats import norm

from apgi_framework.adaptive.quest_plus_staircase import QuestPlusParameters, QuestPlusStaircase

SMALL = {"stimulus_steps": 21, "threshold_steps": 20, "slope_steps": 8}


def run(staircase, threshold, slope, trials, seed=0):
    """Simulate an observer whose responses follow the staircase's own model."""
    rng = np.random.default_rng(seed)
    for _ in range(trials):
        intensity = float(staircase.get_next_intensity())
        p = staircase._psychometric_function(intensity, threshold, slope)
        staircase.update(intensity, bool(rng.random() < p))


@pytest.mark.parametrize(
    "bad",
    [
        {"stimulus_min": 1.0, "stimulus_max": 0.5},
        {"threshold_min": 1.0, "threshold_max": 0.5},
        {"slope_min": 5.0, "slope_max": 1.0},
        {"stimulus_steps": 0},
        {"lapse_rate": 1.1},
        {"guess_rate": -0.1},
        {"convergence_criterion": 0},
        {"min_trials": 0},
        {"threshold_prior": np.ones(3) / 3},
        {"threshold_prior": np.ones(40)},
        {"slope_prior": [0.05] * 20},
    ],
)
def test_invalid_parameters(bad):
    with pytest.raises(ValueError):
        QuestPlusParameters(**bad)


def test_psychometric_function_closed_form():
    s = QuestPlusStaircase(QuestPlusParameters(guess_rate=0.5, lapse_rate=0.02))
    assert s._psychometric_function(0.4, 0.4, 3.0) == pytest.approx(0.5 + 0.48 * 0.5)
    assert s._psychometric_function(0.6, 0.4, 3.0) == pytest.approx(0.5 + 0.48 * norm.cdf(0.6))
    assert s._psychometric_function(100, 0.4, 3.0) == pytest.approx(0.98)
    assert s._psychometric_function(-100, 0.4, 3.0) == pytest.approx(0.5)


def test_grid_evaluation_matches_the_scalar_function():
    s = QuestPlusStaircase(QuestPlusParameters(**SMALL))
    expected = [
        [s._psychometric_function(0.3, t, k) for k in s.slope_space] for t in s.threshold_space
    ]
    np.testing.assert_allclose(s._detection_probabilities(0.3), expected, rtol=1e-12)


@pytest.mark.parametrize("response", [True, False])
def test_update_is_bayes_rule(response):
    s = QuestPlusStaircase(QuestPlusParameters(**SMALL))
    prior = s.state.posterior.copy()
    likelihood = np.array(
        [[s._likelihood(0.4, response, t, k) for k in s.slope_space] for t in s.threshold_space]
    )
    s.update(0.4, response)
    np.testing.assert_allclose(s.state.posterior, prior * likelihood / (prior * likelihood).sum())
    marginal = s.state.posterior.sum(axis=1)
    assert s.state.threshold_estimate == pytest.approx(marginal @ s.threshold_space)


def test_expected_entropy_matches_direct_calculation():
    s = QuestPlusStaircase(QuestPlusParameters(**SMALL))
    s.update(0.4, True)

    def entropy(p):
        p = p[p > 0]
        return -(p * np.log(p)).sum()

    p = s._detection_probabilities(0.7)
    hit, miss = s.state.posterior * p, s.state.posterior * (1 - p)
    direct = hit.sum() * entropy(hit / hit.sum()) + miss.sum() * entropy(miss / miss.sum())
    assert s._expected_entropy(0.7) == pytest.approx(direct)
    # Observing a trial cannot raise uncertainty on average
    assert direct <= entropy(s.state.posterior) + 1e-12


def test_next_intensity_minimises_expected_entropy():
    s = QuestPlusStaircase(QuestPlusParameters(**SMALL))
    assert s.get_next_intensity() == pytest.approx(0.505)
    s.update(0.505, True)
    entropies = [s._expected_entropy(x) for x in s.stimulus_space]
    assert s.get_next_intensity() == s.stimulus_space[int(np.argmin(entropies))]


@pytest.mark.parametrize("true_threshold", [0.3, 0.7])
def test_recovers_the_threshold(true_threshold):
    s = QuestPlusStaircase(QuestPlusParameters(max_trials=400, guess_rate=0.0))
    _, spread_before = s.get_threshold_estimate()
    run(s, true_threshold, slope=9.0, trials=300)
    estimate, spread = s.get_threshold_estimate()
    assert abs(estimate - true_threshold) < 0.08
    assert spread < spread_before


def test_reversals():
    s = QuestPlusStaircase(QuestPlusParameters(**SMALL))
    for response in (True, False, False, True, True, False):
        s.update(0.5, response)
    # directions: down, up, down
    assert s.state.reversals == 2


def test_stops_at_max_trials():
    s = QuestPlusStaircase(QuestPlusParameters(max_trials=5, min_trials=2, **SMALL))
    run(s, 0.5, 5.0, 4)
    assert s.should_continue()
    run(s, 0.5, 5.0, 1)
    assert not s.should_continue()


def test_invalid_updates():
    s = QuestPlusStaircase()
    for intensity, response, error in (
        (0.5, 1, TypeError),
        ("a", True, TypeError),
        (2.0, True, ValueError),
    ):
        with pytest.raises(error):
            s.update(intensity, response)
    assert s.state.trial_number == 0


def test_saved_session_resumes_where_it_stopped(tmp_path):
    prior = np.linspace(1, 2, 20)
    params = QuestPlusParameters(threshold_prior=prior / prior.sum(), **SMALL)
    s = QuestPlusStaircase(params, participant_id="P1", task_id="T1")
    run(s, 0.4, 6.0, 15)
    s.save_state(str(tmp_path / "state.json"))

    resumed = QuestPlusStaircase()
    resumed.load_state(str(tmp_path / "state.json"))

    np.testing.assert_allclose(resumed.state.posterior, s.state.posterior)
    np.testing.assert_allclose(resumed.prior, s.prior)
    assert resumed.participant_id == "P1"
    assert resumed.get_next_intensity() == s.get_next_intensity()
