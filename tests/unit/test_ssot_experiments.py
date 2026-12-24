"""In-silico experiments on the v1.2 core: seeded, labelled, and in the expected direction."""

import numpy as np
import pytest

from apgi_framework.ssot import experiments as ex

SHORT = {"duration_s": 4.0, "replicates": 2}


def test_session_is_reproducible_and_seed_dependent():
    a, b, c = (ex.simulate_session(duration_s=1.0, seed=s) for s in (3, 3, 4))
    np.testing.assert_array_equal(a["signal"], b["signal"])
    assert not np.array_equal(a["signal"], c["signal"])


def test_session_rejects_empty_duration():
    with pytest.raises(ValueError):
        ex.simulate_session(duration_s=0)


@pytest.mark.parametrize("run,sign", [(ex.threshold_effects, -1), (ex.somatic_marker_effects, 1)])
def test_sweeps_move_the_rate_in_the_expected_direction(run, sign):
    result = run(**SHORT)
    assert result["source"] == ex.SOURCE and "not empirical" in ex.SOURCE
    assert np.sign(result["metrics"]["rate_change_hz"]) == sign


def test_sweep_needs_replicates():
    with pytest.raises(ValueError, match="replicates"):
        ex.precision_effects(duration_s=1.0, replicates=1)


def test_dynamic_threshold_moves_and_records_its_weights():
    result = ex.dynamic_threshold(duration_s=5.0)
    assert result["metrics"]["threshold_sd"] > 0
    assert {"eta_theta", "c1", "c2", "v1", "v2"} <= set(result["parameters"])


def test_threshold_is_fixed_without_adaptation():
    result = ex.dynamic_threshold(eta_theta=0.0, duration_s=2.0)
    assert result["metrics"]["threshold_sd"] == 0
