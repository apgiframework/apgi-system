"""apps/apgi-design.py runs on the SSOT v1.2 scale: centered drive, thresholds in AU."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

tk = pytest.importorskip("tkinter")

from apgi_framework.ssot import core  # noqa: E402

APP = Path(__file__).resolve().parents[2] / "apps" / "apgi-design.py"
LOW, HIGH = core.THETA0_BAND


@pytest.fixture(scope="module")
def design():
    spec = importlib.util.spec_from_file_location("apgi_design_app", APP)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module
    del sys.modules[spec.name]


@pytest.fixture
def window(design, tmp_path, monkeypatch):
    monkeypatch.setattr(design.Path, "home", lambda: tmp_path)
    try:
        root = tk.Tk()
    except tk.TclError as error:
        pytest.skip(f"no display: {error}")
    main = design.APGIMainWindow(root)
    yield main
    main.active = False
    root.destroy()


def crossing(design, preset):
    return design.calculate_threshold_crossing(
        preset.prediction_error, preset.precision, preset.threshold
    )


def test_signal_is_the_centered_drive(design):
    assert design.precision_weighted_signal(0.6, 3.5) == pytest.approx(
        core.drive(0.6, 3.5, 0.0, 0.0)
    )
    assert design.precision_weighted_signal(0.5, 0.0) < 0  # signed, not rectified


def test_presets_are_in_the_band_and_keep_their_order(design):
    theta = {name: p.threshold for name, p in design.PRESET_CONFIGURATIONS.items()}
    assert all(LOW <= value <= HIGH for value in theta.values())
    assert theta["Balanced"] == core.CORE_DEFAULTS["theta0"]
    assert (
        theta["Anxiety"]
        > theta["Stress"]
        > theta["Balanced"]
        > theta["Flow State"]
        > theta["Dissociation"]
        == theta["Heightened Awareness"]
    )
    assert theta["Stress"] > core.OP_V12["theta0"]


def test_each_preset_is_classified_as_its_own_state(design):
    for name, p in design.PRESET_CONFIGURATIONS.items():
        signal = crossing(design, p)["signal_strength"]
        state = design.classify_system_state(
            signal, p.threshold, p.precision, p.prediction_error, p.neuromodulator
        )
        assert state[0] == p.category, name


def test_balanced_waits_and_flow_ignites(design):
    presets = design.PRESET_CONFIGURATIONS
    assert not crossing(design, presets["Balanced"])["ignition"]
    assert crossing(design, presets["Flow State"])["ignition"]


def test_trajectory_settles_at_the_signal_and_a_higher_threshold_ignites_less(design):
    t = np.linspace(0, 100, 4001)

    def run(threshold, error=1.4):
        return design.simulate_trajectory(t, threshold, 0.5, error, rng=np.random.default_rng(1))

    assert len(run(HIGH)[1]) < len(run(LOW)[1])
    S, events = design.simulate_trajectory(
        t, 100.0, 0.5, 2.0, noise=0.0, rng=np.random.default_rng(1)
    )
    assert events == []
    assert S[-1] == pytest.approx(design.precision_weighted_signal(0.5, 2.0))


def test_sessions_round_trip_and_older_ones_are_refused(design, tmp_path):
    manager = design.SessionDataManager(tmp_path)
    manager.log_frame(design.DEFAULT_PARAMS, (3, "Balanced", ""))
    saved = manager.export_json(tmp_path / "new.json")
    assert manager.import_session(saved)

    content = json.loads(saved.read_text())
    del content["scale"]
    old = tmp_path / "old.json"
    old.write_text(json.dumps(content))
    assert not manager.import_session(old)


def test_window_slider_preset_and_reset(design, window):
    panel = window.control_panel
    scale = panel.sliders["threshold"].scale
    assert (float(scale.cget("from")), float(scale.cget("to"))) == (LOW, HIGH)
    assert panel.sliders["threshold"].get_value() == core.CORE_DEFAULTS["theta0"]

    panel._apply_preset("Stress")
    assert panel.sliders["threshold"].get_value() == pytest.approx(0.75)
    assert "θ (0.75)" in window.header.equation_lbl.cget("text")
    assert window.session_manager.data_log[-1]["threshold"] == 0.75
    window._animate_data()

    panel._reset_params()
    assert panel.params == design.DEFAULT_PARAMS
