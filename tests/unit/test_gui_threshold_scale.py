"""The GUI threshold controls use the SSOT v1.2 scale and reach the ignition gate."""

import json

import numpy as np
import pytest

tk = pytest.importorskip("tkinter")

import APGI_GUI  # noqa: E402
from apgi_framework.ignition.threshold import IgnitionThreshold  # noqa: E402
from apgi_framework.platform_utils import get_resource_path  # noqa: E402
from apgi_framework.ssot.core import CORE_DEFAULTS, OP_V12, THETA0_BAND  # noqa: E402
from apgi_framework.system import APGISystem  # noqa: E402
from apgi_gui import main as gui_main  # noqa: E402

LOW, HIGH = THETA0_BAND
DEFAULT = CORE_DEFAULTS["theta0"]


@pytest.fixture
def root():
    try:
        window = tk.Tk()
    except tk.TclError as error:
        pytest.skip(f"no display: {error}")
    yield window
    window.destroy()


@pytest.fixture
def app(root):
    return gui_main.APGIGui(root)


def widgets(parent, kind):
    """All descendants of ``parent`` of one Tk class."""
    found = [w for w in parent.winfo_children() if w.winfo_class() == kind]
    for child in parent.winfo_children():
        found += widgets(child, kind)
    return found


def dialog(root, title):
    (window,) = [
        w for w in root.winfo_children() if w.winfo_class() == "Toplevel" and w.title() == title
    ]
    return window


def press(window, text):
    (button,) = [b for b in widgets(window, "TButton") if str(b.cget("text")) == text]
    button.invoke()


def theta0(app):
    return app.system.ignition_threshold.baseline_threshold


def test_scale_is_the_documented_band():
    assert (LOW, HIGH, DEFAULT) == (0.25, 0.85, 0.35)


# ---------------------------------------------------------------- apgi_gui/main.py


def run_preset(app, root, name):
    app._run_preset_task()
    window = dialog(root, "Run Preset Task")
    (listbox,) = widgets(window, "Listbox")
    listbox.select_clear(0, tk.END)
    listbox.select_set(listbox.get(0, tk.END).index(name))
    press(window, "Run Task")


def test_masking_preset_makes_ignition_harder_and_keeps_the_gate(app, root):
    run_preset(app, root, "Masking Paradigm")
    assert isinstance(app.system.ignition_threshold, IgnitionThreshold)
    assert max(DEFAULT, OP_V12["theta0"]) < theta0(app) <= HIGH
    app.system.step(np.zeros(256))  # raised AttributeError when the gate was replaced


def test_masking_threshold_lowers_ignition_probability(app, root):
    run_preset(app, root, "Masking Paradigm")

    def probability(threshold):
        system = APGISystem(config_path=str(get_resource_path("config/default.yaml")))
        system.ignition_threshold.baseline_threshold = threshold
        system.ignition_threshold.reset()
        system.step(np.zeros(256))
        return float(np.mean(system.ignition_threshold.ignition_probability))

    masked = probability(theta0(app))
    assert masked < probability(OP_V12["theta0"]) < probability(DEFAULT)


def test_threshold_dialog_edits_theta0_within_the_band(app, root):
    app._edit_threshold()
    window = dialog(root, "Ignition Threshold")
    (scale,) = widgets(window, "TScale")
    assert (float(scale.cget("from")), float(scale.cget("to"))) == THETA0_BAND
    scale.set(0.5)
    press(window, "Apply")
    assert theta0(app) == pytest.approx(0.5)


def test_reset_restores_the_default(app):
    app._set_system_param("ignition_threshold", HIGH)
    app._reset_defaults()
    assert theta0(app) == DEFAULT
    assert isinstance(app.system.ignition_threshold, IgnitionThreshold)


def test_saved_threshold_is_a_number_that_loads_back(app):
    app._set_system_param("ignition_threshold", 0.5)
    saved = json.loads(json.dumps(app._get_current_config()))
    app._reset_defaults()
    app._apply_config(saved)
    assert theta0(app) == 0.5


@pytest.mark.parametrize("value", [3.5, 0.0, float("nan")])
def test_values_off_the_scale_are_not_applied(app, value):
    before = theta0(app)
    app._apply_config({"ignition_threshold": value})
    assert theta0(app) == before


# --------------------------------------------------------------------- APGI_GUI.py


class Host(APGI_GUI.APGIGui):
    """The panel, dialogs and parameter code of the GUI without its window or threads."""

    def __init__(self, root):
        self.root = root
        self.apgi_simulation = APGISystem()
        self.events = []

    def _log_event(self, message):
        self.events.append(message)


@pytest.fixture
def host(root, monkeypatch):
    for kind in ("showinfo", "showwarning", "showerror"):
        monkeypatch.setattr(APGI_GUI.messagebox, kind, lambda *args, **kwargs: None)
    monkeypatch.setattr(APGI_GUI.messagebox, "askyesno", lambda *args, **kwargs: True)
    gui = Host(root)
    frame = tk.Frame(root)
    gui._create_control_panel(frame)
    return gui


def applied(host):
    return host.apgi_simulation.ignition_threshold.baseline_threshold


def test_quick_slider_scale_and_default(host):
    scale = host.param_scales["baseline_threshold"]
    assert (float(scale.cget("from")), float(scale.cget("to"))) == THETA0_BAND
    assert host.param_vars["baseline_threshold"].get() == DEFAULT


@pytest.mark.parametrize("value", [LOW, DEFAULT, HIGH])
def test_slider_value_reaches_the_gate_unconverted(host, value):
    host.param_vars["baseline_threshold"].set(value)
    host._apply_parameters()
    assert applied(host) == value


def test_old_scale_value_is_rejected(host):
    before = applied(host)
    host.param_vars["baseline_threshold"].set(2.0)
    host._apply_parameters()
    assert applied(host) == before
    assert "validation failed" in host.events[-1]


@pytest.mark.parametrize(
    "threshold, name, accepted",
    [
        (LOW, "stress", False),
        (DEFAULT, "stress", True),
        (HIGH, "activity", False),
        (OP_V12["theta0"], "activity", True),
    ],
)
def test_cross_checks_follow_the_scale(host, threshold, name, accepted):
    before = applied(host)
    host.param_vars["baseline_threshold"].set(threshold)
    host.param_vars[name].set(0.95)
    host._apply_parameters()
    assert applied(host) == (threshold if accepted else before)


@pytest.mark.parametrize(
    "opener, title",
    [
        ("_edit_parameters", "Edit System Parameters"),
        ("_edit_threshold", "Ignition Threshold Settings"),
    ],
)
def test_dialog_sliders_use_the_band(host, root, opener, title):
    getattr(host, opener)()
    scale = widgets(dialog(root, title), "TScale")[0]
    assert (float(scale.cget("from")), float(scale.cget("to"))) == THETA0_BAND


def test_menu_reset_restores_the_default(host):
    host.param_vars["baseline_threshold"].set(HIGH)
    host._reset_defaults()
    assert host.param_vars["baseline_threshold"].get() == DEFAULT
