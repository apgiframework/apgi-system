"""GUI actions report computed values or say that they did not run (no display needed)."""

import threading

import pytest

pytest.importorskip("tkinter")

from apgi_framework.gui import core_actions
from apgi_framework.ssot import experiments


class Var:
    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value


class Host(core_actions.CoreActionsMixin):
    def __init__(self, threshold="0.62"):
        self.apgi_params = {"threshold": Var(threshold)}
        self.current_results = None
        self.completed, self.errors, self.log = [], [], []
        self.done = threading.Event()

    def after(self, _delay, call, *args):
        call(*args)
        self.done.set()

    def log_to_console(self, message):
        self.log.append(message)

    def update_status(self, _message):
        pass

    def _on_test_complete(self, name, results):
        self.completed.append((name, results))

    def _on_test_error(self, name, message):
        self.errors.append((name, message))


@pytest.fixture(autouse=True)
def dialogs(monkeypatch):
    shown = []
    for kind in ("showinfo", "showwarning", "showerror"):
        monkeypatch.setattr(
            core_actions.messagebox, kind, lambda title, text, k=kind: shown.append((k, title))
        )
    return shown


def test_numeric_metrics_skips_text_private_and_non_finite_values():
    values = {"a": 1, "b": "x", "_c": 2, "d": float("nan"), "e": 0.5}
    assert core_actions.numeric_metrics(values) == {"a": 1.0, "e": 0.5}


def test_dynamics_action_runs_the_core():
    host = Host()
    host.run_surprise_dynamics_analysis()
    assert host.done.wait(60) and not host.errors
    assert host.completed[0][1]["source"] == experiments.SOURCE
    assert len(host.current_results["results"]["signal"]) > 100


@pytest.mark.parametrize("name", ["run_ai_benchmarking_experiment", "run_bayesian_estimation"])
def test_actions_without_data_produce_no_result(name, dialogs):
    host = Host()
    getattr(host, name)()
    assert host.current_results is None and host.completed == []
    assert "was not run" in host.log[0] and dialogs[0][0] == "showinfo"


def test_effect_size_needs_results(dialogs):
    host = Host()
    host.run_effect_size_analysis()
    assert host.completed == [] and dialogs == [("showwarning", "No Data")]


def test_non_numeric_entry_is_reported(dialogs):
    host = Host(threshold="abc")
    host.run_threshold_effects_experiment()
    assert host.completed == [] and dialogs == [("showerror", "Error")]
