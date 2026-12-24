"""GUI actions that report only what was computed.

Shared by ``APGI_Application_GUI.py`` and ``apps/gui_template.py``. An action here either
runs the canonical APGI v1.2 simulation, summarizes results that are already loaded, or
says that it cannot run and what it would need. It never substitutes example numbers.
"""

import datetime
import threading
from tkinter import messagebox
from typing import Any, Callable, Dict, List, Mapping

import numpy as np

from apgi_framework.ssot import core, experiments


def numeric_metrics(results: Any) -> Dict[str, float]:
    """The finite scalar numbers a result object or mapping holds."""
    source = results if isinstance(results, Mapping) else getattr(results, "__dict__", {})
    return {
        str(name): float(value)
        for name, value in source.items()
        if isinstance(value, (bool, int, float, np.number))
        and not str(name).startswith("_")
        and np.isfinite(value)
    }


def simulated_signatures(seed: int = 0) -> Dict[str, Dict[str, Any]]:
    """One conscious-condition draw from each neural signature simulator."""
    from apgi_framework.simulators.bold_simulator import BOLDSimulator
    from apgi_framework.simulators.gamma_simulator import GammaSimulator
    from apgi_framework.simulators.p3b_simulator import P3bSimulator

    simulators = {
        "p3b": P3bSimulator(random_seed=seed),
        "gamma": GammaSimulator(random_seed=seed),
        "bold": BOLDSimulator(random_seed=seed),
    }
    return {
        name: dict(vars(sim.generate_conscious_signature()))  # type: ignore[attr-defined]
        for name, sim in simulators.items()
    }


class CoreActionsMixin:
    """Simulation, analysis and clinical actions for the APGI Tk applications.

    The host class supplies ``after``, ``log_to_console``, ``update_status``,
    ``apgi_params``, ``current_results``, ``_on_test_complete`` and ``_on_test_error``.
    """

    apgi_params: Dict[str, Any]
    current_results: Any
    after: Callable[..., Any]
    log_to_console: Callable[[str], None]
    update_status: Callable[[str], None]
    _on_test_complete: Callable[..., None]
    _on_test_error: Callable[..., None]

    # ------------------------------------------------------------------ helpers

    def _unavailable(self, name: str, needs: str) -> None:
        message = f"{name} was not run. {needs}"
        self.log_to_console(message)
        messagebox.showinfo(name, message)
        self.update_status("Ready")

    def _run_core_experiment(self, name: str, compute: Callable[[], Dict[str, Any]]) -> None:
        self.log_to_console(f"Running {name} (in-silico simulation)...")
        self.update_status(f"Running {name}...")

        def work() -> None:
            try:
                results = {**compute(), "timestamp": datetime.datetime.now().isoformat()}
                self.current_results = results
                self.after(0, self._on_test_complete, name, results)
            except Exception as exc:
                self.after(0, self._on_test_error, name, str(exc))

        threading.Thread(target=work, daemon=True).start()

    def _entry(self, key: str) -> float:
        return float(self.apgi_params[key].get())

    def _run_with_entry(
        self, name: str, key: str, compute: Callable[[float], Dict[str, Any]]
    ) -> None:
        try:
            value = self._entry(key)
        except (KeyError, ValueError) as exc:
            messagebox.showerror("Error", f"{name} needs a numeric '{key}' value: {exc}")
            self.update_status("Ready")
            return
        self._run_core_experiment(name, lambda: compute(value))

    def _current_or_warn(self) -> Dict[str, Any]:
        if self.current_results:
            return dict(self.current_results)
        self.log_to_console("Warning: No current results available for analysis")
        messagebox.showwarning("No Data", "Please run or load an experiment first.")
        self.update_status("Ready")
        return {}

    # -------------------------------------------------------------- experiments

    def run_threshold_effects_experiment(self) -> None:
        """Sweep the threshold setpoint around the GUI value."""
        self._run_with_entry("Threshold Effects", "threshold", experiments.threshold_effects)

    def run_somatic_markers_experiment(self) -> None:
        """Sweep the somatic marker estimate across its range."""
        self._run_core_experiment("Somatic Markers", experiments.somatic_marker_effects)

    def run_precision_effects_experiment(self) -> None:
        """Sweep cholinergic gain on exteroceptive precision."""
        self._run_core_experiment("Precision Effects", experiments.precision_effects)

    def run_interoceptive_gating_experiment(self) -> None:
        """Sweep noradrenergic gain on interoceptive precision."""
        self._run_core_experiment("Interoceptive Gating", experiments.interoceptive_gating)

    def run_dynamic_threshold_experiment(self) -> None:
        """Run one session with allostatic threshold adaptation on."""
        self._run_with_entry("Dynamic Threshold", "threshold", experiments.dynamic_threshold)

    def run_ai_benchmarking_experiment(self) -> None:
        """AI benchmarking has no in-app implementation."""
        self._unavailable(
            "AI Benchmarking",
            "It needs trained agents and a human reference dataset, and neither ships with "
            "this application.",
        )

    # ----------------------------------------------------------------- analyses

    def run_bayesian_estimation(self) -> None:
        """Bayesian estimation needs trial-level data."""
        self._unavailable(
            "Bayesian Estimation",
            "It needs recorded trial-level data. Fit it with apgi_framework.analysis.",
        )

    def run_effect_size_analysis(self) -> None:
        """Paired effect size between the extreme conditions of the loaded sweep."""
        current = self._current_or_warn()
        if not current:
            return
        try:
            effect = experiments.paired_effect_size(current.get("results") or {})
        except (AttributeError, ValueError) as exc:
            self._unavailable("Effect Size Analysis", f"It cannot use these results: {exc}.")
            return
        self.current_results["effect_sizes"] = effect
        self._on_test_complete("Effect Size Analysis", effect)

    def run_neural_signature_analysis(self) -> None:
        """Draw simulated neural signatures and attach them to the current results."""
        try:
            signatures = simulated_signatures()
        except Exception as exc:
            self._on_test_error("Neural Signature Simulation", str(exc))
            return
        self.current_results = {
            **(self.current_results or {"test": "Neural Signature Simulation"}),
            "neural_signatures": {
                "timestamp": datetime.datetime.now().isoformat(),
                "source": "neural signature simulators; not recorded data",
                "signatures": signatures,
            },
        }
        self._on_test_complete("Neural Signature Simulation", signatures)

    def run_surprise_dynamics_analysis(self) -> None:
        """Simulate one session at the GUI threshold and report its dynamics."""

        def compute(theta0: float) -> Dict[str, Any]:
            run = experiments.simulate_session({"theta0": theta0})
            return {
                "test": "Surprise Dynamics",
                "source": experiments.SOURCE,
                "parameters": {**core.OP_V12, "theta0": theta0, "seed": run["seed"]},
                "results": {
                    key: value.tolist()
                    for key, value in run.items()
                    if isinstance(value, np.ndarray)
                },
                "metrics": {
                    "signal_mean": float(run["signal"].mean()),
                    "signal_sd": float(run["signal"].std()),
                    "propensity_mean": float(run["propensity"].mean()),
                    "ignition_rate_hz": run["ignition_rate_hz"],
                },
            }

        self._run_with_entry("Surprise Dynamics", "threshold", compute)

    # ----------------------------------------------------------------- clinical

    def run_disorder_classification(self) -> None:
        """No classifier trained on clinical data ships with the application."""
        self._unavailable(
            "Disorder Classification",
            "It needs a classifier trained on labelled clinical recordings, and none is "
            "supplied. This software is not a diagnostic device.",
        )

    def run_clinical_parameter_extraction(self) -> None:
        """Clinical parameters need a recorded task battery."""
        self._unavailable(
            "Clinical Parameter Extraction",
            "It needs a recorded task battery. Use apgi_framework.clinical."
            "ClinicalParameterExtractor.extract_parameters_from_battery.",
        )

    def run_patient_profile_analysis(self) -> None:
        """Collect the loaded results into one record, with no clinical inference."""
        current = self._current_or_warn()
        if not current:
            return
        profile: Dict[str, Any] = {
            "created": datetime.datetime.now().isoformat(),
            "note": "Collected results only. No risk, prognosis or treatment is inferred.",
            **{
                key: current[key]
                for key in (
                    "test",
                    "source",
                    "timestamp",
                    "parameters",
                    "metrics",
                    "neural_signatures",
                    "effect_sizes",
                )
                if key in current
            },
        }
        self.current_results["profile"] = profile
        self._on_test_complete("Profile Summary", profile)

    # -------------------------------------------------------------- signal tests

    def _needs_recording(self, name: str, needs: str) -> None:
        self._unavailable(name, f"It needs {needs}. Use the apgi_framework.neural processors.")

    def run_p3b_test(self) -> None:
        """P3b extraction needs an EEG recording."""
        self._needs_recording("P3b Test", "an epoched EEG recording")

    def run_gamma_plv_test(self) -> None:
        """Phase locking needs multichannel data."""
        self._needs_recording("Gamma PLV Test", "a multichannel EEG recording")

    def run_eold_test(self) -> None:
        """Oscillatory analysis needs a recording."""
        self._needs_recording("EOLD Test", "a local field potential or EEG recording")

    def run_p3d_tests(self) -> None:
        """P3d analysis needs a recording."""
        self._needs_recording("P3d Tests", "an epoched EEG recording")

    # -------------------------------------------------------------------- plots

    def _show_figure(self, title: str, figure: Any) -> None:
        import tkinter as tk

        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

        window = tk.Toplevel(self)  # type: ignore[arg-type]
        window.title(title)
        canvas = FigureCanvasTkAgg(figure, master=window)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.update_status("Ready")

    def plot_parameter_space(self) -> None:
        """Bar chart of the numeric parameters of the current results."""
        current = self._current_or_warn()
        if not current:
            return
        parameters = numeric_metrics(current.get("parameters") or {})
        if not parameters:
            self._unavailable("Parameter Plot", "The current results hold no numeric parameters.")
            return
        self._show_figure("Parameter Values", parameter_figure(parameters))

    def plot_time_series(self) -> None:
        """Signal, threshold and propensity of one simulated session."""
        try:
            theta0 = self._entry("threshold")
            run = experiments.simulate_session({"theta0": theta0}, duration_s=20.0)
        except (KeyError, ValueError) as exc:
            messagebox.showerror("Plot Error", f"Failed to simulate a session: {exc}")
            return
        self._show_figure("Simulated Session", session_figure(run))


def parameter_figure(parameters: Mapping[str, float]) -> Any:
    """Horizontal bars, one per parameter, each labelled with its value."""
    from matplotlib.figure import Figure

    figure = Figure(figsize=(8, 0.4 * len(parameters) + 1.5), layout="constrained")
    axes = figure.add_subplot()
    names: List[str] = list(parameters)
    bars = axes.barh(names, [parameters[name] for name in names], color="#2E86AB")
    axes.bar_label(bars, fmt="%.3g", padding=3)
    axes.invert_yaxis()
    axes.set_xlabel("Value (each in its own unit)")
    axes.set_title("Parameter values")
    return figure


def session_figure(run: Mapping[str, Any]) -> Any:
    """Decision-time signal against threshold, with the ignition propensity below."""
    from matplotlib.figure import Figure

    figure = Figure(figsize=(9, 6), layout="constrained")
    top, bottom = figure.subplots(2, 1, sharex=True)
    top.plot(run["time_s"], run["signal"], color="#2E86AB", linewidth=1, label="Signal S")
    top.plot(run["time_s"], run["threshold"], color="#A23B72", linewidth=1.5, label="Threshold θ")
    events = run["time_s"][run["ignition"] > 0]
    top.plot(events, np.zeros_like(events), "k|", markersize=12, label="Ignition")
    top.set_ylabel("AU")
    top.legend(loc="upper right")
    top.set_title("Simulated session (synthetic input, not recorded data)")
    bottom.plot(run["time_s"], run["propensity"], color="#2E86AB", linewidth=1)
    bottom.set_ylabel("Propensity B_t")
    bottom.set_ylim(0, 1)
    bottom.set_xlabel("Time (s)")
    return figure
