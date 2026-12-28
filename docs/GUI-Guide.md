# GUI Guide

How to use the desktop interfaces of APGI System. For a list of every GUI script, see [GUI Entry Points](GUI-ENTRY-POINTS.md).

## Contents

1. [Which GUI to use](#which-gui-to-use)
2. [Simulation GUI](#simulation-gui)
3. [Falsification test GUI](#falsification-test-gui)
4. [Parameter estimation GUI](#parameter-estimation-gui)
5. [Troubleshooting](#troubleshooting)

## Which GUI to use

| Goal | Command |
| --- | --- |
| Run a simulation and watch it live | `make gui` |
| The same simulation in the smaller modular GUI | `apgi-gui`, or `python -m apgi_gui.cli --config config/default.yaml` |
| Run falsification tests | `make gui-main` |
| Estimate θ₀, Πᵢ and β from the three tasks | [Parameter estimation GUI](#parameter-estimation-gui) |
| Choose from all tools in one window | `python GUI-Launcher.py` |

Install the dependencies first with `make install`. The GUIs use Tkinter, which some Linux distributions package separately (`sudo apt-get install python3-tk`).

## Simulation GUI

`make gui` opens a window with a control panel on the left and visualization tabs on the right.

```text
┌───────────────────────────┬──────────────────────────────────────────────┐
│ Start  Pause  Stop  Reset │ Neural Activity | Interoception | Metrics |  │
│ Speed  0.1x to 10x        │ Self-Model | Oscillations | State Space      │
├───────────────────────────┤                                              │
│ System status             │                                              │
│ Quick parameters          │                 Live plots                   │
│ Event log                 │                                              │
└───────────────────────────┴──────────────────────────────────────────────┘
```

### First run

1. Press **F5** or click **Start**.
2. Let the simulation run for 10 to 20 seconds to get a baseline.
3. Move one slider in **Quick Parameters** and watch the plots. Changes apply at once.
4. Press **F6** to pause and look through the tabs.
5. Press **Ctrl+E** to export the data.

### Visualization tabs

| Tab | Shows |
| --- | --- |
| Neural Activity | Ignition events, workspace activity, precision, free energy |
| Interoception | Heart rate, cortisol, allostatic load, metabolic reserves |
| System Metrics | Somatic markers, gamma power (30–80 Hz), beta power (12–30 Hz), frame rate, memory |
| Self-Model | Coherence |
| Oscillations | Signals and spectrum |
| State Space | 3D trajectory of free energy, precision and allostatic load; color shows time |

The modular GUI (`apgi-gui`) has the first three tabs only.

### Reading the plots

- **Ignition events (red dots):** each dot is one simulated ignition. Gaps are suppressed or refractory periods.
- **Workspace (blue line):** 0 is idle, 1 is broadcasting.
- **Precision:** green is exteroceptive, red is interoceptive. Higher precision gives that signal more weight.
- **Free energy (purple line):** the size of the prediction error.
- **Allostatic load:** rises under stress and decays during recovery.
- **Metabolic reserves:** a budget from 0 to 100. Each ignition costs 7.5 with the default configuration.
- **Coherence:** the plot marks 0.7 as the normal level and 0.4 as the depersonalization level.

These are outputs of a simulation, not measurements.

### Parameters

| Slider | Range |
| --- | --- |
| Ignition Threshold | `apgi-gui`: 0.25–0.85 AU. `make gui`: 1.0–5.0, a scale from before SSOT v1.2 |
| Extero Precision | 0.1–10.0 |
| Intero Precision | 0.1–10.0 |
| Arousal, Stress, Activity Level | 0.0–1.0 |
| Learning Rate | 0.001–0.1 |
| Attention Gain | 0.5–3.0 |

### Menus

| Menu | Contents |
| --- | --- |
| File | New session, load or save a YAML configuration, export data (CSV, JSON), export a plot (PNG, PDF), auto-save, exit |
| Edit | System parameters, precision settings, ignition threshold, reset to defaults |
| Simulation | Start, pause, stop, reset, run a preset task |
| View | Show or hide panels and tabs, zoom |
| Tools | Trigger an ignition event, induce a stressor, modulate precision, inject sensory input, set the body state, system diagnostics |
| Analysis | Ignition statistics, energy budget, somatic markers, self-model coherence, statistical analysis, report |
| Help | Documentation, keyboard shortcuts, about |

The preset tasks are Attentional Blink, Change Blindness, Binocular Rivalry, Masking Paradigm and Iowa Gambling Task.

### Keyboard shortcuts

| Shortcut | Action |
| --- | --- |
| F5 / F6 / F7 / F8 | Start / pause or resume / stop / reset |
| Ctrl+N | New session |
| Ctrl+O | Load configuration |
| Ctrl+E | Export data |
| Ctrl+Q | Exit |

Only in `make gui`:

| Shortcut | Action |
| --- | --- |
| Ctrl+P / Ctrl+L | Show or hide the parameter panel / log panel |
| Ctrl+Tab / Ctrl+Shift+Tab | Next / previous tab |
| Tab / Shift+Tab | Next / previous control |
| Ctrl++ / Ctrl+- / Ctrl+0 | Zoom in / zoom out / fit |
| F1 | Help |

In `apgi-gui`, Ctrl+S also saves the configuration, and macOS uses ⌘ in place of Ctrl.

### Example: stress and ignition

1. Start the simulation and wait 10 seconds.
2. Raise **Stress Level** in small steps.
3. Compare the threshold and the number of ignition events with the baseline.
4. Export the data and create a report with **Analysis → Generate Report**.

### Tips

- Change one parameter at a time, and save the configuration under a meaningful name.
- Export before a reset. A reset clears the buffers.
- Compare tabs during the same run to see how one event affects every subsystem.

### How it works

The simulation runs in its own thread, and the main thread redraws the plots. Buffers hold the last 1,000 samples by default. In `make gui` you can set the size from 100 to 10,000.

## Falsification test GUI

`make gui-main` opens the APGI Application GUI for the four falsification tests:

| Test | Question |
| --- | --- |
| Primary | Do ignition signatures and consciousness dissociate? |
| Consciousness without ignition | Are there conscious reports without ignition signatures? |
| Threshold insensitivity | Does the outcome depend on the signature thresholds? |
| Soma-bias | Does a somatic bias change the outcome? |

1. Set the parameters and the number of trials.
2. Choose a test and run it.
3. Follow the progress display and the log.
4. Read the result, and export it if you need it.

See [Falsification GUI](user/falsification-gui.md) for the tabs and the configuration file format, and [Understanding results](USER-GUIDE.md#understanding-results) before you interpret an outcome.

## Parameter estimation GUI

This GUI runs three tasks and records the data for three parameters:

| Parameter | Task | Default trials |
| --- | --- | --- |
| θ₀, ignition threshold | Detection task (visual or auditory) | 200 |
| Πᵢ, interoceptive precision | Heartbeat detection task | 60 |
| β, somatic bias | Dual-modality oddball task | 120 |

### Launch

```python
from pathlib import Path

from apgi_framework.gui import launch_gui

launch_gui(Path("data/parameter_estimation.db"))
```

To change the task settings first:

```python
from pathlib import Path

from apgi_framework.gui.parameter_estimation_gui import ParameterEstimationGUI

gui = ParameterEstimationGUI(Path("data/parameter_estimation.db"), title="My Experiment")
gui.task_configurator.update_detection_config(n_trials=250, modality="visual")
gui.task_configurator.update_heartbeat_config(n_trials=60, initial_asynchrony_ms=300.0)
gui.task_configurator.update_oddball_config(n_trials=120, deviant_probability=0.2)
gui.run()
```

### Run a session

1. In **Session Setup**, enter the participant ID and the researcher, then click **Start New Session**.
2. Open **Detection Task**, **Heartbeat Task** or **Oddball Task**, set the number of trials and click **Run Task**.
3. Watch progress and data quality in **Monitoring**.
4. Click **End Session** when you finish.

Sessions, trials and parameter estimates are stored in the SQLite database you named at launch.

The hardware drivers have been tested only on simulated devices. See the [conformance record](SSOT-V1.2-CONFORMANCE.md) before you plan work with participants.

### Data quality checks

| Signal | Check |
| --- | --- |
| EEG | Electrode impedance (aim for less than 10 kΩ), amplifier connection, electrical interference |
| Eye tracker | Calibration, lighting, participant position |
| Cardiac | Sensor placement, cables |

## Troubleshooting

| Problem | What to do |
| --- | --- |
| The GUI does not start | Run `python -c "import tkinter, matplotlib"`. Install what is missing |
| No display (server, container) | `xvfb-run -a make gui` |
| Slow updates | Lower the speed slider, close other applications, hide panels with Ctrl+P and Ctrl+L |
| Plots do not update | Check that the simulation is not paused, then reset with F8 |
| High memory use | Export the data, reset, and use a smaller buffer |

More help: [Troubleshooting](TROUBLESHOOTING.md).
