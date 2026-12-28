# Quick Start Guide

Install APGI System, run a simulation and run a falsification test.

## 1. Install

You need Python 3.11, 3.12 or 3.13, and 2 GB of free disk space.

```bash
git clone https://github.com/apgiframework/apgi-system.git
cd apgi-system
python3.12 -m venv venv
source venv/bin/activate      # Windows: .\venv\Scripts\activate
make install
```

Check the installation:

```bash
python -m apgi_framework.cli validate-system
```

The output ends with a line that reports the overall status. For details, add `--detailed`.

## 2. Run a simulation

### In the GUI

```bash
make gui
```

Press **F5** to start, move a slider, and press **Ctrl+E** to export. The [GUI Guide](GUI-Guide.md) explains the tabs.

### In Python

```python
from apgi_framework.system import APGISystem

system = APGISystem(config_path="config/default.yaml")
results = system.run(duration_ms=1000.0)

print(results["ignition_count"])
print(system.get_state_summary())
```

### Through the REST API

```bash
make run
```

Then open <http://localhost:8000/docs>. See the [REST API reference](REST-API.md) for the routes and the [deployment guide](user/deployment_guide.md) for Docker.

## 3. Run a falsification test

### On the command line

```bash
python -m apgi_framework.cli run-test primary --trials 1000 --seed 42
```

The result appears in the terminal and in `results/`. To run all four tests:

```bash
python -m apgi_framework.cli run-batch --all-tests
```

### From Python

```python
from apgi_framework.main_controller import MainApplicationController

controller = MainApplicationController()
controller.initialize_system()

result = controller.get_falsification_tests()["primary"].run_test(n_trials=1000)
print(result.is_falsified, result.p_value, result.effect_size)

controller.shutdown_system()
```

### Read the result

The tests run on simulated trials, not on empirical data. `NOT FALSIFIED` means that the simulated data did not meet the falsification criterion. It is not evidence for the theory. See [Understanding results](USER-GUIDE.md#understanding-results).

## 4. Run the software tests

```bash
make test-unit
```

See the [testing guide](TESTING.md) for the other suites and for coverage.

## Common problems

| Problem | What to do |
| --- | --- |
| `ModuleNotFoundError` | Activate the virtual environment, then run `make install` |
| `System not initialized` | Call `controller.initialize_system()` first |
| The GUI does not open | See [GUI problems](TROUBLESHOOTING.md#gui-problems) |
| Port 8000 is in use | `lsof -i :8000` shows the process |

## Next steps

- [User Guide](USER-GUIDE.md): the falsification tests and the test runner in full
- [Tutorials](TUTORIALS.md): guided exercises
- [CLI Reference](CLI-REFERENCE.md): every command and option
- [Results Interpretation Guide](RESULTS-INTERPRETATION_GUIDE.md): statistics
- [Examples](../examples/): scripts you can run
- [Troubleshooting](TROUBLESHOOTING.md)
