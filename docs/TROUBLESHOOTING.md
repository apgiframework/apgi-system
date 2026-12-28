# Troubleshooting

Find the symptom, then try the steps in order.

## Contents

1. [First checks](#first-checks)
2. [Installation and imports](#installation-and-imports)
3. [Startup and validation](#startup-and-validation)
4. [Configuration](#configuration)
5. [Falsification tests](#falsification-tests)
6. [Results and data files](#results-and-data-files)
7. [GUI problems](#gui-problems)
8. [Command line](#command-line)
9. [Performance](#performance)
10. [Software tests](#software-tests)
11. [Reporting a problem](#reporting-a-problem)

## First checks

```bash
python --version
python -m apgi_framework.cli validate-system --detailed
tail -n 50 results/apgi_framework.log
```

The Python version must be 3.11, 3.12 or 3.13. For more detail in the log, put `--log-level DEBUG` before the command.

## Installation and imports

### `pip install` fails

1. Check the Python version.
2. Use a new virtual environment and the pinned versions:

   ```bash
   python3.12 -m venv venv
   source venv/bin/activate      # Windows: .\venv\Scripts\activate
   python -m pip install --upgrade pip
   make install
   ```

3. If a package has to be compiled, install the build tools. On Debian or Ubuntu:

   ```bash
   sudo apt-get install python3-dev build-essential
   ```

Do not install with `sudo pip`. It can damage the Python installation of the system.

### `ModuleNotFoundError`

The usual cause is that the active Python is not the one with the packages. It shows for `apgi_framework`, but also for `yaml` or `scipy`.

```bash
which python
python -c "import sys; print(sys.executable)"
```

If the path is not inside your virtual environment, activate it and run `make install` again.

### `No module named 'tkinter'`

| System | Command |
| --- | --- |
| Debian, Ubuntu | `sudo apt-get install python3-tk` |
| macOS with Homebrew | `brew install python-tk` |
| Windows | Run the Python installer again and select "tcl/tk" |

### A feature needs an optional package

`make install` installs what most features need. For one more group:

```bash
pip install -e ".[neural]" -c requirements.lock
```

The groups are listed in `pyproject.toml` under `[project.optional-dependencies]`.

## Startup and validation

### `System not initialized`

Call `initialize_system()` before you use the controller:

```python
from apgi_framework.main_controller import MainApplicationController

controller = MainApplicationController()
controller.initialize_system()
tests = controller.get_falsification_tests()
```

### Validation reports FAIL

1. Run `python -m apgi_framework.cli validate-system --detailed` to see which component fails.
2. Repeat it without `--config`. If it passes, the configuration file is the cause.
3. Test the equation on its own:

   ```python
   from apgi_framework.core import APGIEquation

   equation = APGIEquation()
   print(equation.calculate_surprise(1.0, 0.8, 2.0, 1.5, 1.3))
   ```

4. Check the installation: `python -m apgi_framework.installation_validator`.

## Configuration

### The file seems to be ignored

- Put `--config` before the command: `python -m apgi_framework.cli --config config.json run-test primary`.
- Check the path. A missing file does not stop the program; it uses the defaults.
- Look for `Failed to load config` in the output. An invalid file is replaced by the defaults.
- Check the syntax: `python -m json.tool config.json`.

### `Missing required parameter`

A file with an `apgi_parameters` section must contain all seven parameters. Start from a complete file:

```bash
python -m apgi_framework.cli generate-config --output config.json
```

### A value is outside its range

See the [parameter table](CLI-REFERENCE.md#parameters). A threshold such as 3.5 comes from versions before SSOT v1.2; the band is now 0.25–0.85 AU. The REST API and the simulation read `config/default.yaml`, and [Configuration Validation](CONFIG-VALIDATION.md) explains how it is checked.

### `set-params` has no effect

The command does not save anything. Put the values in a configuration file.

## Falsification tests

### A test takes too long

Stop it with Ctrl+C and start with 100 trials. A primary test with 1,000 trials should take a few seconds.

### Results differ between runs

Without a seed, each run draws new random trials. Use `--seed`, or in Python:

```python
controller.config_manager.update_experimental_config(random_seed=42)
```

### Results are always the same

A seed is set, on the command line or as `random_seed` in the configuration file.

### Changing the threshold does not change the result

That is expected. The falsification tests do not read the model parameters.

### Statistical power says "not computed"

That is expected. The tests do not calculate it at present.

### Overflow or invalid value warnings

Return the parameters to their typical range, and keep the numerical checks on: `APGIEquation(numerical_stability=True)`.

## Results and data files

### No result file

1. Look for `Results saved to` in the output. It gives the path.
2. Put `--output-dir` before the command.
3. Check that the directory is writable and the disk is not full: `ls -ld results` and `df -h`.

### `JSONDecodeError` when loading a result

The file is damaged or incomplete. Check it with `python -m json.tool FILE`, look at its size, and run the test again if necessary.

### `KeyError` when reading a result

The four tests save different fields. Print `sorted(data)` to see what a file contains, and see [Understanding results](USER-GUIDE.md#understanding-results).

### A large data file does not fit in memory

Read it in parts:

```python
import pandas as pd

for chunk in pd.read_csv("large_data.csv", chunksize=10_000):
    print(chunk.describe())
```

## GUI problems

### The GUI does not start

1. Check Tkinter and Matplotlib: `python -c "import tkinter, matplotlib"`.
2. Start it from a terminal in the repository root with `make gui`, and read the error message.
3. On a server or in a container there is no display. Use a virtual one: `xvfb-run -a make gui`.

### The window stops responding

Lower the speed slider and the number of trials. For long tests, use the command line.

### Plots stay empty

- Simulation GUI: check that the simulation is running, not paused, then reset with F8.
- Test GUI: plots appear only after a test has finished.

The [GUI Guide](GUI-Guide.md) covers the controls.

## Command line

### `No module named apgi_framework.cli`

Activate the virtual environment, or run the command from the repository root.

### `unrecognized arguments: --output-dir`

`--output-dir` and `--log-level` are global options. Put them before the command. The same applies to `--config`, except with `run-test`.

### `invalid choice`

The command name is wrong, for example `test` instead of `run-test`. See `python -m apgi_framework.cli --help`.

## Performance

| Symptom | What to do |
| --- | --- |
| Slow runs | Use fewer trials, do not use `DEBUG` logging, close other programs |
| High memory use | Split the work into several runs and save each one. In the GUI, use a smaller buffer |
| High CPU load | Lower `--max-workers`, and do not use `--parallel` |

To see where the time goes:

```bash
python -m cProfile -s cumulative -m apgi_framework.cli run-test primary --trials 1000 | head -40
```

## Software tests

### Collection errors

```bash
python -c "import apgi_framework"
pytest tests/unit/test_module_deprecations.py --no-cov
```

If the import fails, fix the installation first.

### Tests hang or need a display

GUI tests need a display. Use `xvfb-run -a pytest ...`, or leave them out with `-m "not gui"`. Leave slow tests out with `-m "not slow"`.

### Find a failing test

```bash
pytest --lf --no-cov -x --tb=long
```

## Reporting a problem

1. Search the [existing issues](https://github.com/apgiframework/apgi-system/issues).
2. Try again in a new virtual environment with the latest version.
3. Open an issue with:
   - the exact command or the shortest code that shows the problem
   - what you expected and what happened, with the full traceback
   - the relevant lines of the log
   - the output of this command:

     ```bash
     python -c "import platform, sys, numpy, scipy; print(sys.version, platform.platform(), numpy.__version__, scipy.__version__)"
     ```

Remove personal data, participant data, tokens and passwords before you post. Do not describe security problems in a public issue; see the [security policies](SECURITY-POLICIES.md).
