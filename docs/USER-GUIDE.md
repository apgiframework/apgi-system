# User Guide

This guide covers the falsification tests, how to read and manage their results, and the test runner for the software itself. New here? Start with the [Quick Start Guide](QUICK-START-GUIDE.md).

## Contents

1. [What falsification testing does](#what-falsification-testing-does)
2. [Running falsification tests](#running-falsification-tests)
3. [Parameters and configuration](#parameters-and-configuration)
4. [Understanding results](#understanding-results)
5. [Managing results](#managing-results)
6. [Reporting results](#reporting-results)
7. [Test runner (apgi-test)](#test-runner-apgi-test)
8. [Using the tests in CI](#using-the-tests-in-ci)

## What falsification testing does

A theory is testable if some result would count against it. The framework implements four such criteria:

| Test | Result that would count against the theory |
| --- | --- |
| Primary | Full ignition signatures without consciousness |
| Consciousness without ignition | Conscious reports without ignition signatures |
| Threshold insensitivity | An outcome that does not depend on the thresholds |
| Soma-bias | No preferential weighting of interoceptive signals |

**The tests currently run on simulated trials.** They check that the analysis works from trial to decision. They do not use empirical data, and their outcome is not evidence for or against the theory. Each result carries the note `simulated trials; not empirical data`.

## Running falsification tests

### On the command line

```bash
python -m apgi_framework.cli run-test primary --trials 1000 --seed 42
python -m apgi_framework.cli run-batch --all-tests
```

The [CLI Reference](CLI-REFERENCE.md) lists all commands and options.

### In the GUI

```bash
make gui-main
```

See the [GUI Guide](GUI-Guide.md#falsification-test-gui).

### In Python

```python
from apgi_framework.main_controller import MainApplicationController

controller = MainApplicationController()
controller.config_manager.update_experimental_config(random_seed=42)
controller.initialize_system()

tests = controller.get_falsification_tests()
result = tests["primary"].run_test(n_trials=1000)
print(result.is_falsified, result.p_value)

controller.shutdown_system()
```

The keys are `primary`, `consciousness_without_ignition`, `threshold_insensitivity` and `soma_bias`. Set the seed before `initialize_system()`.

## Parameters and configuration

Create a configuration file and pass it before the command:

```bash
python -m apgi_framework.cli generate-config --output config.json
python -m apgi_framework.cli --config config.json run-test primary
```

- The model parameters, their ranges and the file format are in the [CLI Reference](CLI-REFERENCE.md#parameters).
- `set-params` does not save anything. Use a file for values you want to keep.
- The falsification tests do not read the model parameters. To see what a parameter does, change it in a simulation: [Tutorial 1](TUTORIALS.md#tutorial-1-explore-the-model-in-the-gui).
- Start with 100 trials to check your setup, then use 1,000 or more.

## Understanding results

### Primary test

The primary test returns a result object, and the CLI saves the same fields as JSON:

| Field | Meaning |
| --- | --- |
| `is_falsified` | Whether the simulated data met the falsification criterion |
| `p_value` | p-value of the statistical test |
| `effect_size` | Phi, the association between ignition and consciousness across trials. It is not Cohen's d |
| `confidence_level` | Confidence level of the test, fixed at 0.95. It is not the probability that the result is right |
| `statistical_power` | Not computed at present (`null`) |
| `ignition_without_consciousness_rate`, `consciousness_without_ignition_rate`, `both_present_rate`, `both_absent_rate` | Share of trials in each of the four cases |
| `n_trials`, `n_participants` | Sample size |
| `data_source` | `simulated trials; not empirical data` |

### The other three tests

They return a dictionary. `framework_falsified` holds the decision, `interpretation` explains it, and the rest is specific to the test.

### Interpretation

- **FALSIFIED** means that the simulated trials met the criterion. Check the settings and repeat the test with other seeds.
- **NOT FALSIFIED** means only that they did not meet it. It does not confirm the theory.
- The p-value says how surprising the data would be without an effect. It says nothing about the size of the effect or the truth of the theory.

The [Results Interpretation Guide](RESULTS-INTERPRETATION_GUIDE.md) explains effect sizes, p-values and confidence intervals in general.

## Managing results

Results go to `results/` unless you give another directory with `--output-dir` before the command. The log is `results/apgi_framework.log`.

- Use one directory per experiment, and keep the configuration file in it.
- Name directories by date and purpose, for example `results/2026-01-07_primary_seeds`.
- Note the seed, the number of trials and the software version.
- Back up results you need. Keep configuration files in version control.

[Tutorial 3](TUTORIALS.md#tutorial-3-analyze-saved-results) shows how to load and compare result files.

## Reporting results

1. State that the data are simulated.
2. Report the decision, the p-value, the effect size and its type, and the number of trials.
3. Report every test you ran, not only the notable ones.
4. Give the seed, the configuration and the version, so that others can repeat the run.
5. Name the limits of the result, and separate statistical from practical importance.

## Test runner (apgi-test)

`apgi-test` runs the software tests of this repository. It is unrelated to the falsification tests.

```bash
apgi-test cli --run-all
apgi-test cli --run-unit
apgi-test cli --run-integration
apgi-test cli --test-pattern "test_core_*.py"
apgi-test cli --coverage-report
apgi-test gui --theme dark
```

Run it from the repository root. Without one of these options, `apgi-test cli` opens a menu with the same choices and the test history.

| Option | Default | Meaning |
| --- | --- | --- |
| `--config` | none | JSON configuration file. `config/test_config_template.json` is a template |
| `--project-root` | current directory | Project to test |
| `--log-level` | `INFO` | Amount of log output |
| `--max-workers` | 4 | Parallel workers |
| `--coverage-threshold` | 0.8 | Coverage goal, 0.0–1.0 |
| `--theme` | `default` | GUI only: `default`, `dark` or `light` |

To write tests, or to run them with pytest, see the [testing guide](TESTING.md).

## Using the tests in CI

The workflows in `.github/workflows/` run the tests for this repository; [CI Gates](CI-GATES.md) explains them. For a fork or another CI system, this is enough:

```yaml
name: Tests
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - run: make install
      - run: make test-unit
```

## More help

- [Troubleshooting](TROUBLESHOOTING.md)
- [Tutorials](TUTORIALS.md)
- [Examples](../examples/)
- [Logging](developer/logging-configuration.md)
