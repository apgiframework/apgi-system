# Testing Guide

How the tests of APGI System are organized, how to run them, and how to write new ones. This guide is about software tests. For the falsification tests of the theory, see the [User Guide](USER-GUIDE.md).

## Contents

1. [Running tests](#running-tests)
2. [Organization](#organization)
3. [Writing tests](#writing-tests)
4. [Property-based tests](#property-based-tests)
5. [Fixtures and strategies](#fixtures-and-strategies)
6. [Coverage](#coverage)
7. [Continuous integration](#continuous-integration)
8. [Known gaps](#known-gaps)

## Running tests

Install the development dependencies first (`make install`).

| Goal | Command |
| --- | --- |
| Everything | `make test` |
| Unit tests | `make test-unit` |
| Integration tests | `make test-integration` |
| Property-based tests | `make test-property` |
| Tests with a coverage analysis | `make test-coverage` |
| HTML coverage report | `make coverage-report` |
| Coverage gaps, from an existing `coverage.json` | `make coverage-gaps` |
| Tests in a GUI | `make gui-tests` |

With pytest directly:

```bash
# One file, one test, or a name pattern
pytest tests/framework/test_equation.py
pytest tests/unit -k "ignition"

# Without slow tests
pytest -m "not slow"

# Quick feedback: no coverage, stop at the first failure
pytest tests/unit --no-cov -x

# Tests that failed last time
pytest --lf
```

GUI tests need a display. On a server, put `xvfb-run -a` before the command.

The framework also has its own test runner, `apgi-test`, and test commands in the CLI. See [Test runner](USER-GUIDE.md#test-runner-apgi-test) and the [CLI Reference](CLI-REFERENCE.md#test-suite-commands).

## Organization

| Location | Contents |
| --- | --- |
| `tests/unit/` | Single functions and classes, and the policy scripts |
| `tests/integration/` | Workflows across components |
| `tests/property/` | Property-based tests with Hypothesis |
| `tests/framework/` | Framework internals |
| `tests/acquisition/` | Acquisition drivers and offline upload, against simulated devices |
| `tests/test_*.py` | Older tests that are not sorted into a folder |
| `apgi_framework/tests/`, `research/` | Tests that live next to the code |
| `benchmarks/` | Performance benchmarks |

Markers are strict: pytest rejects a marker that `pyproject.toml` does not list.

| Marker | Meaning |
| --- | --- |
| `unit` | A single component |
| `integration` | Several components together |
| `property` | Uses Hypothesis |
| `slow` | Takes a long time |
| `edge_case` | Boundary conditions |
| `gui` | Needs a display |
| `device_mock` | Acquisition gate with simulated devices |
| `offline_upload` | Acquisition gate for network loss and recovery |

## Writing tests

Name the file `test_<module>.py` and the function after the behavior. Arrange, act, assert:

```python
import pytest

from apgi_framework.core import APGIEquation


@pytest.mark.unit
def test_surprise_is_finite_for_typical_inputs() -> None:
    equation = APGIEquation()

    surprise = equation.calculate_surprise(1.0, 0.8, 2.0, 1.5, 1.3)

    assert surprise == pytest.approx(surprise)  # not NaN
    assert surprise >= 0
```

Good practice:

- Test your code, not pytest or Hypothesis.
- Test boundaries and invalid input, not only the normal case.
- Use a mock to replace hardware or the network, not to make a test pass.
- Keep tests independent of each other and of their order.
- Fix a failing test or the code. Do not skip it.
- Mark a test that takes more than a second as `slow`, and give expensive fixtures session scope.

## Property-based tests

State something that must hold for every valid input, and let Hypothesis look for a counterexample:

```python
from hypothesis import given

from tests.strategies import belief_states


@given(belief_states())
def test_beliefs_are_normalized(belief) -> None:
    assert abs(belief.sum() - 1.0) < 1e-6
```

The variable `HYPOTHESIS_PROFILE` sets the number of examples. The default is `dev`.

| Profile | Examples |
| --- | --- |
| `dev` | 20 |
| `ci` | 100 |
| `thorough` | 1,000 |

```bash
HYPOTHESIS_PROFILE=thorough pytest tests/unit
```

`tests/property/conftest.py` loads its own profile, so this variable does not change the tests in `tests/property/`.

## Fixtures and strategies

Shared fixtures in `tests/conftest.py`:

| Fixture | Provides |
| --- | --- |
| `config`, `mock_config_minimal` | The default configuration, a minimal one |
| `apgi_framework` | A fresh `APGISystem` |
| `body_model` | A body model |
| `random_observation`, `random_body_state` | Random inputs |
| `valid_belief_state`, `valid_precision` | Valid model values |
| `empty_input_cases`, `boundary_values`, `invalid_inputs` | Edge cases |
| `sample_time_series` | Time series data |
| `test_data_dir` | A temporary directory |
| `performance_timer` | A timer |
| `db` | A database session |

Hypothesis strategies in `tests/strategies.py` include `observation_strategy`, `belief_state_strategy`, `body_state_strategy`, `config_strategy`, `precision_weighted_error_strategy`, `metabolic_reserve_strategy`, `allostatic_load_strategy` and `somatic_marker_gain_strategy`.

## Coverage

pytest measures line and branch coverage of `apgi_framework` and `api` by default. The settings are in `pyproject.toml`; GUI scripts and test files are excluded. Each run writes `htmlcov/index.html`, `coverage.json` and `coverage.xml`.

```bash
# One module only
pytest tests/unit --cov=apgi_framework.analysis --cov-report=term-missing
```

To run a quick test without coverage, add `--no-cov`. CI currently sets no minimum, so a drop in coverage does not fail the build. Aim for tests that check behavior rather than a percentage.

## Continuous integration

| Workflow | Runs |
| --- | --- |
| `ci.yml` | Test matrix across operating systems and Python versions |
| `test.yml` | Tests, Docker image and documentation |
| `ci-cd.yml` | Full pipeline; publishes the Docker image |
| `automated-testing.yml` | Tests, also once a day |
| `security.yml`, `audit.yml` | Security scans and the weekly dependency audit |

[CI Gates](CI-GATES.md) lists the checks that a pull request must pass.

## Known gaps

An earlier review of the suite recorded these weak points. Run `make coverage-report` for current figures per module.

- **Low coverage:** the GUI modules, and parts of `adaptive/`, `analysis/`, `data/`, `neural/`, `security/` and `simulation/`.
- **Untested edge cases:** division by zero in the complexity calculation (`equation.py`), malformed hypotheses (`falsification.py`), concurrent GUI events, hostile input to the validators.
- **Skipped tests:** some tests skip when an optional dependency is missing. Review the reasons from time to time with `pytest -rs`.
- **Structure:** `apgi_framework/gui/` is large, which makes it hard to test, and `apgi_framework/engines/` overlaps with `analysis/` and `falsification/`.

Work on `core/`, `data/`, `analysis/` and `falsification/` first. Errors there affect results.
