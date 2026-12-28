# CLI Reference

Every command of the APGI Framework command line.

```text
python -m apgi_framework.cli [global options] COMMAND [command options]
```

After `make install`, `apgi-simulate` is a shorter name for `python -m apgi_framework.cli`.

## Contents

1. [Global options](#global-options)
2. [Falsification tests](#falsification-tests)
3. [Configuration](#configuration)
4. [System commands](#system-commands)
5. [Parameters](#parameters)
6. [Test suite commands](#test-suite-commands)
7. [Exit codes](#exit-codes)
8. [Recipes](#recipes)

| Command | Purpose |
| --- | --- |
| `run-test` | Run one falsification test |
| `run-batch` | Run several falsification tests |
| `generate-config` | Write a configuration file |
| `validate-system` | Check that all components work |
| `status` | Show the system status |
| `set-params` | Check a set of parameters (not saved) |
| `run-tests`, `batch-test` | Run the software tests |
| `test-results` | List, show or repeat saved test runs |
| `test-analysis` | Trends and failures over time |
| `test-coverage` | Coverage gaps and reports |
| `organize-tests` | List and categorize the software tests |

`run-test` and `run-batch` test the theory's criteria on simulated data. The commands with `tests` in the name run the software test suite.

## Global options

Global options go **before** the command.

| Option | Meaning |
| --- | --- |
| `--config`, `-c` | JSON configuration file |
| `--log-level`, `-l` | `DEBUG`, `INFO`, `WARNING` or `ERROR` |
| `--output-dir`, `-o` | Directory for the result files of `run-test` and `run-batch` |
| `--help`, `-h` | Help. After a command, the help for that command |

```bash
python -m apgi_framework.cli --output-dir results/pilot run-test primary   # correct
python -m apgi_framework.cli run-test primary --output-dir results/pilot   # error, exit code 2
```

`run-test` also accepts `--config` after the command.

## Falsification tests

### run-test

```text
python -m apgi_framework.cli run-test TEST_TYPE [options]
```

| Test type | Question |
| --- | --- |
| `primary` | Do ignition signatures and consciousness dissociate? |
| `consciousness-without-ignition` | Are there conscious reports without ignition signatures? |
| `threshold-insensitivity` | Does the outcome depend on the signature thresholds? |
| `soma-bias` | Does a somatic bias change the outcome? |

| Option | Range | Default | Meaning |
| --- | --- | --- | --- |
| `--trials`, `-n` | 100–10,000 | 1,000 | Trials to simulate |
| `--participants`, `-p` | 10–1,000 | 100 | Stored in the configuration. The current tests do not use it |
| `--seed` | positive integer | none | Makes the result reproducible |
| `--config`, `-c` | file | none | Configuration file |

```bash
python -m apgi_framework.cli run-test primary --trials 5000 --seed 42
```

The result is saved as `<output directory>/<test type>_result_<timestamp>.json`.

### run-batch

| Option | Meaning |
| --- | --- |
| `--all-tests` | Run all four tests |
| `--tests` | Run the tests you name |
| `--parallel` | Run them in parallel (experimental) |

```bash
python -m apgi_framework.cli run-batch --all-tests
python -m apgi_framework.cli run-batch --tests primary soma-bias
```

Give `--all-tests` or `--tests`. A batch uses each test's own number of trials: 1,000 for `primary` and 100 for the others. The results go to one file, `batch_results_<timestamp>.json`.

## Configuration

### generate-config

| Option | Default | Meaning |
| --- | --- | --- |
| `--output` | `apgi_config.json` | File to write |
| `--template` | `default` | `default`, `minimal` or `comprehensive` |

```bash
python -m apgi_framework.cli generate-config --template comprehensive --output config.json
python -m apgi_framework.cli --config config.json run-test primary
```

### File format

```json
{
  "apgi_parameters": {
    "extero_precision": 2.0,
    "intero_precision": 1.5,
    "extero_error": 1.2,
    "intero_error": 0.8,
    "somatic_gain": 1.3,
    "threshold": 0.35,
    "steepness": 5.0
  },
  "experimental_config": {
    "n_trials": 1000,
    "n_participants": 100,
    "random_seed": 42,
    "output_directory": "results",
    "log_level": "INFO",
    "p3b_threshold": 5.0,
    "gamma_plv_threshold": 0.3,
    "bold_z_threshold": 3.1,
    "pci_threshold": 0.4,
    "alpha_level": 0.05,
    "effect_size_threshold": 0.5,
    "power_threshold": 0.8
  }
}
```

- You can leave out a whole section. If you include `apgi_parameters`, list all seven values.
- If a file is missing or invalid, the framework continues with its defaults. An invalid file causes a warning, a missing one does not, so check the path.
- For `run-test`, the command-line `--trials` (or its default of 1,000) replaces `n_trials` from the file.

## System commands

```bash
python -m apgi_framework.cli validate-system
python -m apgi_framework.cli validate-system --detailed
python -m apgi_framework.cli status
```

`validate-system --detailed` reports each component as PASS or FAIL: the mathematical engine, the neural simulators, the falsification tests and the data manager. Run it before a series of tests.

## Parameters

### set-params

```bash
python -m apgi_framework.cli set-params --threshold 0.35 --steepness 5.0
```

This command changes the parameters only while it runs. Nothing is saved, and the next command starts from the defaults again. To keep values, put them in a configuration file.

| Parameter | Option | SSOT band or typical range | Accepted | Default |
| --- | --- | --- | --- | --- |
| Exteroceptive precision Πₑ | `--extero-precision` | 0.5–5.0 | 0.001–1,000 | 2.0 |
| Interoceptive precision Πᵢ | `--intero-precision` | 0.5–5.0 | 0.001–1,000 | 1.5 |
| Threshold θ₀, in AU | `--threshold` | 0.25–0.85 | 0.01–10 | 0.35 |
| Sigmoid steepness | `--steepness` | 2.0–7.5 | 0.1–50 | 5.0 |
| Somatic gain | `--somatic-gain` | 0.5–2.0 | −10 to 10 | 1.3 |

"Accepted" is what the command line lets through. Stay in the typical range for meaningful simulations.

What the parameters do in the model:

- **Precision:** higher values give prediction errors of that kind more weight.
- **Threshold:** a higher value makes ignition less likely.
- **Steepness:** a higher value makes the transition more all-or-none.
- **Somatic gain:** a higher value strengthens the somatic modulation of interoceptive precision.

The falsification tests draw their trials from fixed distributions. They do not read these parameters, so changing the threshold does not change a test result.

## Test suite commands

### run-tests

| Option | Meaning |
| --- | --- |
| `--test-paths`, `--modules`, `--tags`, `--filter` | Choose tests |
| `--categories` | `unit`, `integration`, `property`, `gui`, `performance` |
| `--parallel`, `--sequential`, `--max-workers` | Parallel by default; 1–64 workers |
| `--timeout` | 1–3,600 seconds per test, default 600 |
| `--verbose`, `--quiet`, `--progress` | Progress style: `bar`, `dots` or `none` |
| `--coverage`, `--coverage-report` | Report: `html`, `xml`, `json`, `text` or `none` |
| `--save-results`, `--output-format`, `--output-file` | Format: `json`, `xml`, `html` or `text` |

```bash
python -m apgi_framework.cli run-tests --categories unit --coverage --coverage-report html
```

### batch-test

| Option | Meaning |
| --- | --- |
| `--test-paths`, `--keywords` | Choose tests by file or name |
| `--markers` | `unit`, `integration`, `research`, `core`, `slow`, `neural`, `behavioral` |
| `--parallel`, `--sequential`, `--max-workers`, `--timeout` | As in `run-tests` |
| `--failfast` | Stop at the first failure |
| `--report` | Path for an HTML report |

```bash
python -m apgi_framework.cli batch-test --markers unit --failfast --report report.html
```

### test-results

| Option | Meaning |
| --- | --- |
| `--list` | List recent results |
| `--show FILE` | Show one result file |
| `--rerun-failed FILE` | Repeat the failed tests of a run |
| `--clean` | Remove old result files and temporary data |

### test-analysis

| Option | Meaning |
| --- | --- |
| `--performance-report`, `--trends`, `--failures` | Kind of analysis |
| `--days` | Period, 1–365 days, default 30 |
| `--test-name` | One test only |
| `--export`, `--format` | Write the result to a `json` or `csv` file |

### test-coverage

| Option | Default | Meaning |
| --- | --- | --- |
| `--analyze`, `--generate`, `--report` | | Find gaps, generate missing tests, write a report |
| `--threshold` | 90 | Percentage, 0–100 |
| `--format` | `html` | `html`, `xml`, `json` or `text` |
| `--output-dir` | `generated_tests` | Directory for generated tests |
| `--report-file` | `coverage_report.md` | Report file |
| `--root-path` | current directory | Code to analyze |
| `--include-patterns`, `--exclude-patterns` | | File patterns |

Review generated tests before you rely on them.

### organize-tests

| Option | Meaning |
| --- | --- |
| `--discover`, `--categorize` | Find and sort all tests |
| `--list-categories`, `--list-modules`, `--list-tags` | List what exists |
| `--export-tree FILE` | Write the test tree as JSON |
| `--root-path` | Directory to search |

For daily work, `make test-unit` and pytest are usually simpler. See the [testing guide](TESTING.md).

## Exit codes

| Code | Meaning |
| --- | --- |
| 0 | The command finished, or you stopped it with Ctrl+C |
| 1 | An error occurred |
| 2 | Invalid command or arguments |

A falsified result is not an error: the exit code is still 0. Read `is_falsified` in the result file.

```bash
if python -m apgi_framework.cli validate-system; then
    python -m apgi_framework.cli run-batch --all-tests
fi
```

## Recipes

A reproducible run, with its configuration next to the result:

```bash
mkdir -p results/experiment_001
python -m apgi_framework.cli generate-config --output results/experiment_001/config.json
python -m apgi_framework.cli \
    --config results/experiment_001/config.json \
    --output-dir results/experiment_001 \
    run-test primary --trials 2000 --seed 42
```

The same test with several seeds, to see how much the simulated outcome varies:

```bash
for seed in 1 2 3 4 5; do
    python -m apgi_framework.cli --output-dir "results/seed_$seed" \
        run-test primary --trials 1000 --seed "$seed"
done
```

More detail in the log:

```bash
python -m apgi_framework.cli --log-level DEBUG run-test primary --trials 100
```
