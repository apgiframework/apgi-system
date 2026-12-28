# Tutorials

Six exercises, from a first simulation to a batch of runs. Install the software first with the [Quick Start Guide](QUICK-START-GUIDE.md), and run all commands from the repository root.

1. [Explore the model in the GUI](#tutorial-1-explore-the-model-in-the-gui)
2. [Run a falsification test](#tutorial-2-run-a-falsification-test)
3. [Analyze saved results](#tutorial-3-analyze-saved-results)
4. [Record a parameter estimation session](#tutorial-4-record-a-parameter-estimation-session)
5. [Check a Bayesian fit](#tutorial-5-check-a-bayesian-fit)
6. [Automate a series of runs](#tutorial-6-automate-a-series-of-runs)

## Tutorial 1: Explore the model in the GUI

**You learn** how one parameter changes the simulated ignition events.

1. Start the GUI with `make gui`, and press **F5**.
2. Wait 20 seconds. Open **Neural Activity** and note how often red ignition markers appear. This is your baseline.
3. Raise **Ignition Threshold** and wait another 20 seconds. A higher threshold should make ignition rarer.
4. Put the threshold back. Raise **Stress Level**, and watch allostatic load and metabolic reserves in **Interoception**.
5. Press **F6** to pause, and **Ctrl+E** to export the data as CSV.

The same in Python, without the GUI:

```python
from apgi_framework.system import APGISystem

system = APGISystem(config_path="config/default.yaml")
results = system.run(duration_ms=2000.0)

print("Ignitions:", results["ignition_count"])
print("Metabolic reserves:", results["history"]["metabolic_reserves"][-1])
```

## Tutorial 2: Run a falsification test

**You learn** how to run a reproducible test and read its result.

1. Check the system:

   ```bash
   python -m apgi_framework.cli validate-system
   ```

2. Run the primary test with a fixed seed:

   ```bash
   python -m apgi_framework.cli --output-dir results/tutorial run-test primary --trials 1000 --seed 42
   ```

3. Read the summary. The first line shows FALSIFIED or NOT FALSIFIED. The p-value and the effect size show how the decision was reached.
4. Run the same command again. The numbers are the same because the seed is the same.
5. Change the seed to 43. The numbers differ: this is the variation between simulated samples.

Remember that the trials are simulated. [Understanding results](USER-GUIDE.md#understanding-results) explains what you can and cannot conclude.

## Tutorial 3: Analyze saved results

**You learn** how to load and compare result files. Do Tutorial 2 first.

```python
import json
from pathlib import Path

import pandas as pd

rows = [
    json.loads(path.read_text())
    for path in sorted(Path("results/tutorial").glob("primary_result_*.json"))
]
table = pd.DataFrame(rows)[["timestamp", "n_trials", "is_falsified", "p_value", "effect_size"]]

print(table)
table.to_csv("results/tutorial/summary.csv", index=False)
```

To plot the four kinds of trials of the last run:

```python
import matplotlib.pyplot as plt

names = [
    "both_present_rate",
    "both_absent_rate",
    "ignition_without_consciousness_rate",
    "consciousness_without_ignition_rate",
]
plt.barh(names, [rows[-1][name] for name in names])
plt.xlabel("Share of simulated trials")
plt.tight_layout()
plt.savefig("results/tutorial/rates.png", dpi=300)
```

`examples/03_custom_analysis_saved_results.py` shows a longer analysis.

## Tutorial 4: Record a parameter estimation session

**You learn** the order of the three tasks and what each one measures.

1. Start the parameter estimation GUI:

   ```bash
   mkdir -p data
   python -c "from pathlib import Path; from apgi_framework.gui import launch_gui; launch_gui(Path('data/tutorial.db'))"
   ```

2. In **Session Setup**, enter `P001` as the participant and your name as the researcher. Click **Start New Session**.
3. Run the **Detection Task**. The stimulus strength adapts, and the point of 50% detection estimates the threshold θ₀.
4. Run the **Heartbeat Task**. The participant judges whether tones match their heartbeat. Sensitivity is described by d′, and response bias by the criterion. The task estimates interoceptive precision Πᵢ.
5. Run the **Oddball Task**. It compares responses to interoceptive and exteroceptive deviants and estimates the somatic bias β.
6. Watch **Monitoring** during each task, and click **End Session** at the end.

Signal detection terms:

| Term | Meaning |
| --- | --- |
| Hit rate | Share of synchronous trials judged synchronous |
| False alarm rate | Share of asynchronous trials judged synchronous |
| d′ | Distance between the two in standard units. 0 means chance level |
| Criterion | Tendency to answer one way, whatever the stimulus |

The [GUI Guide](GUI-Guide.md#parameter-estimation-gui) lists the settings and the data quality checks. The hardware drivers have been tested only on simulated devices.

## Tutorial 5: Check a Bayesian fit

**You learn** how to tell whether MCMC chains have converged before you read the estimates.

```python
import numpy as np

from apgi_framework.analysis.parameter_estimation import ConvergenceDiagnosticsCalculator as Check

rng = np.random.default_rng(42)
good = rng.normal(0.5, 0.1, size=(4, 1000))              # four chains that agree
bad = good + np.array([[0.0], [0.0], [0.0], [0.5]])      # one chain is somewhere else

for name, chains in {"good": good, "bad": bad}.items():
    r_hat = Check.compute_r_hat(chains)
    ess = Check.compute_effective_sample_size(chains)
    print(f"{name}: R-hat = {r_hat:.3f}, effective sample size = {ess:.0f}")
```

| Check | The framework accepts | If it fails |
| --- | --- | --- |
| R̂ | up to 1.01 | Run more iterations, check the model |
| Effective sample size | at least 400 | Run more iterations |
| Divergent transitions | 0 | Use a smaller step size or change the parameterization |

Then:

- Look at the trace plots. The chains should overlap and show no trend.
- Simulate data from the fitted model and compare them with the observed data.
- Repeat the fit with other priors. A result that depends on the prior needs more data.
- Compare models on the same data. A lower WAIC or a better leave-one-out score favors a model; it does not prove it.

`IndividualParameterEstimator` and `JointParameterFitter` in `apgi_framework/analysis/parameter_estimation.py` fit one participant and a group.

## Tutorial 6: Automate a series of runs

**You learn** how to repeat a test and summarize the runs.

```python
from pathlib import Path

import pandas as pd

from apgi_framework.main_controller import MainApplicationController

rows = []
for seed in range(1, 21):
    controller = MainApplicationController()
    controller.config_manager.update_experimental_config(random_seed=seed)
    controller.initialize_system()
    result = controller.get_falsification_tests()["primary"].run_test(n_trials=500)
    rows.append({"seed": seed, "falsified": result.is_falsified, "p_value": result.p_value})
    controller.shutdown_system()

table = pd.DataFrame(rows)
Path("results").mkdir(exist_ok=True)
table.to_csv("results/seeds.csv", index=False)
print(f"Falsified in {table['falsified'].sum()} of {len(table)} runs")
```

For larger designs, `examples/02_batch_processing_configurations.py` builds a grid of configurations, and `python -m apgi_framework.cli run-batch --all-tests` runs all four tests.

Good practice for a study:

1. Write down the analysis plan before you collect data.
2. Test the analysis on simulated data first.
3. Keep configurations and scripts in version control.
4. Report every run.

## Where next

- [User Guide](USER-GUIDE.md)
- [CLI Reference](CLI-REFERENCE.md)
- [Experimental Tasks](Experimental-Tasks.md)
- [Examples](../examples/)
- [Troubleshooting](TROUBLESHOOTING.md)
