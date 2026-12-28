# Falsification Testing: Documentation Map

Where to find what when you work with the falsification tests. For the tests themselves, read the [User Guide](../USER-GUIDE.md).

The tests run on simulated trials. Their outcome is not empirical evidence for or against the theory.

## By task

| I want to | Read |
| --- | --- |
| Run my first test | [Quick Start Guide](../QUICK-START-GUIDE.md) |
| Use the GUI | [GUI Guide](../GUI-Guide.md), [Falsification GUI](../user/falsification-gui.md), [GUI Visual Guide](../GUI-VISUAL-GUIDE.md) |
| Use the command line or automate runs | [CLI Reference](../CLI-REFERENCE.md) |
| Use Python | [User Guide: In Python](../USER-GUIDE.md#in-python), [examples](../../examples/) |
| Run several tests or configurations | [CLI: run-batch](../CLI-REFERENCE.md#run-batch), [example 02](../../examples/02_batch_processing_configurations.py) |
| Understand a result | [User Guide: Understanding results](../USER-GUIDE.md#understanding-results), [Results Interpretation Guide](../RESULTS-INTERPRETATION_GUIDE.md) |
| Analyze saved results | [Tutorial 3](../TUTORIALS.md#tutorial-3-analyze-saved-results), [example 03](../../examples/03_custom_analysis_saved_results.py) |
| Add my own criterion | [Example 04](../../examples/04_extending_falsification_criteria.py) |
| Solve a problem | [Troubleshooting](../TROUBLESHOOTING.md) |

## Background

| Topic | Read |
| --- | --- |
| Equations | [APGI Equations](../APGI-Equations.md), [ignition equation](../technical/apgi-equation.md) |
| Parameters | [Parameter Specifications](../APGI-Parameter-Specifications.md) |
| Neural signatures | [Neural Signatures](../technical/neural-signatures.md) |
| Conformance with SSOT v1.2 | [Conformance record](../SSOT-V1.2-CONFORMANCE.md) |
| Status of the claims | [Register Status](../REGISTER-STATUS.md) |

## For developers

- [Error Handling](../developer/error-handling.md)
- [Validation](../developer/validation-guide.md)
- [Parameter Validation](../experimental/parameter-validation-guide.md)
- [Logging](../developer/logging-configuration.md)
- [Testing](../TESTING.md)

## Suggested order

1. **First hour:** the Quick Start Guide, one test, then Understanding results.
2. **Next:** the User Guide, the CLI Reference and examples 02 and 03.
3. **To extend the framework:** the equations, example 04 and the code in `apgi_framework/falsification/`.
