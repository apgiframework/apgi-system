# APGI System

**APGI System** is the testing, simulation and analysis platform for the Allostatic Precision-Gated Ignition (APGI) consciousness modeling framework. It follows the APGI Single Source of Truth (SSOT) v1.2. See the [conformance record](docs/SSOT-V1.2-CONFORMANCE.md) for implementation status, test coverage and legacy items. APGI System provides tools for consciousness research, experimental paradigms and falsification testing. This repository contains the implementation, the integrated testing infrastructure and the GUI, REST API and Python interfaces.

[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12%20%7C%203.13-5b6b7f)](https://python.org)
[![License: MIT](https://img.shields.io/badge/code-MIT-2a5db0)](LICENSE)
[![DOI](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.25024109-2a5db0)](https://doi.org/10.5281/zenodo.25024109)
[![SSOT v1.2](https://img.shields.io/badge/SSOT-v1.2-5b6b7f)](docs/SSOT-V1.2-CONFORMANCE.md)

[Quickstart](#quickstart) · [GUI](#1-gui-application-recommended-for-beginners) · [API](#2-rest-api-for-web-integration) · [Python API](#3-python-api-for-developers) · [Citation](#citation) · [Docs](docs/) · [Framework Family](https://github.com/apgiframework)

## How this repo relates to the other APGI repositories

- **[apgi-framework](https://github.com/apgiframework/apgi-framework):** the companion code for the four APGI papers, including their figure and simulation scripts.
- **[apgi-implementation](https://github.com/apgiframework/apgi-implementation):** the reference implementation of the APGI v1.2 core, with the computation engine and the identifiability and recovery gates.
- **[apgi-lean](https://github.com/apgiframework/apgi-lean):** the registry, the Lean proofs and the verification routines.
- **[apgi-validation](https://github.com/apgiframework/apgi-validation):** the application layer: the registered protocol bundle, the validation and falsification protocols and the K-gate pipeline.
- **[apgi-api](https://github.com/apgiframework/apgi-api):** the hosted REST API at `api.apgiframework.com` for the research pilot: consent, battery ingestion, scoring and norms.
- **[apgi-research](https://github.com/apgiframework/apgi-research):** the desktop platform for paradigm simulations and human-supervised parameter tuning.
- **[apgi-hardware](https://github.com/apgiframework/apgi-hardware):** the v1.2 core on an Arduino UNO Q, with hardware-in-the-loop apps and a verification bench.
- **[APGI-Appendix](https://github.com/apgiframework/APGI-Appendix):** an iOS and macOS reference and learning app with a glossary, a bibliography and an illustrative simulator.
- **[APGI-Explorer](https://github.com/apgiframework/APGI-Explorer):** an iOS and macOS self-report questionnaire app.
- **apgi-system (this repository):** the testing, simulation and analysis platform, with a desktop GUI, a REST API server and a Python API.

<div align="center">

**Main APGI Interface — Neural Activity & Metrics**

![APGI GUI - Neural Activity Tab](docs/img/apgi-gui-neural-activity.png)

**Psychological States & Genetic Data Visualizer**

![APGI Psychological States Visualizer](docs/img/apgi-psychological-states.png)

</div>

- **Advanced Consciousness Modeling** — Active inference, predictive processing, allostatic regulation, and ignition dynamics
- **Falsification Testing** — Hypothesis testing, parameter recovery, and statistical validation
- **Real-Time Visualization** — Interactive monitoring dashboards with live signal analysis
- **Multiple Interfaces** — Desktop GUI, REST API, and programmatic Python API
- **Device Integration** — EEG, ECG, and physiological signal acquisition
- **Cross-Species Validation** — Comparative consciousness paradigms
- **Comprehensive Testing** — 500+ unit, integration, property-based, and performance tests

## Quickstart

### Installation

```bash
# Clone repository
git clone https://github.com/apgiframework/apgi-system.git
cd apgi-system

# Install (requires Python 3.11 to 3.13)
make install

# Verify installation
make lint
```

### Running the GUI

```bash
# Launch the main APGI GUI
make gui

# Or launch other GUIs
make gui-main              # Full application interface
make gui-simulation        # Simulation control
make gui-assistant         # AI assistant
make gui-states            # Psychological states analyzer
```

### Starting the API Server

```bash
# Launch REST API on port 8000
make run

# Access documentation at http://localhost:8000/docs
```

### Running Tests

```bash
# All tests
make test

# Specific categories
make test-unit
make test-integration
make test-coverage
```

### System Requirements

- **Python:** 3.11, 3.12, or 3.13 (3.14+ not yet supported due to compiled dependencies)
- **Platform:** macOS, Linux, Windows
- **Memory:** 4 GB minimum, 8 GB recommended
- **Disk:** 2 GB for dependencies

### Virtual Environment

Always install into a virtual environment:

```bash
# Create venv
python3.12 -m venv venv
source venv/bin/activate      # Linux/macOS
# or
.\venv\Scripts\activate        # Windows

# Install system (uses pinned dependencies)
make install
```

### Optional Dependencies

```bash
# GUI components
pip install -e ".[gui]"

# API server
pip install -e ".[api]"

# Neural signal processing
pip install -e ".[neural]"

# All optional dependencies
pip install -e ".[all]"
```

## Usage Guide

### 1. GUI Application (Recommended for Beginners)

The desktop GUI provides an intuitive interface for running simulations, analyzing data, and exploring the framework.

**Launch:**
```bash
make gui
```

**Main Tabs:**
- **Neural Activity** — Ignition events, workspace activity, free energy
- **Interoception** — Heart rate, cortisol, allostatic load
- **System Metrics** — Oscillations, frequency bands, performance
- **Self-Model** — Coherence, depersonalization thresholds
- **Oscillations** — Real-time signal analysis
- **State Space** — 3D trajectory visualization

**Controls:**
- Start/Pause/Stop simulation with function keys (F5, F6, F7, F8)
- Adjust parameters with quick sliders
- Export data to CSV/JSON

### 2. REST API (for Web Integration)

The REST API provides programmatic access to all simulation and analysis capabilities.

**Start the server:**
```bash
make run
```

**Access documentation:**
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc
- OpenAPI schema: http://localhost:8000/openapi.json

**Example workflow:**
```bash
# Create a session
curl -X POST "http://localhost:8000/v1/sessions" \
  -H "Content-Type: application/json" \
  -d '{"description": "demo run"}'

# Start simulation
curl -X POST "http://localhost:8000/v1/sessions/<id>/start"

# Get current state
curl "http://localhost:8000/v1/sessions/<id>/state"

# Export results
curl "http://localhost:8000/v1/sessions/<id>/export?format=csv" -o results.csv
```

**Key Routes:**
- `POST /v1/sessions` — Create session
- `POST /v1/sessions/{id}/start` — Start simulation
- `GET /v1/sessions/{id}/state` — Get current state
- `GET /v1/sessions/{id}/export` — Export data
- `GET /v1/sessions/{id}/summary-statistics` — Analysis results

### 3. Python API (for Developers)

Use the Python API for custom simulations, batch processing, and research applications.

**Basic usage:**
```python
from apgi_framework.system import APGISystem
import numpy as np

# Initialize system
system = APGISystem(config_path="config/default.yaml")

# Run simulation
results = system.run(duration_ms=10000.0)

# Step-by-step execution
for step in range(1000):
    state = system.step(np.random.randn(256))
    print(f"Ignition: {state['ignition']}")

# Get analysis
summary = system.get_state_summary()
performance = system.get_performance_statistics()
```

**Custom sensory input:**
```python
def sensory_input(t):
    """Generate custom sensory input as function of time"""
    return np.sin(2 * np.pi * 0.5 * t / 1000) * np.random.randn(256)

results = system.run(duration_ms=5000.0, extero_input_fn=sensory_input)
```

## Entry Points

| Interface | Command | Purpose |
|-----------|---------|---------|
| **GUI** | `make gui` | Main desktop application |
| **API** | `make run` | REST API server |
| **CLI** | `python -m apgi_framework.cli` | Command-line tools |
| **Python** | `from apgi_framework.system import APGISystem` | Programmatic access |

## Available Commands

### Application Commands

```bash
make gui                # Main APGI GUI (Neural Activity & Metrics)
make gui-main           # APGI Application GUI
make gui-simulation     # APGI Simulation GUI
make gui-assistant      # Assistant GUI
make gui-states         # Psychological States GUI
make gui-tests          # Tests GUI
make gui-utils          # Utilities GUI
make assistant          # AI Assistant CLI
make run                # FastAPI server (port 8000)
```

### Development Commands

```bash
make install            # Install dependencies
make lock               # Regenerate requirements.lock
make format             # Black + isort formatting
make lint               # Flake8 + mypy checks
make clean              # Remove cache and temp files
make test               # Run all tests
make test-unit          # Unit tests only
make test-integration   # Integration tests only
make test-coverage      # Tests with coverage metrics
make coverage-report    # Generate HTML coverage report
```

### Validation Commands

```bash
make protocols-check    # Validate protocol specifications
make policy             # Run repo-policy checks
```

## System Architecture

### Core Components

**Active Inference Engine**
- Bayesian inference with variational free energy minimization
- Hierarchical predictive processing (5 levels)
- Precision-weighted prediction error computation

**Ignition Dynamics**
- Threshold-based consciousness event gating
- Global workspace broadcasting
- Metabolic budget constraints

**Interoceptive Processing**
- Physiological state monitoring
- Allostatic load tracking
- Homeostatic prediction

**Data Acquisition**
- Multi-modal signal integration (EEG, ECG, etc.)
- Offline-first recording with crash-safe storage
- BIDS-EEG export support

## Testing

The system includes 500+ tests across multiple categories:

```bash
# Run all tests
pytest

# Run specific categories
pytest -m unit           # Fast unit tests (~10s)
pytest -m integration    # Component interaction tests
pytest -m property       # Property-based tests (Hypothesis)
pytest -m gui           # GUI component tests

# With coverage
pytest --cov=apgi_framework --cov-report=html
```

Coverage reports are generated in `htmlcov/index.html`.

## Documentation

- **[Quick Start Guide](docs/QUICK-START-GUIDE.md)** — Get started in 5 minutes
- **[How to Use APGI](docs/HOW-TO-USE-APGI.md)** — Complete usage guide
- **[API Reference](docs/REST-API.md)** — Full API documentation
- **[Conformance Record](docs/SSOT-V1.2-CONFORMANCE.md)** — Implementation status
- **[Troubleshooting](docs/TROUBLESHOOTING.md)** — Common issues
- **[Examples](examples/)** — Code samples and notebooks

Browse the [`docs/`](docs/) directory for the full documentation set.

## Troubleshooting

### GUI Won't Start

```bash
# Check dependencies
python -c "import tkinter; print('OK')"
python -c "import matplotlib; print('OK')"

# Install missing packages
make install

# On headless servers
xvfb-run -a make gui
```

### Slow Performance

- Reduce simulation speed slider
- Close other applications
- Check the System Metrics tab for resource usage
- Use `make test-coverage` to measure test coverage

### Memory Issues

- Export and clear data periodically
- Reset simulation to free buffers (F8)
- Reduce buffer size in configuration

### API Connection Issues

```bash
# Check server is running
curl http://localhost:8000/v1/health

# Check port availability
lsof -i :8000
```

## APGI SSOT v1.2

- **Specification:** the APGI Single Source of Truth (SSOT) v1.2, published in the [APGI v1.2 archive](https://doi.org/10.5281/zenodo.25024109).
- **Integration conformance:** `apgi_framework/ssot/core.py` is the only place where the canonical equations are written. The ignition threshold, the engines, the falsification tests and the GUIs all call it.
- **Supported model variant:** the v1.2 minimal core. Defaults come from `CORE_DEFAULTS`, and the application runs at the declared operating point OP-V12 (γ_sig = 7.5, θ₀ = 0.62 AU, r_max = 10 s⁻¹).
- **Test coverage:** `tests/unit/test_ssot_v1_2_conformance.py` covers TC-04 to 07, TC-09 to 14 and TC-17 to 19 in continuous integration. TC-21 and TC-26 are covered in part. TC-08, 15, 16 and 25 are not tested, and the remaining tests belong to other APGI repositories.
- **Simulation behavior:** stochastic runs repeat exactly only within one platform and library version. Outputs are simulated, and no parameter has been fitted to participant data.
- **Devices and participant data:** the hardware drivers have been tested only on simulated devices. The REST API is not ready for participant data: it cannot yet record consent and answers `403 CONSENT_REQUIRED`. For simulations, use the Python API (`APGISystem.step`).
- **Legacy code:** modules marked LEGACY are outside the conformance claim. Do not use their output as an APGI v1.2 result.
- **Limitations:** conformance means that the code computes the specified equations. It does not show that the theory is right, and nobody outside the project has reviewed it. APGI System is not a clinical tool.

The full record is [`docs/SSOT-V1.2-CONFORMANCE.md`](docs/SSOT-V1.2-CONFORMANCE.md).

## Citation

If you use APGI System in your research, please cite it using the identifiers below. The DOI is the APGI v1.2 archive; apgi-system has no software DOI of its own.

<!-- identifiers:begin (generated by scripts/sync_identifiers.py; do not edit by hand) -->
| Identifier | Value |
|------------|-------|
| DOI | [10.5281/zenodo.25024109](https://doi.org/10.5281/zenodo.25024109) |
| Author ORCID | [0009-0005-0328-2896](https://orcid.org/0009-0005-0328-2896) |
| Repository | <https://github.com/apgiframework/apgi-system> |
| Version | 1.2.0 (released 2026-12-24) |

```bibtex
@software{pesochin_apgi_system_2026,
  title={APGI System: Allostatic Precision-Gated Ignition — testing and simulation platform},
  author={Pesochin, Dimitry},
  year={2026},
  version={1.2.0},
  doi={10.5281/zenodo.25024109},
  url={https://github.com/apgiframework/apgi-system},
  orcid={https://orcid.org/0009-0005-0328-2896}
}
```
<!-- identifiers:end -->

## License

**Code:** MIT License — see [LICENSE](LICENSE)

**Documentation & Registry:** CC BY 4.0
