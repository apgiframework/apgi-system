# Changelog

All notable changes to `apgi-system` are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).
Versioning follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

### Fixed

- Attentional blink and masking tasks: every trial now starts from a reset system that has settled
  on background input for 20 s of simulated time. Before, the reference statistics carried earlier
  targets into later trials. Arousal, stress and activity levels are kept; the system's clock,
  history and learned somatic markers are cleared. Trials take longer to run.
- Attentional blink task: an ignition within 300 ms of target onset now counts as detection
  (`response_window_ms`), not only one during the 100 ms the target is on screen. T1's window ends
  when T2 appears, and T2 always gets its full window.

Results of these two tasks are not comparable with those of 1.2.0.

### Known limits

- Detection stays low. At the default settings a settled system detects a single 100 ms target in
  about 7% of trials, against about 1% with no target. Longer targets are detected more often
  (about 29% at 400 ms).
- The tasks do not reproduce the attentional blink: with the SSOT defaults (`delta_ref = 0`),
  nothing makes T2 harder to detect after T1.
- In the masking task the mask alone can cause an ignition, which counts as a detection: about
  15% of trials without a target, against about 23% with one.
- `target_salience` scales targets and distractors together, so it does not change their contrast.

---

## [1.2.0] - 2026-12-24

Aligns the application with the APGI Master Technical Reference and Single Source of Truth (SSOT)
v1.2. `docs/SSOT-V1.2-CONFORMANCE.md` records what is implemented, what is tested, what stays
legacy, and what is still open. This release has had no independent scientific review.

### Changed model behaviour

Results from 1.1.0 and 1.2.0 are not comparable.

- `apgi_framework/ssot/` (new) holds the canonical equations: exact leak, dt-invariant ignition
  hazard, single reset, read-out-only effective threshold, precision clamps. The simulation, the
  engines, the GUIs and the falsification code now call it. It passes the SSOT golden vectors.
- The drive is centred, `Π(|z| − √(2/π))`, and signed. Accumulated surprise can be negative and is
  never rectified.
- Ignition is sampled from `1 − exp(−r_max·B·dt)`, not from a Bernoulli draw on `B` at every step,
  so the event rate no longer depends on the time step.
- θ has a floor of 0, no ceiling, and always returns to baseline. The operating point is OP-V12
  (θ₀ = 0.62, γ_sig = 7.5, r_max = 10 per second).
- The somatic gain enters once. Reference statistics exclude the current error. NaN and infinity
  are rejected.
- `neural/oscillations.py`: phases advance by 2π·f·dt (the 2π was missing), a gamma modulation
  applies for one step and to the gamma band only (it doubled every band for good at each
  ignition), and reading the state no longer advances time.
- `DataPreprocessor.resample_data`: the target rate is in Hz. It was used as a bin width in seconds.

### Breaking changes

- `kappa_landauer` is replaced by `kappa_atp_per_bit` (ATP per bit) and `erasure_ratio`
  (dimensionless). κ has no default value.
- Retired ignition configuration keys are rejected by the configuration validator, with the
  replacement named in the message.
- `apgi_framework/analysis.py` is now `apgi_framework/analysis/system_analyzer.py`, and
  `SystemAnalysisResult` is removed.
- `falsification/mock_engine.py` is now `falsification/engine.py`. It runs the tests on simulated
  data and says so in its results.
- `ConsciousnessDetector` is removed.
- GUI, clinical and reporting code no longer shows invented results. Actions that need data or
  hardware report that they need it. Controller workflow result keys changed to match.
- API sessions: pausing and resuming keeps the live simulation. Resuming used to crash.
- `python-jose` is replaced by `cryptography`. `openpyxl` is now a dependency, because Excel export
  needs it.
- `SecurityValidator.validate_string_input` raises `TypeError` for anything but a string.

### Security

- `POST /v1/sessions` accepts only the name of a shipped configuration as `config_path`. It used to
  open any file in the application folder.
- `GET /v1/compliance/export` was open to anonymous callers. It now needs system-admin permission.
- The request de-duplication cache ignored credentials, so one user could be served another user's
  response. Requests that carry credentials are no longer cached.
- `sanitize_for_logging` wrote the secret and removed its name. Values are now redacted, including
  quoted, nested and `Bearer` values, before truncation.
- `validate_file_path` accepted a sibling directory whose name began with an allowed directory's.
- Refusals raised in the compliance middleware return 401 or 403, not 500. HTTPS redirects use 308,
  so a POST stays a POST.

### Fixed: data loss

- `PersistenceLayer.restore_backup` replaced the whole database with the backup's copy, which
  removed every experiment added since, and restored no HDF5 dataset. It now restores the one
  experiment and leaves the others alone.
- `delete_experiment` left the stored arrays behind.
- NumPy arrays stored through the `sqlite` backend could not be read back.
- Two backups made within the same second overwrote each other (`PersistenceLayer` and
  `utils/backup_manager.py`), and restoring an archive could delete an existing file.
- QUEST+: loading a saved session reset its posterior to the prior.

### Fixed: other

- `APGI_Application_GUI.py` reported a successful start even when components failed to load.
- The memory monitor left Python's memory tracing on for the rest of the process, which made later
  work several times slower. It now traces only while it monitors.
- Importing `apgi_framework.__version__` as a module replaced the version string of the package.
- `utils/cache_manager.py`: JSON values were never found again, time limits were ignored, `clear()`
  deleted unrelated JSON files, and a corrupt entry raised an error.
- `utils/config_manager.py`: an invalid configuration file crashed the manager. It now logs the
  problem and uses the defaults.
- `apgi_framework/utils/circuit_breaker.py`: a timeout returned only once the slow call had finished.
- The deployment validator passed without checking anything. It now imports what it reports on.
- Serialization middleware relabelled CSV and HTML responses as JSON.
- CRCNS burst detection and firing rates, and Allen reservoir shape and format detection.
- QUEST+ stimulus selection is vectorised.
- Threshold fitting started from the wrong intensity, so some bootstrap fits failed silently.

### Fixed: the REST API could not start or serve

No test ran the real start-up, so these went unseen. `tests/unit/api/test_startup.py` now does.

- Start-up called a function that did not exist where it was looked for, and stopped.
- Every login failed with a 500 unless an RS256 key pair was configured, which nothing documented.
  Tokens are now signed with `JWT_SECRET_KEY` (HS256) unless both PEM keys are set.
- Creating a session failed, because the session manager used a database session bound to nothing.
- An error in a request made the rate limiter run the same request again, up to three times.
- Rate limits are shared between instances through Redis, as documented. Start, pause, stop and
  reset no longer use up the limit for creating sessions, and exports have their own limit.
- JSON export and time series failed on every live session, and time filters were ignored.
- `/v1/health` answers without a token, with the status word only. The health probes are not
  redirected to HTTPS. Readiness depends on the database and Redis, and no longer shows errors.
- The database health check no longer leaves a 5-second query limit on pooled connections.
- Response schema validation reported every response as empty.
- Docker and Kubernetes probed paths that do not exist. `docker-compose.yml` built the API image for
  the GUI service and did not pass the variables that production mode requires.

### Fixed: installed package

- An installed wheel could not start the API or create an `APGISystem`. The circuit breaker and the
  dependency checker lived in `utils/`, and the default configuration in `config/`, and neither
  folder is shipped. They are now inside `apgi_framework`. The old `utils` names still work from a
  checkout.
- The API refused to start unless torch, numba, Flask, Streamlit and pytest were installed. The
  start-up check now asks for exactly the declared dependencies. The `api` extra includes
  RestrictedPython, which the production check requires.
- The GUI Docker image used Python 3.9, which the package does not support. It now uses 3.11.
- `apgi_framework.reporting.pdf_generator` could not be imported without ReportLab.

### Protocols and release metadata

- Protocol bundle 1.2.0 with `AMENDMENT-2-TRACE.json`, byte-identical to `apgi-framework`.
- `LICENSE` (MIT) added; `CITATION.cff`, `identifiers.json` and the README agree on version and DOIs.
- `requirements.lock` is compiled with uv 0.14.0, which CI checks.
- Tests written against functions that never existed were replaced with tests of the real ones.

## [1.1.0] - 2026-10-17

Adds the APGI protocol specification 1.1.0 bundle, validator, loader, and selected verdict
corrections. This release does not establish conformance of the existing simulation engine
(`APGIParameters` and related classes) to the registered reduced empirical model; that mapping
needs defined equations, units and calibration and is tracked as separate work. Aligned with
`apgi-framework` 1.1.0.

- `apgi_framework/protocols/` (new, packaged as data and loaded with `importlib.resources`): all eight protocol JSONs (Protocol 0–7), the Draft 2020-12 schema,
  `CHANGELOG.md`, `MANIFEST.json` and `VALIDATION.json`, byte-identical to apgi-framework 1.1.0
  (pinned by `tests/data/protocols_1_1_0_sha256.json`).
- `scripts/validate_protocols.py` and `tests/test_validate_protocols.py`, taken unchanged from
  apgi-framework. Run with `make protocols-check`; CI runs it before the unit tests. `jsonschema`
  joins the `[dev]` extras and `requirements.txt`.
- `apgi_framework/config/protocol_spec.py` (new): loads the registered protocols (version,
  study status, cohort sizes, per-prediction status and thresholds, the reduced empirical model)
  and adds `Verdict` / `classify_prediction`, the v1.1 rule that a failure to confirm is
  INDETERMINATE, not FALSIFIED. Exposes the registered θ₀, γ_sig and β_SM ranges; κ stays `null`
  (uncalibrated) and has no legacy default.
- `statistical_report_generator`: the `soma_bias_absence` criterion returned FALSIFIED when β ≈ 1
  and p > 0.05. Nonsignificance does not establish equivalence, so it now returns INCONCLUSIVE.
- `falsification/soma_bias.py`: a nonsignificant bias test no longer reads "framework supported";
  it is reported as indeterminate.
- Version 1.1.0. `apgi_framework/__version__.py`, `__init__.py` and the stale `_version.py`
  (was 0.1.0) all say 1.1.0, and a test fails if they drift apart. The API's version comes from
  `api.__version__` via `settings.api_version`, used by the FastAPI app, `GET /` and
  `/v1/version` (`API_VERSION` still overrides).
- Project name unified as *Allostatic Precision-Gated Ignition*. It was previously also given as
  "Interoceptive Predictive Integration", "Active Predictive Global Ignition", "Active Predictive
  Generative Inference/Intelligence", "Active Precision Gating and Interoception", "Active
  Perception and Global Integration" and "Adaptive Precision and Generalized Intelligence".
- `CITATION.cff` (new) and a BibTeX entry in `README.md`, both 1.1.0.
- `tests/test_protocol_spec_v1_1.py` (new): release, κ, cohort, verdict and version-agreement
  checks.

## [1.0.0] - 2026-01-23

Initial release.

### Review fixes (PR 24)

- `classify_prediction`: conflicting evidence (confirmed and falsified) is now INDETERMINATE.
- `SubPrediction` keeps `evaluation_status` and `decision_rule`; new `designated_confirmatory`
  and `currently_eligible` properties. Pred 5.C/5.D (prospective multiplicity lock) and Pred 6.C
  (deferred estimator validation) are not eligible framework votes; `is_confirmatory` is a
  deprecated alias of `currently_eligible`.
- Packaging: subpackages are discovered (`tests` is no longer shipped), the protocol bundle moved
  from top-level `protocols/` into `apgi_framework/protocols/`, and `statsmodels` and `h5py`,
  imported unconditionally by the package, are declared dependencies.
- CI: added `scripts/check_stubs.py` (QG-01, with a shrink-only baseline in
  `scripts/stub_baseline.json`), a protocol and release test step, and restricted the
  production rollback job to a failed production deployment outside pull requests.
- `apgi_setup.py --verify` no longer writes placeholder scripts that print fixed passing results;
  missing verification scripts now fail as NOT IMPLEMENTED.
- `pyproject.toml` documentation URL points to an existing file.
