# APGI SSOT v1.2 conformance record

This page states what `apgi-system` 1.2.0 implements from the *APGI Master Technical Reference and
Single Source of Truth* v1.2 (10.5281/zenodo.25024109), how that is tested, and what is not covered.

**Conformance here means that the code computes the specified equations. It doesn't mean that the
theory is right, and nobody outside the project has reviewed it.** SSOT v1.2 was released under a
waiver: the second-reader sign-off (B-07) and the independent review (B-17) were not performed. No
statement on this page stands in for either.

## Implemented

`apgi_framework/ssot/core.py` is the only place where the canonical equations are written.
`IgnitionThreshold`, `APGISystem`, the engines, the falsification tests and the GUIs call it.

Defaults are `CORE_DEFAULTS`. The application runs at the declared operating point OP-V12:
γ_sig = 7.5, θ₀ = 0.62 AU, r_max = 10 per second.

## Conformance tests

The tests are in `tests/unit/test_ssot_v1_2_conformance.py` and run in CI. The golden vectors in
`tests/data/ssot_v1_2/` come from `apgi-lean`; `PROVENANCE.json` records their hashes.

**Tested here**

- TC-04 Equations and TC-18 Golden vectors: every vendored family, at the SSOT tolerances. The
  seeded trajectory also runs through the application's own ignition gate.
- TC-05 Boundary, TC-09 Sign symmetry, TC-10 Clamps, TC-11 Read-out, TC-12 Exactly once.
- TC-06 Timestep invariance: leak, decay, hazard, and the gate's event rate at two step sizes.
- TC-07 Null operating point and TC-14 Soft floor: the drive has mean zero, and the floor and the
  stimulus-free event rate are reported.
- TC-13 Stability: non-finite input is rejected and steps that are too large are reported.
- TC-17 Estimator ordering.
- TC-19 Stochastic reproducibility: within one platform and library version only.

**Tested here in part**

- TC-21 Cross-document drift: this repository's identifiers, versions, protocol bundle and
  registry are checked by `make policy`. The papers are not.
- TC-26 Registered fidelity: the protocol bundle is byte-identical to `apgi-framework` 1.2.0. This
  repository did not compare it with the locked OSF record.

**Not tested here**

- TC-08 Recovery: the §17 gate has not been run on this application's code. See below.
- TC-15 SDT signature and TC-16 Channel declaration: no fixture in this repository.
- TC-01, TC-02, TC-03, TC-20, TC-22, TC-23 and TC-24 belong to the registry, Lean and production-pin
  suites of `apgi-lean`, `apgi-framework` and `apgi-implementation`.
- TC-25 End-to-end: storage, analysis and consent have their own tests, but no single test covers
  assessment to analysis with every consent check.

## Limits on use

- **No participant fitting.** `analysis/parameter_estimation.py`, `bayesian_models.py` and
  `parameter_recovery.py` give descriptive estimates. They have not passed the §17 recovery gate.
- **κ has no value.** The metabolic modules return uncalibrated model estimates. They can't support
  or refute the energetic claim.
- **Simulated results are not evidence.** The falsification engine, the signature simulators and
  the simulated device drivers produce model output. The verdicts they give test the software.
- **Hardware drivers are unverified.** EEG, ECG, PPG and pupillometry drivers have been tested
  against simulated devices only.
- **Not a clinical tool.** Nothing here is validated for diagnosis or treatment.

## REST API: not ready for participant data

The API starts, logs users in and creates sessions. Two gaps keep it from doing more:

- **Consent can't be recorded.** Every `/v1/sessions/{id}` route requires a consent record for the
  user. No route creates one, and records are held in memory only, so a restart loses them. Until
  this is designed, those routes answer 403 `CONSENT_REQUIRED`. The gate is deliberately left closed.
- **A started session doesn't advance.** `start` marks the session as running, but no route or
  worker steps it. Use the Python API (`APGISystem.step`) to run simulations.

In production mode the API also needs TLS certificate paths, and behind a proxy that ends TLS it
needs `FORWARDED_ALLOW_IPS`. `.env.example` lists the variables. `k8s/production/deployment.yaml`
does not set them all yet and has not been tried on a cluster.

## Legacy code

SSOT §3.1 allows older forms if they are labelled. Modules and documents marked `LEGACY` keep a
pre-1.2 form for comparison. They are outside the conformance claim and must not be used for new
results.

## Open items

- **Amendment 2.** SSOT v1.2 records it as filed on OSF (osf.io/yk29g) on 2026-12-09. The 1.2.0
  protocol bundle, prepared on 2026-12-03, still says `pending` with no DOI. The bundle is kept as
  published. It needs a new upstream release (B-14).
- **Administrative records (B-11).** `apgi-system` 1.2.0 has no git tag, GitHub release or DOI of
  its own yet. The DOI in `CITATION.cff` is that of the APGI v1.2 archive.
- **Corpus hygiene (B-16)** is open upstream.
- **Coverage.** CI measures coverage but sets no minimum (`COVERAGE_FLOOR=0`).
- **Dependencies.** Pillow has a published advisory, CVE-2026-137940, with no fixed version as of
  2026-12-24.
