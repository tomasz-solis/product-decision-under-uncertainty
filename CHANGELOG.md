# Changelog

Changes to the decision model and its published case study, in [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) format. The `model_version` field in [simulator/config.yaml](simulator/config.yaml) is the machine-readable version of these entries and is fingerprinted into every generated artifact.

## [Unreleased]

### Added

- Value of information: EVPI and per-parameter EVPPI, published as `artifacts/case_study/value_of_information.{json,md}` and a new CASE_STUDY.md section. Shows which uncertainty is worth resolving before deciding (see ADR-005 and METHODS.md).
- `LICENSE` (MIT).
- `Makefile` with the common commands (`install`, `app`, `artifacts`, `evidence`, `test`, `lint`, `format`, `type`, `check`, `ci`).
- `Dockerfile` for a one-command, lockfile-pinned run of the app.
- `.pre-commit-config.yaml` that mirrors the CI lint and hygiene checks locally.
- Architecture decision records: ADR-002 (guardrailed expected-value policy), ADR-003 (shared latent regression draw), ADR-004 (monthly timing and discounting), ADR-005 (value of information).
- README header: headline result, run and demo links, status badges.

## [5.0.0] - Current published model

### Added

- Full-option policy frontier: reruns the whole policy across a threshold grid and records the first change that flips the recommendation. Kept separate from the descriptive payoff-delta diagnostic.
- Robustness artifact with an independence ablation (all correlations set to zero) and a per-pair dependency frontier.
- Calibration contract and evidence profiling for one public proxy dataset (HM Land Registry completion benchmark) feeding `baseline_failure_rate`.
- Assumption registries (parameters and other assumptions) exported to a machine-readable `assumption_manifest.json`.
- Artifact freshness check: CI regenerates the published artifacts and fails on any drift from what is checked in.

### Changed

- Sensitivity reporting uses partial rank correlation with bootstrap confidence intervals and a materiality cutoff. The descriptive Spearman output is kept for inspection.
- Cashflows run on a monthly discounting grid with launch delay, benefit ramp and a cost-overrun multiplier per option (see ADR-004).

### Notes

- History before `5.0.0` isn't recorded here. From now on, any change that moves the published recommendation, a guardrail threshold or a modelled distribution bumps `model_version` and gets an entry here.
