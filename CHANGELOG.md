# Changelog

Changes to the decision model and its published case study, in [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) format. The `model_version` field in [simulator/config.yaml](simulator/config.yaml) is the machine-readable version of these entries and is fingerprinted into every generated artifact.

## [Unreleased]

### Changed

- The narrative prices the wait for a pilot, records a one-off exception where it used to reset the downside floor, and no longer reads 33% uptake as a pilot threshold.
- EVPI is described as a cap only for a team that picks the highest expected value.
- `extension_uptake` is defined everywhere as the share of checkout volume (orders) on the express path, which is how the model uses it. Related labels and units changed with it. No value or formula changed.

### Fixed

- The calibration contract asks for an annualised drift cost column. It averaged a monthly column and labelled the result as euros per year.
- Decision-rule comparison: each rule is now scored on changes from today and again with today's failure losses counted. The old table used the first only and read as "a risk-averse team should do nothing". Counting the losses reverses that. The guardrail policy no longer counts as a rule that agrees with itself.
- The app's scenario table follows the guardrails set on screen. It used the config's limits before.
- The no-YAML form keeps each input's own relative spread, so an unchanged form gives the published result. It narrowed the ranges before.
- The public-proxy toggle moves the typical failure rate and keeps the range. It narrowed the range to 10% before, which could change the pick by itself.
- Driver analysis: an input that never varies has a partial rank correlation of 0. It could show noise before.
- The driver note no longer says it shows what would change the recommendation.

### Added

- Value of an imperfect pilot: `simulator/pilot.py::pilot_value` prices a pilot with sampling noise and a gap to the full launch, under the team's policy (see METHODS.md).
- Assumption switches: the value of each input at which the pick changes, with the reason. Published as `artifacts/case_study/assumption_switches.{json,md}`, a CASE_STUDY.md section, and the first table in the app.
- Value of information: EVPI and per-parameter EVPPI, published as `artifacts/case_study/value_of_information.{json,md}` and a new CASE_STUDY.md section. Shows which uncertainty is worth resolving before deciding (see ADR-005 and METHODS.md).
- `LICENSE` (MIT).
- `Makefile` with the common commands (`install`, `app`, `artifacts`, `evidence`, `test`, `lint`, `format`, `type`, `check`, `ci`).
- `Dockerfile` for a one-command, lockfile-pinned run of the app.
- `.pre-commit-config.yaml` that mirrors the CI lint and hygiene checks locally.
- Architecture decision records: ADR-002 (guardrailed expected-value policy), ADR-003 (shared latent regression draw), ADR-004 (monthly timing and discounting), ADR-005 (value of information).
- README header: headline result, run and demo links, status badges.

## [6.0.0] - Current published model

### Added

- Decision-rule comparison: the pick under expected value, the guardrail policy, lowest P95 regret, an EV and CVaR blend, and an exponential-utility certainty equivalent. Published as `artifacts/case_study/decision_rules.{json,md}`, a CASE_STUDY.md section and an app table. The two risk-averse rules report the setting at which the pick changes (see METHODS.md).

### Changed

- The regret guardrail caps P95 regret, not mean regret. Mean regret equals E[best option] minus the option's EV, so the old cap was an EV floor and the EV-tolerance tie-break could never fire. The config key is `decision_policy.maximum_p95_regret_eur` (was `maximum_mean_regret_eur`), default €750,000. A config with the old key fails validation.
- Published case: the mid-range recommendation is unchanged (Stabilize Core on the EV fallback). The reliability-crisis scenario now selects Stabilize Core, not Do Nothing. The regret-cap switching value moved from €609k to €1,417k.
- Eligibility and scenario tables show P95 regret next to the regret slack. The trade-off chart plots expected value against P95 regret.

## [5.0.0]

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
