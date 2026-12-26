# Methodology

One decision, followed from assumptions to recommendation, with each step visible enough to challenge.

## 1. Define the decision and horizon

- One decision question.
- Four mutually exclusive options.
- A fixed 24-month horizon.
- Discounted monthly cashflows, not one payout for the whole horizon.

The published case models incremental net value in euros over that horizon.

## 2. Register the assumptions before running the model

Every input has a recorded source.

- Parameters: [simulator/parameter_registry.yaml](simulator/parameter_registry.yaml)
- Policy, dependency, scenario and reporting thresholds: [simulator/assumption_registry.yaml](simulator/assumption_registry.yaml)
- The generator exports one `assumption_manifest.json`, so the source of truth is machine-readable.

## 3. Sample uncertain worlds

Marginal distributions live in the config. A small Gaussian copula links the inputs most likely to move together:

- Worse reliability also raises failure cost and failure-linked churn.
- Higher extension uptake comes with higher extension value.
- Higher release-event probability comes with higher release severity.

The dependency map is small on purpose. It exists to avoid the weaker assumption that every input moves independently. The tradeoff is in [docs/adr/adr-001-gaussian-copula.md](docs/adr/adr-001-gaussian-copula.md).

## 4. Model timing, delivery and value

Each intervention has a launch delay, a benefit ramp and uncertain delivery-cost overrun. So no option gets full benefits from month one: drift continues while work is in flight, and later options earn less discounted value.

The equations are in [simulator/formulas.md](simulator/formulas.md).

## 5. Apply the recommendation policy

The policy is set in [simulator/config.yaml](simulator/config.yaml):

1. Keep options that clear the downside floor and the P95-regret cap.
2. Among those, pick the highest expected value.
3. If the EV gap is inside a set tolerance band, prefer the lower-regret option.
4. If no option clears both limits, fall back to the highest expected value and say so. The published run takes this branch.

The artifacts answer three separate questions:

- Assumption switches: which value of one input changes the pick while every other input keeps its range.
- A full-option policy frontier: which threshold change flips the recommendation first.
- A descriptive payoff diagnostic: selected option vs the main comparison option.

## 6. Keep descriptive results labelled

Sensitivity and payoff-delta views are descriptive, not causal.

- Sensitivity is rank association inside the sampled joint distribution.
- Payoff-delta rows show which parameters move with the gap between the selected and comparison options.
- Assumption switches and policy frontier rows apply the full policy across all options and record what flips the selection. These define policy.

## 7. Generate artifacts

The generator writes JSON, CSV and markdown fragments to [artifacts/case_study](artifacts/case_study). The metadata fingerprints the config, registries, code, generator script and lockfile, so the app can tell when published artifacts are stale.

## 8. Prepare for real evidence

One public proxy dataset is checked in for `baseline_failure_rate`. There is no like-for-like calibration source for the full model yet. What exists is the contract for turning evidence into parameters:

- Raw files go in [data/public/README.md](data/public/README.md).
- Each raw file needs an entry in [data/public/sources.yaml](data/public/sources.yaml).
- Profiling starts in [scripts/profile_public_evidence.py](scripts/profile_public_evidence.py).
- Calibration targets are in [simulator/calibration_contract.yaml](simulator/calibration_contract.yaml).
- Candidate values come from [scripts/build_parameter_candidates.py](scripts/build_parameter_candidates.py).
- Outputs land in [artifacts/evidence/public_data_profile.md](artifacts/evidence/public_data_profile.md) and [artifacts/evidence/parameter_candidates.md](artifacts/evidence/parameter_candidates.md).

Where a cost belongs:

- Direct support cost from one failure: `cost_per_failure_eur`.
- Lost customer trust from that failure: `failure_to_churn_rel * value_per_success_eur`.
- Engineering time burned every month on a brittle platform: `do_nothing_drift_cost_eur`.
