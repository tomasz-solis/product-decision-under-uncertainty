# Assumptions

The main assumption names in the case study. Provenance is in [parameter_provenance.md](parameter_provenance.md). The dependency choice is in [../docs/adr/adr-001-gaussian-copula.md](../docs/adr/adr-001-gaussian-copula.md).

## Core economics

| Name | Meaning |
|---|---|
| `baseline_failure_rate` | Share of annual volume that fails on the legacy path before any fix |
| `value_per_success_eur` | Value created when one unit succeeds |
| `cost_per_failure_eur` | Direct cost of one failed unit |
| `failure_to_churn_rel` | Relative value lost when failures damage trust or retention |

## Option effectiveness

| Name | Meaning |
|---|---|
| `stabilize_failure_reduction` | Share of baseline failure exposure removed by Stabilize Core |
| `extension_uptake` | Share of checkout volume (orders) that goes through the optional express path |
| `extension_exposure_reduction` | Failure exposure removed on express-path orders |
| `extension_value_per_uptake_eur` | Extra value per express-path order, before leakage |
| `extension_loss_rate` | Share of extension value lost to decay or disablement |
| `new_capability_uplift` | Relative uplift on successful volume from New Capability |

## Release risk

| Name | Meaning |
|---|---|
| `regression_event_prob` | Base probability that a shipped option causes a regression |
| `regression_event_cost_eur` | Heavy-tailed cost of that regression |
| `*_regression_prob_multiplier` | Per-option multiplier on the base regression probability |

## Costs and timing

| Name | Meaning |
|---|---|
| `*_upfront_cost_eur` | One-time investment per option |
| `*_annual_maintenance_cost_eur` | Yearly running cost per option after launch |
| `do_nothing_drift_cost_eur` | Yearly cost of staying on the current path without stabilising |
| `*_launch_delay_months` | Months before the option starts creating value |
| `*_benefit_ramp_months` | Months from launch to full value |
| `*_cost_overrun_multiplier` | Delivery-cost multiplier on the upfront cost |
