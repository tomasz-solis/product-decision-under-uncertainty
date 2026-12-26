# Methods

The statistical and decision-analysis techniques in this project, so a reviewer can judge the choices without reading the code. Each entry says what the technique does, why it's here, where it lives and what its limits are.

## Joint-world sampling

### Gaussian copula with Spearman-to-Pearson conversion

Samples a joint distribution over the uncertain parameters while keeping each marginal in its natural form (`tri`, `uniform`, `lognormal` or `constant`).

Why: in worse reliability worlds, failure rate, failure cost and failure-linked churn move together. Full independence understates that. One joint parametric distribution would need more tail detail than the assumptions support. The copula lets each marginal be elicited on its own and adds a small dependency map a reviewer can read from the config.

Where: `simulator/simulation.py::_sample_dependent_uniforms` (sampling), `simulator/config.yaml` (`dependencies.rank_correlations`, the dependency map), `docs/adr/adr-001-gaussian-copula.md` (the decision and its limits).

Limits: Gaussian copulas have symmetric tails, so joint extreme moves are understated compared with heavier-tailed options such as a t-copula. Fine for a case study, not for a production tail-risk engine.

### Spearman-to-Pearson conversion (`2·sin(π·ρ/6)`)

Converts a requested Spearman rank correlation into the Pearson correlation the copula needs in normal space.

Why: rank correlations are easier for experts to give ("how often do these two move together?"). The conversion keeps the input readable and the copula maths correct.

Where: `simulator/simulation.py::_sample_dependent_uniforms`, the line that computes `gaussian_corr`.

### Nearest-correlation-matrix projection

If the requested correlation matrix isn't positive semi-definite (several elicited correlations can be plausible one by one but inconsistent together), it is projected onto the nearest valid matrix by clipping eigenvalues.

Why: the sampler neither crashes nor silently produces invalid results. A `RuntimeWarning` fires if the change exceeds 0.05, flagging the inconsistency in the inputs.

Where: `simulator/simulation.py::_nearest_correlation_matrix`.

### Explicit Cholesky with per-marginal inverse CDF

The Cholesky decomposition of the correlation matrix is computed once per run and turns independent standard normals into correlated ones. Each correlated normal is mapped to a uniform with the normal CDF, then to its target marginal with a hand-written inverse CDF (triangular, uniform or lognormal).

Why: no `scipy` dependency. More important, the explicit chain is deterministic across platforms for a fixed seed: the seed-42 run gives identical output on different machines.

Where: `simulator/simulation.py::_sample_dependent_uniforms` and `simulator/simulation.py::_inverse_cdf_param`.

### Shared latent draw for regression events

One vector of uniform draws is generated before any option is evaluated. Every option compares the same draw with its own event probability to decide whether a regression happens.

Why: options in the same sampled world face the regression together (given their own multiplier). Without it, options could gain or lose from different random draws of the same event, which muddies the comparison within a world.

Where: `simulator/simulation.py::_run_simulation_from_config` (generates `shared_risk_draws`) and `simulator/simulation.py::_sample_regression_cost`.

## Timing and cashflow model

### Monthly discounting grid with launch delay and ramp

Benefits run on a monthly grid instead of one discount factor on a full-horizon total. Each month has an active flag (after launch), a ramp weight (linear from 0 at launch to 1 at full benefit) and a discount weight. Together they give discounted benefit-years, active years and remaining drift years per sampled world.

Why: options with longer delays and slower ramps earn less discounted value than faster ones, which a full-horizon shortcut misses. The cost-overrun multiplier also lands in the right relation to benefit timing.

Where: `simulator/simulation.py::_option_timing_summary` and `simulator/simulation.py::_monthly_timing_profiles`.

## Decision policy

### Guardrailed expected value

An option is eligible only if it passes a downside floor (P05 ≥ threshold) and a regret cap (P95 regret ≤ threshold). Among eligible options the highest EV wins; inside a set EV tolerance band, the lowest P95 regret wins. If nothing clears both guardrails, the policy falls back to EV.

The cap reads P95 regret because mean regret equals E[best option] minus the option's EV. A cap on it is an EV floor, and a mean-regret tie-break always agrees with the EV ranking.

Why: it separates "is this option safe enough to consider?" from "which safe option is best?". The thresholds are explicit and configurable, so stakeholders argue with thresholds instead of the model.

Where: `simulator/policy.py::select_recommendation` and `simulator/config.yaml` (`decision_policy`).

### Assumption switches

Holds one uncertain input at one value at a time, across its own low-to-high range, while every other input keeps its sampled values. Applies the policy at each value and records where the selected option changes. Lognormal inputs run from P05 to P95.

Why: it answers "if this input were X and every other input kept its range, would the call change?" Rank correlation cannot answer that. An input can drive one option's payoff and never change which option is picked.

Limits: it moves one input at a time. Correlated partners are not moved: when an input is held at a value, the inputs correlated with it keep their sampled values. It reuses the same sampled worlds, runs the model at 9 or 10 values per input and interpolates the option figures between them, so a switch point is accurate to about 2% of the input's range. Holding an input at one value also removes its uncertainty, so an option can switch in by clearing the guardrails without the highest expected value. The table gives the reason for each switch.

Where: `simulator/assumption_switches.py::assumption_switches` and `artifacts/case_study/assumption_switches.json`.

### Policy frontier (full-option threshold sweep)

For each threshold (downside floor, regret cap, EV tolerance), tests every value at which an option starts or stops passing and reruns the policy on the same simulated results. Records the first value that changes the selected option across all options.

Why: it answers "how wrong would this threshold have to be for the recommendation to flip?" In a stakeholder review that is more useful than the recommendation itself.

Where: `simulator/policy.py::policy_frontier_analysis` and `simulator/policy.py::policy_frontier_grid`.

### Decision-rule comparison

Scores the same sampled worlds under five rules: highest expected value, lowest P95 regret, highest P05, expected value blended with CVaR 5%, and an exponential-utility certainty equivalent. The guardrail policy is not counted as a sixth, because on its fallback it repeats the first rule.

Each rule is scored twice. Payoffs are changes from today, so they leave out the failure losses the checkout already carries. Those losses are the same for every option in a given world, so they cancel out of expected-value gaps and regret. They do not cancel out of a rule that reads one option's bad outcomes, because the worlds with high losses are also the worlds where fixing failures pays most. The second score subtracts them.

Why: a recommendation that holds under one decision rule only is a property of the rule. A pick that changes with the starting point is a property of the starting point. In the published run, the cautious rules move to Do Nothing when counting changes from today and stay with Stabilize Core when the losses count.

The last two rules need a parameter (a tail weight, a risk tolerance) that nothing in the model supports. They are swept from risk-neutral towards risk-averse, and the artifact records the first setting at which the pick changes. Tail weight runs from 0 to 1 in steps of 0.01. Risk tolerance runs from 100 times the payoff spread down to 0.01 times it, on a log grid of 401 points.

Limits: the switch points are grid values, accurate to one grid step. Lowest P95 regret stands in for minimax regret, because the maximum regret over sampled worlds is one draw from the tail and moves with the seed. The certainty equivalent assumes constant absolute risk aversion.

Where: `simulator/decision_rules.py::decision_rule_comparison` and `artifacts/case_study/decision_rules.json`.

### Descriptive-vs-causal separation

The payoff-delta diagnostic (which parameters move with the payoff gap between the selected option and its comparison) and the results that apply the policy (assumption switches and the policy frontier) are kept strictly apart in code, docs and artifacts.

Why: it avoids presenting a descriptive correlation as the answer to a causal question. An input that moves with the payoff gap does not always change the pick. METHODOLOGY.md and CASE_STUDY.md both say so.

Where: `simulator/policy.py::payoff_delta_diagnostic` vs `simulator/policy.py::policy_frontier_analysis`.

## Diagnostics and robustness

### Partial rank correlation with bootstrap CI

For each option and parameter, computes the partial rank correlation with the option payoff, controlling for all other parameters. A bootstrap CI uses 200 resamples. Rows whose CI crosses zero are dropped.

Why: plain Spearman correlations can be spurious when parameters are correlated with each other, which they are here by design. The CI filter means only robust drivers appear in the driver analysis and the recommendation text.

Limits: it is still a linear approximation in rank space and misses non-linear interactions.

Where: `simulator/analytics.py::_partial_rank_correlations`, `simulator/analytics.py::_ResampledRanks`, `simulator/analytics.py::driver_analysis`.

### Independence ablation (dependency-model check)

Reruns the full simulation with every correlation set to zero and compares the recommendation, EV and P05 with the correlated run.

Why: it answers "does the copula matter for this result?" If the results hold under independence, the dependency model isn't load-bearing. If they change, the elicited correlations deserve scrutiny.

Where: `simulator/analytics.py::independence_ablation` and `simulator/robustness.py::build_robustness_report`.

### Dependency-value frontier

For each dependency pair, sweeps the rank correlation over 0.0, 0.2, 0.4, 0.6 and 0.8 with the others fixed, reruns the full policy and records whether the recommendation changes.

Why: the ablation shows whether correlations matter in total. This shows which ones drive it and how far each would have to move to flip the recommendation.

Where: `simulator/robustness.py::_dependency_value_frontier`.

### Stability sweep (seed × world-count grid)

Reruns the simulation across 6 seeds and 4 world counts (5k, 10k, 20k, 40k) and records the recommendation, EV and P05 each time.

Why: it separates Monte Carlo noise (seed sensitivity) from convergence (world-count sensitivity). A result that is stable across seeds at 5k worlds is different from one that only settles at 20k.

Where: `simulator/analytics.py::stability_analysis` and `simulator/robustness.py::_convergence_rows`.

### Materiality filter (bootstrap CI gate)

A driver is published only if its absolute partial rank correlation clears a set threshold (default 0.10) and its bootstrap CI doesn't cross zero.

Why: it keeps small, noisy associations out of the driver analysis. The published drivers explain one option's payoff. The assumption switches show what would change the pick.

Where: `simulator/output_utils.py::material_driver_rows` and `simulator/config.yaml` (`analysis.sensitivity_materiality_threshold_abs_spearman`).

### Value of information (EVPI and EVPPI)

Measures how much the decision would improve if uncertainty were resolved before choosing. EVPI (expected value of perfect information) is the gain from resolving everything. EVPPI (expected value of partial perfect information) is the gain from resolving one parameter alone, estimated by splitting the sampled worlds into equal-count quantile bins of that parameter and taking the best option by conditional mean in each bin.

Why: it gives a euro answer to "what should we measure first?". EVPI equals the mean regret of the expected-value-optimal option, so for a team that picks the highest expected value it caps what any data collection could be worth. It is not a cap for a team that follows another rule, such as guardrails. The EVPPI ranking turns "measure this first" into a spending priority you can defend. In the published run it puts `extension_uptake` first (€72k) and gives do-nothing drift cost €0, even though drift cost is the strongest driver of the Do Nothing payoff.

Limits: the binned estimator stays within `[0, EVPI]`, but it is coarse for continuous parameters and the values don't add up across parameters. It uses the option with the highest expected value, not the policy pick. The two are the same in the published run and can differ in another one.

Where: `simulator/analytics.py::value_of_information` and `simulator/analytics.py::_evppi_for_parameter`.

### Value of an imperfect pilot

Measures what a pilot is worth when it reads one share, such as uptake, with error. It reweights the sampled worlds by each possible reading, applies the team's policy again and averages the gain over the readings. Correlated inputs move with the share.

Why: perfect information is a ceiling and a real pilot falls short of it. The pilot has two errors. Sampling noise shrinks with more orders. The gap between the pilot and the full launch does not.

Limits: the gap is set by judgment. The cost of running the pilot is left out. The same worlds choose and score the pick. Under guardrails the gain in expected value can be negative.

Where: `simulator/pilot.py::pilot_value`.

## Governance

### Assumption provenance registry

Every modelled input (parameters, policy thresholds, simulation settings, dependencies, scenarios) has a registry entry with `source_type`, `source_reference`, `reason_for_range` (or choice), `owner` and `last_updated`. A machine-readable `assumption_manifest.json` is generated into the artifact folder.

Why: a reviewer can challenge one parameter instead of the whole model, and "why is this number here?" has an answer without reading code.

Where: `simulator/parameter_registry.yaml`, `simulator/assumption_registry.yaml`, `simulator/provenance.py::build_assumption_manifest`.

### Calibration contract

A YAML contract sets, for each evidence-backed target, the raw data grain, required columns, transformation rule, quality checks and output artifact. An evidence profiler checks raw files against it before any candidate value is derived.

Why: the path from a raw public file to a candidate parameter is explicit and machine-checked, not buried in a notebook. Real calibration data enters the model here.

Where: `simulator/calibration_contract.yaml`, `simulator/calibration.py`, `simulator/evidence.py::profile_public_evidence`.

### Artifact freshness check

CI regenerates the published artifacts (markdown fragments, JSON, CSV, HTML) on every push and fails if they differ from what is checked in. A SHA fingerprint of the config inputs drives the stability-run cache, so reruns only happen when something changes.

Why: the published case study always matches the model code. Drift between them is a CI failure.

Where: `simulator/artifact_freshness.py` and `.github/workflows/ci.yml` (the "Fail if generated outputs are stale" step).
