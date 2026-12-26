# Case study: platform reliability investment

The published results of the current model. The company and its inputs are synthetic. The range for the checkout failure rate roughly follows one public proxy, and every other input is set by judgment. For the repo map and evidence workflow, see [README.md](README.md).

## Decision

- Decision: where to put one major platform investment over the next 24 months.
- Context: checkout reliability is under pressure, the product still needs to move forward, and only one path can be funded.
- Outcome: discounted 24-month net value in euros.

## Options

1. `Do Nothing`: keep the current path and absorb ongoing drift.
2. `Stabilize Core`: refactor the legacy checkout flow to remove failure exposure.
3. `Feature Extension`: add an optional express path that only helps the orders that go through it.
4. `New Capability`: build a fraud-prevention capability that adds upside while the legacy drift continues.

## Supporting docs

- Assumptions: [simulator/parameter_provenance.md](simulator/parameter_provenance.md)
- Formulas: [simulator/formulas.md](simulator/formulas.md)
- Config and policy: [simulator/config.yaml](simulator/config.yaml)

## Evidence

One public proxy dataset feeds the evidence workflow for `baseline_failure_rate`. It produces a candidate value in [artifacts/evidence/parameter_candidates.json](artifacts/evidence/parameter_candidates.json). It doesn't update the config automatically, because the source is a proxy benchmark and not a like-for-like SaaS checkout dataset.

## Published recommendation

<!-- GENERATED:CASE_STUDY_RECOMMENDATION:START -->
- Recommendation: **Stabilize Core**.
- Policy: `guardrailed_expected_value`.
- Why: No option clears both guardrails, so the policy falls back to expected value.
- Best excluded alternative: **Feature Extension**.
- Expected-value comparison: the selected option leads **Feature Extension** by €176,174.
- Published run: `20,000` worlds, seed `42`, annual volume `250,000`, horizon `2` years, discount rate `8%`, declared model version `6.0.0`.
<!-- GENERATED:CASE_STUDY_RECOMMENDATION:END -->

## Default scenario

<!-- GENERATED:CASE_STUDY_BASE_SUMMARY:START -->
| Option | Expected Value | P05 | Median | P95 |
| --- | --- | --- | --- | --- |
| Stabilize Core | €373,233 | -€360,761 | €326,965 | €1,268,354 |
| Feature Extension | €197,060 | -€420,804 | €156,314 | €944,158 |
| Do Nothing | -€104,671 | -€145,374 | -€102,378 | -€69,716 |
| New Capability | -€991,538 | -€1,408,501 | -€1,001,211 | -€539,891 |
<!-- GENERATED:CASE_STUDY_BASE_SUMMARY:END -->

## Regret and win rate

<!-- GENERATED:CASE_STUDY_REGRET:START -->
| Option | Win Rate | Mean Regret | P95 Regret |
| --- | --- | --- | --- |
| Stabilize Core | 58% | €131,457 | €613,541 |
| Feature Extension | 34% | €307,630 | €1,045,854 |
| Do Nothing | 8% | €609,361 | €1,417,443 |
| New Capability | 0% | €1,496,228 | €2,389,647 |
<!-- GENERATED:CASE_STUDY_REGRET:END -->

## Scenario comparison

<!-- GENERATED:CASE_STUDY_SCENARIOS:START -->
Scenario descriptions:
- `Mid-range pressure` (`mid_range_pressure`): Reliability pressure is meaningful, but the business is not yet in a crisis state.
- `Reliability crisis` (`reliability_crisis`): Reliability pain intensifies, drift gets costlier, and delivery gets harder.
- `Growth-friendly recovery` (`growth_friendly_recovery`): Economics strengthen, reliability pressure eases, and delivery conditions improve.

| Scenario | Selected Option | Option | Expected Value | P05 | P95 Regret | Eligible |
| --- | --- | --- | --- | --- | --- | --- |
| Mid-range pressure | Stabilize Core | Stabilize Core | €373,233 | -€360,761 | €613,541 | no |
| Mid-range pressure | Stabilize Core | Feature Extension | €197,060 | -€420,804 | €1,045,854 | no |
| Mid-range pressure | Stabilize Core | Do Nothing | -€104,671 | -€145,374 | €1,417,443 | no |
| Mid-range pressure | Stabilize Core | New Capability | -€991,538 | -€1,408,501 | €2,389,647 | no |
| Reliability crisis | Stabilize Core | Stabilize Core | €207,664 | -€440,239 | €297,375 | no |
| Reliability crisis | Stabilize Core | Do Nothing | -€153,927 | -€199,129 | €1,152,583 | no |
| Reliability crisis | Stabilize Core | Feature Extension | -€325,899 | -€701,657 | €1,254,787 | no |
| Reliability crisis | Stabilize Core | New Capability | -€1,707,050 | -€2,102,293 | €2,773,203 | no |
| Growth-friendly recovery | Feature Extension | Feature Extension | €587,875 | -€11,597 | €610,342 | yes |
| Growth-friendly recovery | Feature Extension | Stabilize Core | €377,831 | -€315,644 | €977,324 | no |
| Growth-friendly recovery | Feature Extension | New Capability | €72,159 | -€480,130 | €1,531,374 | no |
| Growth-friendly recovery | Feature Extension | Do Nothing | -€80,035 | -€112,801 | €1,503,434 | no |
<!-- GENERATED:CASE_STUDY_SCENARIOS:END -->

## Guardrail eligibility

<!-- GENERATED:CASE_STUDY_ELIGIBILITY:START -->
- Policy-defining: this table decides the recommendation.
- An option stays eligible only if it passes both the downside floor and the regret cap.

| Option | Expected Value | P05 | Downside Slack | P95 Regret | Regret Slack | Eligible | Failure Reason |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Stabilize Core | €373,233 | -€360,761 | -€60,761 | €613,541 | €136,459 | no | fails the downside floor |
| Feature Extension | €197,060 | -€420,804 | -€120,804 | €1,045,854 | -€295,854 | no | fails both guardrails |
| Do Nothing | -€104,671 | -€145,374 | €154,626 | €1,417,443 | -€667,443 | no | fails the regret cap |
| New Capability | -€991,538 | -€1,408,501 | -€1,108,501 | €2,389,647 | -€1,639,647 | no | fails both guardrails |
<!-- GENERATED:CASE_STUDY_ELIGIBILITY:END -->

## Payoff gap: selected vs comparison option

<!-- GENERATED:CASE_STUDY_PAYOFF_DELTA:START -->
- Selected option: **Stabilize Core**.
- Best excluded alternative: **Feature Extension**.
- Mean payoff delta: €176,174 (selected option leads the comparison option).
- P05 payoff delta: -€611,191.
- Win rate vs comparison: 63%.
- This section is descriptive. It ranks parameters by how closely they move with the payoff gap between the selected and comparison options.

| Parameter | Unit | Delta rho | Sampled range | Interpretation |
| --- | --- | --- | --- | --- |
| extension_uptake | share_of_orders | -0.68 | 0.101 to 0.499 | Descriptive: how closely this parameter moves with the payoff gap. |
| extension_value_per_uptake_eur | eur_per_express_order | -0.46 | 2.032 to 6.967 | Descriptive: how closely this parameter moves with the payoff gap. |
| baseline_failure_rate | share_of_volume | +0.45 | 0.041 to 0.150 | Descriptive: how closely this parameter moves with the payoff gap. |
<!-- GENERATED:CASE_STUDY_PAYOFF_DELTA:END -->

## Policy frontier

<!-- GENERATED:CASE_STUDY_FRONTIER:START -->
- The full-option frontier reruns the whole policy and records the first threshold change that flips the recommendation.

| Threshold | Current value | Raw switching value | Display switching value | First switching option | Switch type | Direction | Interpretation |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Downside floor | -€300,000 | not observed | not observed | not observed | no switch observed | not observed | No value in the tested range changes the selected option. |
| Regret cap | €750,000 | 1,417,442.6 | €1,417,442.6 | Do Nothing | exact match | more permissive | Full-option sweep: Stabilize Core switches to Do Nothing when the regret cap moves up to 1,417,442.65 EUR. |
| EV tolerance | €100,000 | not observed | not observed | not observed | no switch observed | not observed | No value in the tested range changes the selected option. |
- Context only: this table follows the main comparison option (the policy runner-up or the best excluded alternative).

| Threshold | Current value | Comparison threshold | Status | Interpretation |
| --- | --- | --- | --- | --- |
| Downside floor | -€300,000 | -€420,803.7 | runner-up threshold reached | Feature Extension becomes eligible on downside once the floor is relaxed to -420,803.72 EUR. |
| Regret cap | €750,000 | €1,045,854.4 | runner-up threshold reached | Feature Extension becomes eligible on regret once the cap rises to 1,045,854.44 EUR. |
| EV tolerance | €100,000 | not needed | not binding | EV tolerance doesn't bind until both options are eligible. |

| Threshold | Tested range | Selection switched? | Switching option(s) |
| --- | --- | --- | --- |
| EV tolerance | €75,000 to €125,000 | no | none |
| Regret cap | €700,000 to €1,450,000 | yes | Do Nothing |
| Downside floor | -€350,000 to -€250,000 | no | none |
<!-- GENERATED:CASE_STUDY_FRONTIER:END -->

## Assumption switches

The input values at which the recommendation changes, nearest first.

<!-- GENERATED:CASE_STUDY_ASSUMPTION_SWITCHES:START -->
- Policy-defining: each row reruns the policy with one input held at one value.
- The question is what the pick would be if this input were X and every other input kept its range. Correlated inputs are not moved with it.
- Holding an input at one value also removes its uncertainty, so an option can start to clear the guardrails without the highest expected value. The last column says which it was.

| Input | Typical | If it were | The pick becomes | Why |
| --- | --- | --- | --- | --- |
| Extension uptake | 30% | 33% or more | Feature Extension | It is then the only option that clears both guardrails. |
| Failures Stabilize Core removes | 60% | 52% or less | Feature Extension | It then has the highest expected value. No option clears both guardrails. |
| Checkout failure rate | 10.0% | 7.2% to 7.6% | Feature Extension | It then has the highest expected value. No option clears both guardrails. |
| Checkout failure rate | 10.0% | 7.2% or less | Do Nothing | It is then the only option that clears both guardrails. |
| Value per express order | €4.00 | €6.20 or more | Feature Extension | It then has the highest expected value. No option clears both guardrails. |
| Stabilize Core launch delay | 5.0 months | 7.3 months or more | Feature Extension | It then has the highest expected value. No option clears both guardrails. |
<!-- GENERATED:CASE_STUDY_ASSUMPTION_SWITCHES:END -->

## Decision-rule comparison

The guardrail policy is one way to trade expected value against risk. This scores the same worlds under five other rules, to show whether the pick depends on the rule.

<!-- GENERATED:CASE_STUDY_DECISION_RULES:START -->
- The same sampled worlds, scored under five rules. The policy picks **Stabilize Core**.
- Each rule is scored twice. Payoffs count changes from today, so they leave out the money the checkout already loses to failures. The last column counts it.
- The last two rules need a risk attitude the model has no evidence for. They report the setting at which the pick changes, not a pick at an assumed setting.
- Do Nothing looks safest only because the figures count changes from today. The checkout already loses money to failures, and Do Nothing leaves those losses in place. Count them and Stabilize Core has the better bad case: -€4.4M against -€5.6M for Do Nothing.

| Rule | Counting changes from today | Counting today's failure losses too |
| --- | --- | --- |
| Highest expected value | Stabilize Core | Stabilize Core |
| Lowest P95 regret | Stabilize Core | Stabilize Core |
| Highest P05 | Do Nothing | Stabilize Core |
| Expected value blended with CVaR 5% | Stabilize Core, then Do Nothing from a tail weight of 0.60 | Stabilize Core at every setting tested |
| Certainty equivalent (exponential utility) | Stabilize Core, then Do Nothing below a risk tolerance of €162,196 | Stabilize Core at every setting tested |
<!-- GENERATED:CASE_STUDY_DECISION_RULES:END -->

## Published-case stability

<!-- GENERATED:CASE_STUDY_STABILITY:START -->
- Stability runs: `24` reruns of the published case with different seeds and world counts.
- Selected-option P05 range: €24,034.
- Comparison-option P05 range: €25,234.

Recommendation frequency:

| Option | Runs | Share |
| --- | --- | --- |
| Stabilize Core | 24 | 100% |

EV leader frequency:

| EV leader | Runs | Share |
| --- | --- | --- |
| Stabilize Core | 24 | 100% |
<!-- GENERATED:CASE_STUDY_STABILITY:END -->

## Material sensitivity

<!-- GENERATED:CASE_STUDY_SENSITIVITY:START -->
Decision-support view: partial rank correlation with bootstrap intervals. The descriptive Spearman output is in `artifacts/case_study/sensitivity.json`.

### Do Nothing
| Parameter | Partial rank corr | 95% CI |
| --- | --- | --- |
| do_nothing_drift_cost_eur | -1.00 | -1.00 to -1.00 |

### Feature Extension
| Parameter | Partial rank corr | 95% CI |
| --- | --- | --- |
| extension_uptake | +0.94 | +0.93 to +0.94 |
| extension_value_per_uptake_eur | +0.70 | +0.69 to +0.71 |
| baseline_failure_rate | +0.61 | +0.60 to +0.62 |

### New Capability
| Parameter | Partial rank corr | 95% CI |
| --- | --- | --- |
| new_capability_uplift | +0.86 | +0.86 to +0.86 |
| new_capability_cost_overrun_multiplier | -0.76 | -0.77 to -0.76 |
| value_per_success_eur | +0.58 | +0.57 to +0.59 |

### Stabilize Core
| Parameter | Partial rank corr | 95% CI |
| --- | --- | --- |
| baseline_failure_rate | +0.86 | +0.85 to +0.86 |
| stabilize_failure_reduction | +0.85 | +0.85 to +0.85 |
| stabilize_core_launch_delay_months | -0.62 | -0.63 to -0.62 |
<!-- GENERATED:CASE_STUDY_SENSITIVITY:END -->

## Value of information

A euro value for resolving each uncertainty before deciding. EVPI is the value of resolving everything. EVPPI is the value of resolving one parameter alone. It puts a number on the "what should we measure first?" question from [NARRATIVE.md](NARRATIVE.md).

<!-- GENERATED:CASE_STUDY_VALUE_OF_INFORMATION:START -->
- Which uncertainty is worth resolving before deciding. Measured against the expected-value-optimal action, not the policy pick.
- Expected-value-optimal action under full uncertainty: **Stabilize Core**.
- EVPI (value of resolving every uncertainty before deciding): €131,457.
- EVPPI is the value of resolving one parameter alone. Each is capped by the EVPI, and they don't add up across parameters.

| Parameter | Unit | EVPPI | Share of EVPI | What it measures |
| --- | --- | --- | --- | --- |
| extension_uptake | share_of_orders | €72,118 | 55% | Share of checkout volume (orders) that goes through the optional express path. |
| extension_value_per_uptake_eur | eur_per_express_order | €35,757 | 27% | Additional value created by one express-path order before decay or disablement. |
| baseline_failure_rate | share_of_volume | €28,312 | 22% | Share of annual volume that fails on the legacy path before any intervention. |
| stabilize_failure_reduction | share_of_failure_removed | €19,422 | 15% | Share of baseline failure exposure removed by the core-stability option. |
| cost_per_failure_eur | eur_per_failure | €11,328 | 9% | Direct operational cost created by one failed unit. |
| failure_to_churn_rel | revenue_penalty_share | €5,000 | 4% | Relative downstream value loss that follows when one failure damages trust, retention, or future conversion for the affected unit. |
| stabilize_core_launch_delay_months | months | €1,190 | 1% | Time before the stabilize-core investment begins producing production benefits. |
<!-- GENERATED:CASE_STUDY_VALUE_OF_INFORMATION:END -->

## How to read the result

- No option clears both guardrails. `Stabilize Core` wins because it has the highest expected value, and it misses the downside floor.
- `Feature Extension` is the best excluded alternative. It trails `Stabilize Core` on expected value and misses both guardrails.
- `Do Nothing` passes the downside floor but misses the regret cap.
- The scenario table moves outside business conditions too, not only how well each option works.
- The payoff gap section is descriptive. The assumption switches show which input values would change the pick, and the policy frontier shows which limits would.
- The robustness artifact reruns the model with every correlation set to zero. The pick stays the same. No correlation tested between 0 and 0.8 changed it.
