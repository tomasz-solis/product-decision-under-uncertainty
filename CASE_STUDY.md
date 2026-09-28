# Case study: platform reliability investment

The published results of the current model. For the repo map and evidence workflow, see [README.md](README.md).

## Decision

- Decision: where to put one major platform investment over the next 24 months.
- Context: checkout reliability is under pressure, the product still needs to move forward, and only one path can be funded.
- Outcome: discounted 24-month net value in euros.

## Options

1. `Do Nothing`: keep the current path and absorb ongoing drift.
2. `Stabilize Core`: refactor the legacy checkout flow to remove failure exposure.
3. `Feature Extension`: add an optional express path that only helps adopters.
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
- Published run: `20,000` worlds, seed `42`, annual volume `250,000`, horizon `2` years, discount rate `8%`, declared model version `5.0.0`.
<!-- GENERATED:CASE_STUDY_RECOMMENDATION:END -->

## Default scenario

<!-- GENERATED:CASE_STUDY_BASE_SUMMARY:START -->
| Option | Expected Value | P05 | Median | P95 |
| --- | --- | --- | --- | --- |
| Stabilize Core | €373,233 | €-360,761 | €326,965 | €1,268,354 |
| Feature Extension | €197,060 | €-420,804 | €156,314 | €944,158 |
| Do Nothing | €-104,671 | €-145,374 | €-102,378 | €-69,716 |
| New Capability | €-991,538 | €-1,408,501 | €-1,001,211 | €-539,891 |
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

| Scenario | Selected Option | Option | Expected Value | P05 | Mean Regret | Eligible |
| --- | --- | --- | --- | --- | --- | --- |
| Mid-range pressure | Stabilize Core | Stabilize Core | €373,233 | €-360,761 | €131,457 | no |
| Mid-range pressure | Stabilize Core | Feature Extension | €197,060 | €-420,804 | €307,630 | no |
| Mid-range pressure | Stabilize Core | Do Nothing | €-104,671 | €-145,374 | €609,361 | no |
| Mid-range pressure | Stabilize Core | New Capability | €-991,538 | €-1,408,501 | €1,496,228 | no |
| Reliability crisis | Do Nothing | Stabilize Core | €207,664 | €-440,239 | €44,389 | no |
| Reliability crisis | Do Nothing | Do Nothing | €-153,927 | €-199,129 | €405,981 | yes |
| Reliability crisis | Do Nothing | Feature Extension | €-325,899 | €-701,657 | €577,952 | no |
| Reliability crisis | Do Nothing | New Capability | €-1,707,050 | €-2,102,293 | €1,959,103 | no |
| Growth-friendly recovery | Feature Extension | Feature Extension | €587,875 | €-11,597 | €126,761 | yes |
| Growth-friendly recovery | Feature Extension | Stabilize Core | €377,831 | €-315,644 | €336,804 | no |
| Growth-friendly recovery | Feature Extension | New Capability | €72,159 | €-480,130 | €642,476 | no |
| Growth-friendly recovery | Feature Extension | Do Nothing | €-80,035 | €-112,801 | €794,671 | no |
<!-- GENERATED:CASE_STUDY_SCENARIOS:END -->

## Guardrail eligibility

<!-- GENERATED:CASE_STUDY_ELIGIBILITY:START -->
- Policy-defining: this table decides the recommendation.
- An option stays eligible only if it passes both the downside floor and the regret cap.

| Option | Expected Value | P05 | Downside Slack | Mean Regret | Regret Slack | Eligible | Failure Reason |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Stabilize Core | €373,233 | €-360,761 | €-60,761 | €131,457 | €318,543 | no | fails the downside floor |
| Feature Extension | €197,060 | €-420,804 | €-120,804 | €307,630 | €142,370 | no | fails the downside floor |
| Do Nothing | €-104,671 | €-145,374 | €154,626 | €609,361 | €-159,361 | no | fails the regret cap |
| New Capability | €-991,538 | €-1,408,501 | €-1,108,501 | €1,496,228 | €-1,046,228 | no | fails both guardrails |
<!-- GENERATED:CASE_STUDY_ELIGIBILITY:END -->

## Payoff gap: selected vs comparison option

<!-- GENERATED:CASE_STUDY_PAYOFF_DELTA:START -->
- Selected option: **Stabilize Core**.
- Best excluded alternative: **Feature Extension**.
- Mean payoff delta: €176,174 (selected option leads the comparison option).
- P05 payoff delta: €-611,191.
- Win rate vs comparison: 63%.
- This section is descriptive. It ranks parameters by how closely they move with the payoff gap between the selected and comparison options.

| Parameter | Unit | Delta rho | Sampled range | Interpretation |
| --- | --- | --- | --- | --- |
| extension_uptake | adopter_share | -0.68 | 0.101 to 0.499 | Descriptive: how closely this parameter moves with the payoff gap. |
| extension_value_per_uptake_eur | eur_per_adopting_unit | -0.46 | 2.032 to 6.967 | Descriptive: how closely this parameter moves with the payoff gap. |
| baseline_failure_rate | share_of_volume | +0.45 | 0.041 to 0.150 | Descriptive: how closely this parameter moves with the payoff gap. |
<!-- GENERATED:CASE_STUDY_PAYOFF_DELTA:END -->

## Policy frontier

<!-- GENERATED:CASE_STUDY_FRONTIER:START -->
- The full-option frontier reruns the whole policy and records the first threshold change that flips the recommendation.

| Threshold | Current value | Raw switching value | Display switching value | First switching option | Switch type | Direction | Interpretation |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Downside floor | €-300,000 | not observed | not observed | not observed | no switch observed | not observed | No value in the tested range changes the selected option. |
| Regret cap | €450,000 | 609,360.6 | €609,360.6 | Do Nothing | exact match | more permissive | Full-option sweep: Stabilize Core switches to Do Nothing when the regret cap moves up to 609,360.57 EUR. |
| EV tolerance | €100,000 | not observed | not observed | not observed | no switch observed | not observed | No value in the tested range changes the selected option. |
- Context only: this table follows the main comparison option (the policy runner-up or the best excluded alternative).

| Threshold | Current value | Comparison threshold | Status | Interpretation |
| --- | --- | --- | --- | --- |
| Downside floor | €-300,000 | €-420,803.7 | runner-up threshold reached | Feature Extension becomes eligible on downside once the floor is relaxed to -420,803.72 EUR. |
| Regret cap | €450,000 | not needed | already non-binding | Feature Extension already passes the regret cap. |
| EV tolerance | €100,000 | not needed | not binding | EV tolerance doesn't bind until both options are eligible. |

| Threshold | Tested range | Selection switched? | Switching option(s) |
| --- | --- | --- | --- |
| EV tolerance | €75,000 to €125,000 | no | none |
| Regret cap | €400,000 to €650,000 | yes | Do Nothing |
| Downside floor | €-350,000 to €-250,000 | no | none |
<!-- GENERATED:CASE_STUDY_FRONTIER:END -->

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
| stabilize_failure_reduction | +0.85 | +0.85 to +0.86 |
| stabilize_core_launch_delay_months | -0.62 | -0.64 to -0.62 |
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
| extension_uptake | adopter_share | €72,118 | 55% | Share of users who adopt the optional express path. |
| extension_value_per_uptake_eur | eur_per_adopting_unit | €35,757 | 27% | Additional value created by one adopting unit before decay or disablement. |
| baseline_failure_rate | share_of_volume | €28,312 | 22% | Share of annual volume that fails on the legacy path before any intervention. |
| stabilize_failure_reduction | share_of_failure_removed | €19,422 | 15% | Share of baseline failure exposure removed by the core-stability option. |
| cost_per_failure_eur | eur_per_failure | €11,328 | 9% | Direct operational cost created by one failed unit. |
| failure_to_churn_rel | revenue_penalty_share | €5,000 | 4% | Relative downstream value loss that follows when one failure damages trust, retention, or future conversion for the affected unit. |
| stabilize_core_launch_delay_months | months | €1,190 | 1% | Time before the stabilize-core investment begins producing production benefits. |
<!-- GENERATED:CASE_STUDY_VALUE_OF_INFORMATION:END -->

## How to read the result

- No option clears both guardrails. `Stabilize Core` wins on the expected-value fallback, not as a safe pick.
- `Feature Extension` is the best excluded alternative. It trails `Stabilize Core` on expected value and misses the downside floor.
- `Do Nothing` passes the downside floor but misses the regret cap.
- The scenario table moves outside business conditions too, not only how well each option works.
- The payoff gap section is descriptive. The policy frontier is what shows which threshold change would flip the recommendation.
- The robustness artifact includes a dependency ablation that reruns the model with every correlation set to zero. Use it to check whether the copula changes the recommendation or mostly the shape of the downside.
