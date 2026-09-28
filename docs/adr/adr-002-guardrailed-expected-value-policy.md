# ADR-002: Guardrailed expected-value decision policy

## Decision

Pick the recommendation with a two-stage guardrailed expected-value policy, not the highest expected value outright.

1. An option is eligible only if it clears a downside floor (P05 >= threshold) and a regret cap (mean regret <= threshold).
2. Among eligible options, the highest expected value wins. Inside a set EV tolerance band, the lower-regret option wins.
3. If no option clears both guardrails, the policy falls back to expected value and labels the result as outside safe bounds.

## Why

Expected value alone treats a large negative tail and an equal positive tail as interchangeable if the mean doesn't change. Platform investment decisions aren't made by a risk-neutral actor. A P05 of -EUR 420k on a 24-month bet is an outcome leadership has to live with.

Separating "is this option safe enough to consider?" (guardrails) from "which safe option is best?" (expected value) keeps both questions explicit and configurable. Stakeholders can argue with one threshold instead of the whole model, and the policy frontier shows how sensitive the recommendation is to each threshold.

## Limits

- The thresholds are elicited risk preferences, not derived from a utility function. They record what a leadership team says it can tolerate.
- The EV fallback is blunt on purpose. When nothing is safe it returns the least bad option, and the narrative has to flag that the decision is outside what the policy was designed for.
- Mean regret is one of several regret measures (max regret, CVaR of regret). It was chosen because it is easy to interpret.

## Alternatives considered

| Alternative | Verdict |
|---|---|
| Pure expected value | Rejected: hides asymmetric downside, which is why this decision is hard |
| One utility function | Rejected: a risk-aversion coefficient is harder to challenge in review than two thresholds in business units |
| Hard veto, no fallback | Rejected: "no recommendation" is less useful than the least bad option with an explicit warning |

## References

- `simulator/policy.py`: `select_recommendation` and `build_policy_eligibility_table`
- `simulator/config.yaml` (`decision_policy`): the thresholds
- `NARRATIVE.md`: how the fallback case is framed for stakeholders
- `METHODS.md` ("Guardrailed expected value"): method summary
