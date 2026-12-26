# ADR-005: Value of information (EVPI and EVPPI)

## Decision

Publish a value-of-information view next to the recommendation:

- EVPI: the expected gain from resolving every uncertainty before deciding.
- EVPPI per parameter: the expected gain from resolving one parameter alone.

EVPPI is estimated by splitting the sampled worlds into equal-count quantile bins of each parameter and taking the best option by conditional mean in each bin.

## Why

The narrative already said the most useful output of a sensitivity analysis is what to measure next, for example better telemetry on do-nothing drift cost before committing. That was prose. EVPI and EVPPI turn it into a euro figure, which is what a stakeholder needs to prioritise spending on measurement or discovery. The figure also corrected the example: in the published run drift cost has an EVPPI of €0 and `extension_uptake` leads at €72k.

EVPI also has a clean meaning here: it equals the mean regret of the expected-value-optimal option, so for a team that picks the highest expected value it caps what any data collection could be worth. It is not a cap for a team that follows the guardrail policy. `simulator/pilot.py` prices a pilot under that policy. The regret identity ties the view to the regret measures the policy already uses.

A binned estimator was chosen over regression or Gaussian-process EVPPI for the same reason the rest of the project avoids heavy machinery. It is transparent, needs no extra dependency, is deterministic for a fixed sample, and stays within `[0, EVPI]` by construction.

## Limits

- Binned EVPPI is a coarse approximation for continuous parameters. Bin count trades bias (too few bins) against variance (too many).
- EVPPI values don't add up across parameters. Resolving one changes the value of the others.
- The view uses the expected-value-optimal action (the risk-neutral baseline), not the guardrailed policy pick. It answers "what is the uncertainty worth?", not "what does the policy choose?".

## Alternatives considered

| Alternative | Verdict |
|---|---|
| Regression or Gaussian-process EVPPI (Strong & Oakley) | Rejected: more accurate for continuous inputs, but the extra dependencies and opacity aren't justified in a transparent case study |
| EVPI only | Rejected: one number doesn't say which uncertainty to resolve, and that's the actionable part |
| Keep it as prose | Rejected: a ranked euro figure is easier to act on than "measure this first" |

## References

- `simulator/analytics.py`: `value_of_information` and `_evppi_for_parameter`
- `simulator/report_markdown.py`: `build_value_of_information_markdown`
- `tests/test_value_of_information.py`: bounding and identity tests
- `METHODS.md` ("Value of information (EVPI and EVPPI)")
- `NARRATIVE.md` ("Using this pattern in a real review")
