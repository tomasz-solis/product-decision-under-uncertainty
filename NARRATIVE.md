# The decision, walked through

This file is about the decision itself: why it was hard, what the model said and how you would use the output in a real review. For the method, read [METHODOLOGY.md](METHODOLOGY.md). For the code, start with [simulator/simulation.py](simulator/simulation.py).

## The short version

In the published run, no option clears both guardrails. The policy falls back to expected value and picks Stabilize Core (EV €373k, ahead of Feature Extension at €197k). The honest label is "the best option when none of them is safe". The most useful output is the frontier: if the team's real regret tolerance is closer to €609k than €450k, the call changes.

## The situation

A checkout platform is under reliability pressure. The legacy flow fails on somewhere between 4% and 15% of volume. The range is wide because the team has no clean telemetry yet. Stopping all other work to stabilise isn't obviously right either, because the business also needs new capability and adoption growth.

Four options, and only one can be funded for the next 24 months:

1. Do Nothing: absorb the drift and keep the current path.
2. Stabilize Core: refactor the legacy checkout flow and remove the failure exposure.
3. Feature Extension: add an optional express path that helps adopters but leaves the legacy drift in place.
4. New Capability: build a fraud-prevention layer that adds upside on successful volume while the legacy drift continues.

A standard business case would estimate each payoff, pick the highest and show base, upside and downside scenarios. That doesn't work here.

## Why expected value alone is the wrong objective

Feature Extension has the highest expected value in some plausible worlds. With growth-friendly conditions and high uptake, it leads by a clear margin, so "pick the highest EV" would often choose it.

But expected value weighs a -€420k tail and a +€100k gain the same way, as long as the mean works out. That only suits a truly risk-neutral decision maker. A P05 of -€420k on a 24-month investment is a real outcome a leadership team has to explain.

The model encodes this as two guardrails:

- Downside floor: the P05 outcome (the cutoff for the worst 5% of sampled worlds) must stay above -€300k. Options below it are too likely to destroy value.
- Regret cap: mean regret (how far behind the best option the choice ends up, averaged over all sampled worlds) must stay below €450k. Options above it carry too much opportunity cost.

An option must clear both to stay eligible, and the highest EV among eligible options wins. If none clears both, the policy falls back to EV. EV isn't suddenly right at that point; the guardrails are saying none of the options is safe, so you pick the least bad.

The model doesn't make the decision. It maps the team's risk preferences, written as thresholds, onto the options.

## What the published run shows

In the default mid-range pressure scenario:

| Option | Result |
|---|---|
| Stabilize Core | Fails the downside floor (P05 -€361k vs a -€300k floor) |
| Feature Extension | Fails the downside floor by more (P05 -€421k) |
| Do Nothing | Passes the floor, but mean regret is €609k vs a €450k cap |
| New Capability | Fails both, badly |

The policy falls back to EV. Stabilize Core leads at €373k, ahead of Feature Extension at €197k. That is a different conversation with leadership than "Stabilize Core wins", and the model's job is to show it plainly.

## The frontier: what would change the call?

This is the most useful output for a real review. The frontier reruns the full model across a grid of thresholds and records the first change that flips the recommendation.

- Downside floor: anywhere from -€350k to -€250k leaves the recommendation unchanged. Stabilize Core still wins on EV with a tighter floor.
- Regret cap: must loosen to about €609k before the call flips. At that point Do Nothing becomes eligible (it already passes the floor) and beats Stabilize Core on EV. If your real regret tolerance is nearer €600k than €450k, the answer is different.
- EV tolerance: doesn't bind. The EV gaps are too large for the tolerance band to change anything.

In a review, bring this table, not the recommendation. Ask: "Our regret cap is €450k. If we'd accept €600k of opportunity cost to keep the legacy option open, would you revisit the call?" That question moves the discussion. "The model says Stabilize Core" doesn't.

Separately, Feature Extension becomes eligible on the downside guardrail once the floor relaxes to -€421k. If the business's real downside tolerance is €420k instead of €300k (say, because the investment can be staged), Feature Extension is back in. That is a scope discussion, and the frontier makes it visible.

## What the model can't tell you

The correlations are elicited, not fitted. The Gaussian copula uses rank correlations set by judgment: 0.55 between baseline failure rate and failure cost, 0.60 between failure rate and churn, 0.40 between extension uptake and extension value, 0.45 between regression probability and severity. The dependency frontier in the robustness section shows how much each one matters.

The options are cleaner than real ones. Stabilize Core and Feature Extension are modelled as mutually exclusive and fully separable. A real platform decision might allow partial investment in both, staged gates, or options that unlock later options. Four clean options keep the decision readable.

Drift cost is one uncertain number. Real do-nothing drift isn't a smooth €50k a year. It is a set of discrete pain points, incident risks and opportunity costs that compound differently across teams. The model collapses all of it into `do_nothing_drift_cost_eur`, which is why that parameter drives Do Nothing almost entirely in the driver analysis.

There is no real company behind this. Parameters come from public benchmarks and domain judgment. The point is the decision pattern, not the numbers.

## Using this pattern in a real review

1. Bring the frontier, not the recommendation. A leadership team that can't agree on Stabilize Core can often agree on whether their real downside tolerance is -€300k or -€420k. Once that's settled, the choice follows. The recommendation is an output of their preferences.
2. Name the fallback. When no option clears the guardrails, say so in the review. It means the team is outside safe bounds and the decision carries more downside than the policy was built for.
3. Use the stress tests to pick what to measure next. Here `do_nothing_drift_cost_eur` drives Do Nothing almost entirely (rank correlation about 1.0). If there's any way to get better telemetry on internal drift costs before deciding, it's worth it. The inputs the model is most sensitive to are the ones to measure first.
