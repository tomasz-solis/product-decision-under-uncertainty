# The decision, walked through

This file is about the decision itself: why it was hard, what the model said and how you would use the output in a real review. For the method, read [METHODOLOGY.md](METHODOLOGY.md). For the code, start with [simulator/simulation.py](simulator/simulation.py).

## The short version

In the published run, no option clears both guardrails. The policy falls back to expected value and picks Stabilize Core (EV €373k, ahead of Feature Extension at €197k). It misses the downside floor by €61k.

The call is not close on the team's limits: it only flips if the regret cap almost doubles, from €750k to €1,417k. It is close on one assumption. If extension uptake were 33%, not the assumed 30%, and every other input kept its range, the pick would become Feature Extension. Check that before funding anything. Checking has a price too, see [Using this pattern in a real review](#using-this-pattern-in-a-real-review).

## The situation

A checkout platform is under reliability pressure. The legacy flow fails on somewhere between 4% and 15% of volume. The range is wide because the team has no clean telemetry yet. Stopping all other work to stabilise isn't obviously right either, because the business also needs new capability and adoption growth.

Four options, and only one can be funded for the next 24 months:

1. Do Nothing: absorb the drift and keep the current path.
2. Stabilize Core: refactor the legacy checkout flow and remove the failure exposure.
3. Feature Extension: add an optional express path that helps the orders that go through it but leaves the legacy drift in place.
4. New Capability: build a fraud-prevention layer that adds upside on successful volume while the legacy drift continues.

A standard business case would estimate each payoff, pick the highest and show base, upside and downside scenarios. That hides the risk here.

## Why expected value alone is the wrong objective

Feature Extension has the highest expected value in some plausible worlds. With growth-friendly conditions and high uptake, it leads by a clear margin, so "pick the highest EV" would often choose it.

But expected value weighs a -€420k tail and a +€100k gain the same way, as long as the mean works out. That only suits a truly risk-neutral decision maker. A P05 of -€420k on a 24-month investment is a real outcome a leadership team has to explain.

The model encodes this as two guardrails:

- Downside floor: the P05 outcome (the cutoff for the worst 5% of sampled worlds) must stay above -€300k. Options below it are too likely to destroy value.
- Regret cap: P95 regret must stay below €750k. Regret is how far behind the best option the choice ends up in one sampled world, and P95 regret is the gap that 95% of worlds stay under. Options above the cap leave too much on the table when they are wrong.

The cap reads the tail on purpose. Average regret is expected value restated: every option's EV plus its mean regret gives the same number, so a cap on the average would only repeat the EV ranking.

An option must clear both to stay eligible, and the highest EV among eligible options wins. If none clears both, the policy falls back to EV. EV isn't suddenly right at that point. The guardrails are saying that no option fits the team's limits, so the team has to change the scope or accept a miss and say so.

The fallback has a side effect. A small change in one input can make a single option clear both guardrails, and the pick then jumps to it even if its expected value is lower. Every assumption switch below says whether that is what happened.

The model doesn't make the decision. It maps the team's risk preferences, written as thresholds, onto the options.

## What the published run shows

In the default mid-range pressure scenario:

| Option | Result |
|---|---|
| Stabilize Core | Fails the downside floor (P05 -€361k vs a -€300k floor). Passes the regret cap (P95 regret €614k) |
| Feature Extension | Fails both: P05 -€421k, P95 regret €1,046k vs a €750k cap |
| Do Nothing | Passes the floor, but P95 regret is €1,417k vs a €750k cap |
| New Capability | Fails both, badly |

The policy falls back to EV. Stabilize Core leads at €373k, ahead of Feature Extension at €197k. That is a different conversation with leadership than "Stabilize Core wins", and the model's job is to show it plainly.

## What would change the call: the assumptions

Each uncertain input is held at one value at a time, across its own range, and the policy is applied again. That answers "what would the pick be if this input were X and every other input kept its range?" Five inputs can change the pick, nearest first:

| If | Typical | The pick becomes | Why |
|---|---|---|---|
| Extension uptake is 33% or more | 30% | Feature Extension | The only option that clears both guardrails |
| Stabilize Core removes 52% of failures or less | 60% | Feature Extension | Highest expected value |
| The checkout failure rate is 7.2% to 7.6% | 10.0% | Feature Extension | Highest expected value |
| An express order is worth €6.20 or more | €4.00 | Feature Extension | Highest expected value |
| Stabilize Core takes 7.3 months or more to launch | 5.0 months | Feature Extension | Highest expected value |

The first row needs care. At 33% uptake, Stabilize Core still has the higher expected value. Feature Extension wins because fixing its uptake at 33% removes most of its bad outcomes, so it clears both limits. That is still a reason to test uptake first. It is the nearest to changing the answer, and the input worth most to learn. The 33% also assumes uptake is known exactly, so it is not the reading at which a pilot should change the pick. A pilot of 400 orders that typically lands within 5 points of the full launch needs a reading of about 36%.

At a failure rate of 7.2% or less, the pick changes once more, to Do Nothing. It is then the only option that clears both guardrails. Feature Extension still has the higher expected value, but its bad case is below the floor.

The horizon matters too. Over 1 year the pick is Do Nothing. Over 3 years, Stabilize Core clears both guardrails. The published case counts nothing after month 24, and that works against the refactor.

## What would change the call: the limits

The frontier tests every threshold value that could matter, reruns the policy on the same simulated worlds and records the first change that flips the recommendation.

- Downside floor: no value changes the pick. The floor decides whether Stabilize Core is inside the team's limits, not which option leads.
- Regret cap: must loosen to about €1,417k before the call flips. At that point Do Nothing becomes eligible (it already passes the floor). It is then the only option that clears both guardrails, so the policy picks it, even though its EV is -€105k against €373k for Stabilize Core. That is a side effect of the fallback: as soon as one option qualifies, the floor applies again. It is not a reason to do nothing. The cap would have to almost double, so the call is not close on this threshold.
- EV tolerance: doesn't bind. It only matters once two options are eligible, and here none is.

In a review, ask: "Stabilize Core clears the regret cap and misses our downside floor by €61k. Is -€300k a hard line, or would we accept -€361k to back the option with the highest expected value?"

- If it is a hard line, don't approve Stabilize Core as scoped. Stage it, or shrink the first commitment, until the bad case fits. No other option clears both limits either.
- If -€361k is acceptable this time, keep the floor and record a one-off exception, with an owner and a reason. If exceptions pile up, review the floor before the next decision, not in the middle of this one. A floor that moves on request teaches teams to ask.

Separately, Feature Extension needs both guardrails to move before it is eligible: the floor to -€421k and the regret cap to €1,046k. It is further from the policy than its expected value suggests. If the investment can be staged so the downside shrinks, that is a scope discussion, and the frontier makes it visible.

## Does the pick depend on the rule?

The same sampled worlds are scored under five other rules. Highest expected value and lowest P95 regret both pick Stabilize Core. In the published run and in both other scenarios, the guardrail policy picks the same option as highest expected value, and in two of the three that option misses the floor. The guardrails have not changed a pick here. They show when the pick is outside the team's limits.

The other three rules read each option's bad outcomes, and there the starting point matters. Counting changes from today, Do Nothing has the best bad case, because staying put changes little. A cautious rule then moves to it: once the worst 5% of worlds gets a weight of 0.60, or once risk tolerance falls below €162k.

That comparison leaves out what the checkout already loses to failures. Do Nothing keeps those losses and Stabilize Core removes part of them. Count them and Stabilize Core has the better bad case, -€4.4M against -€5.6M, and it stays the pick under all five rules at every setting tested.

So being cautious is not a reason to do nothing here. It is a reason only if the budget for the investment is what the team is protecting, not the total money at risk.

## What the model can't tell you

The correlations are elicited, not fitted. The Gaussian copula uses rank correlations set by judgment: 0.55 between baseline failure rate and failure cost, 0.60 between failure rate and churn, 0.40 between extension uptake and extension value, 0.45 between regression probability and severity. No tested correlation, from 0 to 0.8, changed the pick.

The options are cleaner than real ones. Stabilize Core and Feature Extension are modelled as mutually exclusive and fully separable. A real platform decision might allow partial investment in both, staged gates, or options that unlock later options. Four clean options keep the decision readable.

Drift cost is one uncertain number. Real do-nothing drift isn't a smooth €50k a year. It is a set of discrete pain points, incident risks and opportunity costs that compound differently across teams. The model collapses all of it into `do_nothing_drift_cost_eur`, which is why that parameter drives Do Nothing almost entirely in the driver analysis.

There is no real company behind this. The range for the checkout failure rate roughly follows one public proxy, a government search service. Every other input is set by judgment. The point is the decision pattern, not the numbers.

## Using this pattern in a real review

1. Bring what would change the call, not the recommendation. Leaders who can't agree on Stabilize Core can still agree on whether -€300k is a hard line. The recommendation is an output of their preferences.
2. Name the fallback. When no option clears the guardrails, say so in the review. The decision then carries more downside than the policy was built for.
3. Use the value of information to pick what to measure next. It is measured against the option with the highest expected value, which here is also the pick. Resolving `extension_uptake` before deciding is worth up to €72k, more than half of the €131k you could gain from resolving everything. `do_nothing_drift_cost_eur` drives Do Nothing almost entirely (rank correlation about 1.0), yet resolving it is worth €0, because knowing it would not change which option has the highest expected value. Sensitivity shows what moves one option's payoff. Value of information shows what could change which option has the highest expected value. Measure that first. The €72k is a ceiling for a team that picks on expected value. A pilot of 400 orders that typically lands within 5 points of the full launch is worth about €50k under the guardrail policy, before the cost of running it (see [simulator/pilot.py](simulator/pilot.py)). Waiting has a price too. If all work stops for the pilot and nothing counts after month 24, each week costs about €20k, so the pilot stops paying after a little over two weeks. Starting Stabilize Core at once and piloting beside it is worth about €16k, even if a switch writes off what was spent by then. The reading needed to switch rises from 36% to 41%, because switching now costs money. [One decision, all the way round](https://tomasz-solis.github.io/product-decision-lab/one-decision.html) works this through.
