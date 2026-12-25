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