# Model spec

The plain-language companion to [formulas.md](formulas.md).

## Structure

- The simulator samples one joint world of uncertain parameters.
- Each world is evaluated under four mutually exclusive options.
- Cashflows run on a monthly grid, discounted over a fixed 24-month horizon.

## Options

| Option | How it earns and costs |
|---|---|
| `Do Nothing` | Pays the drift cost for the whole horizon. |
| `Stabilize Core` | Launch delay, rollout ramp and cost-overrun risk, then recovered value plus avoided failure and churn costs. |
| `Feature Extension` | Launch delay, adoption ramp and cost-overrun risk, then reliability gains for adopters only plus new extension value, while legacy drift continues. |
| `New Capability` | The longest delivery path in the base case, then uplift on successful volume, while legacy drift continues. |

## Robustness views

- Summary and regret metrics describe the sampled worlds.
- Sensitivity is per-option Spearman rank association.
- The selected-vs-runner-up payoff diagnostic is descriptive. It shows which parameters move with the payoff gap.
- The full-option policy frontier is separate. It reruns the policy across all options and records the first threshold change that flips the recommendation.
- The runner-up threshold table is context only. It shows when the current runner-up clears its own blocking threshold, which is not the same as the first full policy switch.
