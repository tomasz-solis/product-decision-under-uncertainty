# ADR-001: Gaussian copula for parameter dependencies

## Decision

Model dependency between uncertain parameters with a Gaussian copula and a Spearman-to-Pearson conversion. The alternatives were assuming full independence or forcing one joint parametric distribution.

## Why

Full independence is the weaker assumption. In worse reliability worlds, failure rate, failure cost and failure-linked churn tend to move together. Ignoring that makes the downside look cleaner than it is.

One joint parametric distribution would need more tail detail than this case can support. It is harder to elicit from experts and harder to defend without comparable historical data.

The copula keeps each marginal in its natural form (`tri`, `uniform`, `lognormal` or `constant`) and adds a small dependency map a reviewer can read straight from the config.

## Limits

Failure rate is correlated with cost per failure and with trust lost per failure. The correlation between those two is left at zero. That is an assumption, not a result: if both follow the failure rate, they would be expected to correlate at about 0.33. Setting it to 0.33 did not change the published pick.

The Gaussian copula has symmetric tails, so it can understate joint extreme moves compared with heavier-tailed options such as a t-copula. That is acceptable here: the goal is a transparent case study, not a production risk engine.

## Alternatives considered

| Alternative | Verdict |
|---|---|
| Full independence | Rejected: understates correlated downside |
| Empirical bootstrap | Rejected: no comparable joint historical dataset for these parameters |
| t-copula | Deferred: the extra tail realism isn't matched by equally defensible inputs |

## References

- `simulator/config.yaml`: the dependency map
- `simulator/simulation.py`: `_sample_dependent_uniforms()`
- `simulator/assumption_registry.yaml`: the documented assumptions
