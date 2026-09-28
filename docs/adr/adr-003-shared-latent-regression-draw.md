# ADR-003: Shared latent draw for regression events

## Decision

Generate one vector of uniform draws before evaluating any option. Every option reuses it to decide whether a release regression happens in each sampled world, by comparing the shared draw with that option's event probability (after its option multiplier).

## Why

Options are compared world by world. Regret, win rate and the payoff gap all depend on per-world differences between options. If each option drew its own regression outcome, two options in the same world could diverge purely from unrelated random luck, adding noise to exactly the comparisons the decision depends on.

With a shared draw, options in the same world face the regression together (given their own multiplier). Differences between options then come from their economics, not the sampler. The draw comes from a dedicated child of the run's `SeedSequence`, so it is reproducible and independent of the parameter draws.

## Limits

- The shared draw creates a common shock across options. That is intended for a like-for-like comparison, but the model can't represent one option's regression being truly independent of another's.
- The multiplier applies to the same draw, so an option with a higher multiplier always sees every event a lower-multiplier option sees in the same world, plus more. This is a modelling choice, not a measured property.

## Alternatives considered

| Alternative | Verdict |
|---|---|
| Independent draws per option | Rejected: adds random noise to the comparison without adding realism |
| Deterministic expected cost (`p * severity`) | Rejected: removes the tail of bad-luck worlds the guardrails exist to catch. A property test checks the Bernoulli sampling converges to `p * severity` on average. |

## References

- `simulator/simulation.py`: `shared_risk_draws` in `_run_simulation_from_config`, used in `_sample_regression_cost`
- `tests/test_simulation_properties.py`: the convergence test
- `METHODS.md` ("Shared latent draw for regression events")
