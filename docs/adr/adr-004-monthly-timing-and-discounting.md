# ADR-004: Monthly timing grid with launch delay, ramp and discounting

## Decision

Model benefits and costs on a monthly grid over the horizon, not with one discount factor on a full-horizon total. Each option has a launch delay, a linear benefit ramp and a cost-overrun multiplier. Per sampled world, the monthly active flag, ramp weight and discount weight combine into discounted benefit-years, active years and remaining drift years.

## Why

The options deliver value at different speeds. A full-horizon shortcut would give a slow, late option the same discounted benefit as a fast one. Delayed options should earn less present value, and drift should keep costing money while the work is in flight.

The monthly grid handles three effects:

- Launch delay pushes back the first euro of benefit, so later options earn fewer discounted benefit-years.
- The benefit ramp phases value in linearly from launch to full effect.
- Remaining drift keeps costing money until an option delivers, so each intervention is charged correctly against the do-nothing baseline.

The cost-overrun multiplier applies to the upfront cost in the right relation to benefit timing, so a cost blowout and a slow ramp compound the way they would in practice.

## Limits

- The ramp is linear. Real adoption and reliability curves are often S-shaped; linear is a simpler, readable choice.
- Timing parameters (delay, ramp length) are elicited triangular ranges, not fitted to delivery data.
- Monthly is a choice of grain. Weekly would change nothing material at this horizon and would cost clarity.

## Alternatives considered

| Alternative | Verdict |
|---|---|
| One full-horizon discount factor | Rejected: erases the delivery-speed differences between options |
| Continuous-time discounting | Rejected: unnecessary precision. Monthly is accurate enough at 24 months and much easier to read. |

## References

- `simulator/simulation.py`: `_option_timing_summary`, `_monthly_timing_profiles`, `_discount_weights`, `_full_horizon_discounted_years`
- `simulator/formulas.md`: the equations
- `tests/test_simulation_properties.py`: discount-rate monotonicity test
- `METHODS.md` ("Monthly discounting grid with launch delay and ramp")
