# Economic terms

What each money term in the model covers, so the value stack can be challenged without guessing.

| Term | What it covers | What it doesn't cover |
|---|---|---|
| `value_per_success_eur` | Value created when one unit succeeds. The base pool that can be recovered, retained or uplifted. | |
| `cost_per_failure_eur` | Direct cost of one failed unit: support, retries, manual recovery. | |
| `failure_to_churn_rel` | Customer-side value lost because of the failure: trust damage, delayed conversion, lost retention on the affected unit. | Engineering time, on-call load, ongoing platform drag. |
| `do_nothing_drift_cost_eur` | Ongoing internal drag from keeping the legacy path: firefighting, coordination overhead, workarounds, even when no specific unit fails. | Customer-side revenue loss, so it doesn't double count `failure_to_churn_rel`. |
| `extension_value_per_uptake_eur` | Extra value on each order that goes through the express path. Convenience value, not recovered reliability. | |
| `new_capability_uplift` | Relative uplift on successful volume from the new capability. Upside after a success, not failure avoided. | |

## Example

When one checkout fails:

- `cost_per_failure_eur` is the direct cost of recovering it.
- `failure_to_churn_rel * value_per_success_eur` is the customer-side loss if the failure damages that user's trust.
- `do_nothing_drift_cost_eur` plays no part in that single event. It is the background cost of living with an unstable platform over time.

The simulator and the formulas use this split everywhere.
