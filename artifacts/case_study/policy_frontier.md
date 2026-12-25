- The full-option frontier reruns the whole policy and records the first threshold change that flips the recommendation.

| Threshold | Current value | Raw switching value | Display switching value | First switching option | Switch type | Direction | Interpretation |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Downside floor | -€300,000 | not observed | not observed | not observed | no switch observed | not observed | No value in the tested range changes the selected option. |
| Regret cap | €750,000 | 1,417,442.6 | €1,417,442.6 | Do Nothing | exact match | more permissive | Full-option sweep: Stabilize Core switches to Do Nothing when the regret cap moves up to 1,417,442.65 EUR. |
| EV tolerance | €100,000 | not observed | not observed | not observed | no switch observed | not observed | No value in the tested range changes the selected option. |
- Context only: this table follows the main comparison option (the policy runner-up or the best excluded alternative).

| Threshold | Current value | Comparison threshold | Status | Interpretation |
| --- | --- | --- | --- | --- |
| Downside floor | -€300,000 | -€420,803.7 | runner-up threshold reached | Feature Extension becomes eligible on downside once the floor is relaxed to -420,803.72 EUR. |
| Regret cap | €750,000 | €1,045,854.4 | runner-up threshold reached | Feature Extension becomes eligible on regret once the cap rises to 1,045,854.44 EUR. |
| EV tolerance | €100,000 | not needed | not binding | EV tolerance doesn't bind until both options are eligible. |

| Threshold | Tested range | Selection switched? | Switching option(s) |
| --- | --- | --- | --- |
| EV tolerance | €75,000 to €125,000 | no | none |
| Regret cap | €700,000 to €1,450,000 | yes | Do Nothing |
| Downside floor | -€350,000 to -€250,000 | no | none |