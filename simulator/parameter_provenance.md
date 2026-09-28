# Parameter provenance

How the repo tracks where each assumption comes from.

## Files

- Parameter registry: [parameter_registry.yaml](parameter_registry.yaml)
- Other assumptions: [assumption_registry.yaml](assumption_registry.yaml)
- Generated manifest: [../artifacts/case_study/assumption_manifest.json](../artifacts/case_study/assumption_manifest.json)

## Checks

- Distribution types and values must match [config.yaml](config.yaml).
- Policy thresholds, analysis thresholds, dependency targets and scenario overrides are tracked too.
- Dates must be valid ISO dates.
- `source_type` must come from the allowed list below.
- An empty rationale fails validation.

## Source types

| `source_type` | Meaning |
|---|---|
| `illustrative_benchmark` | A synthetic anchor chosen to be plausible for the domain |
| `elicited_range` | A range set as if from structured analyst or stakeholder judgment |
| `elicited_relationship` | A stated dependency between assumptions within one sampled world |
| `synthetic_case_assumption` | A modelling choice that keeps the case coherent |
| `portfolio_governance_assumption` | A threshold or framing choice for how the decision is judged |
| `placeholder_for_real_telemetry` | A slot expected to move to observed product data later |

## Example

Take `stabilize_core_launch_delay_months`.

1. The business question isn't "what is the perfect delivery date?" It is "what range of launch timing should this option face in a two-year plan?"
2. The range in [parameter_registry.yaml](parameter_registry.yaml) is `3 / 5 / 8` months.
3. [config.yaml](config.yaml) uses that same range, and validation fails if the two drift apart.
4. When a real benchmark arrives, it goes into [../data/public/README.md](../data/public/README.md), through [../scripts/profile_public_evidence.py](../scripts/profile_public_evidence.py), gets mapped in [calibration_contract.yaml](calibration_contract.yaml), and produces [../artifacts/evidence/public_data_profile.md](../artifacts/evidence/public_data_profile.md) and [../artifacts/evidence/parameter_candidates.md](../artifacts/evidence/parameter_candidates.md).

The path from raw file to candidate parameter is explicit. What's missing is a real, like-for-like public dataset to run through it.
