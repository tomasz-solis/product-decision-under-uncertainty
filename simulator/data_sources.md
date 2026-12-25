# Evidence workflow

The published case runs without a like-for-like calibration dataset. This file describes what happens when real data arrives.

## In place now

- Structured assumption registries.
- Validation that the registries match the config.
- Generated artifacts that export the combined assumption manifest.
- One public proxy benchmark for `baseline_failure_rate`.

## From raw data to assumption

1. Add raw source files under [../data/public/README.md](../data/public/README.md).
2. Register each file in [../data/public/sources.yaml](../data/public/sources.yaml) with its source, license, grain, expected schema and target assumptions. [../data/public/sources.template.yaml](../data/public/sources.template.yaml) shows the shape.
3. Run [../scripts/profile_public_evidence.py](../scripts/profile_public_evidence.py). It validates the manifest and schema and profiles missing values, duplicates, types, date ranges and numeric summaries into [../artifacts/evidence/public_data_profile.md](../artifacts/evidence/public_data_profile.md).
4. Map the profiled source to calibration targets in [calibration_contract.yaml](calibration_contract.yaml).
5. Run [../scripts/build_parameter_candidates.py](../scripts/build_parameter_candidates.py) to write candidate values to [../artifacts/evidence/parameter_candidates.json](../artifacts/evidence/parameter_candidates.json) and [../artifacts/evidence/parameter_candidates.md](../artifacts/evidence/parameter_candidates.md).
6. Once a real source is linked, use its manifest id as the `evidence_ids` value in the registries.

## Still missing

The proxy benchmark is not a like-for-like calibration source. The range for `baseline_failure_rate` was set by hand to roughly follow it. No other range in the published case comes from data.
