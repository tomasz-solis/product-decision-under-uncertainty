# Public data

Raw public source files. One is checked in: the HM Land Registry completion benchmark, a proxy for `baseline_failure_rate`.

## What goes here

- Raw CSV, parquet or JSON files from public sources.
- A matching entry in [sources.yaml](sources.yaml).
- Enough metadata to repeat the download or manual extract.

Each dataset needs:

- The source URL or publication name.
- The extraction date.
- A license or usage note.
- A short note on which assumption it informs.
- An `expected_schema` entry in [sources.yaml](sources.yaml).

## After adding data

Run [../../scripts/profile_public_evidence.py](../../scripts/profile_public_evidence.py), then [../../scripts/build_parameter_candidates.py](../../scripts/build_parameter_candidates.py). They check the manifest against the files, profile the raw data and write [../../artifacts/evidence/public_data_profile.md](../../artifacts/evidence/public_data_profile.md) and [../../artifacts/evidence/parameter_candidates.md](../../artifacts/evidence/parameter_candidates.md).
