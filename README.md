# Product Decision Under Uncertainty

[![CI](https://github.com/tomasz-solis/product-decision-under-uncertainty/actions/workflows/ci.yml/badge.svg)](https://github.com/tomasz-solis/product-decision-under-uncertainty/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

Decision analysis for one irreversible platform investment. It shows which option to pick and what would have to change for the answer to flip.

In the published run the recommendation is `Stabilize Core`. No option clears both guardrails, so the policy falls back to expected value, where `Stabilize Core` leads. It misses the investment-loss floor by €61k. The nearest thing that would change the pick is an assumption: if extension uptake were 33%, not 30%, and every other input kept its range, the pick would become `Feature Extension`, because it alone would clear both guardrails. `Stabilize Core` would still have the higher expected value. [NARRATIVE.md](NARRATIVE.md) walks through it.

**[Live demo](https://beforeyouship.streamlit.app/)**: move the guardrail thresholds in the sidebar and watch the recommendation and what would change it update. Nothing to install. If the app is asleep, it may take a moment to wake.

To use your own numbers, download the config template from the sidebar. Set your own costs, volumes, rates, correlations, scenarios and guardrails, then upload it. The app validates the file and runs your case. A button under the recommendation downloads a one-page decision brief (HTML). The Reference tab has the same brief in Markdown, plus CSV downloads.

## What's in it

- A Monte Carlo simulator with explicit costs, event-based release risk, correlated inputs and monthly cashflows.
- A decision policy that picks the option from expected value, downside and regret.
- Generated JSON and markdown artifacts for the published case: guardrail eligibility, the assumption values and limits that would change the pick, a comparison with five other decision rules, stability checks and a separate robustness report.
- A Streamlit app for exploring reruns of the same model.

## Scope

This is a method demonstration, not a calibrated model. There is no company data here, and no attempt to back-solve parameters from public data. The one public dataset (HM Land Registry completion rates) is a deliberate cross-domain proxy for `baseline_failure_rate`, not a like-for-like calibration source.

What it shows is the full path from assumption to recommendation: tracked assumptions, a joint sampler with a Gaussian copula, a guardrail policy, a policy frontier, reporting that keeps descriptive and policy-defining results apart, and a calibration contract ready for real evidence.

Where to start:

| If you want | Read |
|---|---|
| The decision story | [NARRATIVE.md](NARRATIVE.md) |
| To adapt the method | [METHODOLOGY.md](METHODOLOGY.md) |
| The statistical techniques | [METHODS.md](METHODS.md) |

Assumptions are tracked in [simulator/parameter_provenance.md](simulator/parameter_provenance.md), [simulator/parameter_registry.yaml](simulator/parameter_registry.yaml) and [simulator/assumption_registry.yaml](simulator/assumption_registry.yaml).

## When to use this pattern

A standard business case gives one payoff number per option, or three (base, upside, downside) if the author is careful. That treats the decision maker as indifferent to risk.

Use this pattern when:

- Tail risk differs between options: a lognormal cost of release regressions, a downside floor someone actually cares about, or regret that grows faster for some options.
- The options are mutually exclusive, so opportunity cost has to be in the analysis.
- You need to say what would change the call. Point estimates can't answer "how wrong would we have to be for the recommendation to flip?" The assumption switches and the policy frontier can.
- The assumptions are elicited, not measured. Tracking where each one came from stands in for calibration, and a reviewer can challenge one assumption instead of the whole model.

Stick with a standard DCF business case when you have historical outcomes to regress on, the options are independent and can be revisited later, or stakeholders will reject Monte Carlo as too academic. Sometimes two sentences and a discount rate are the right tool.

## Module map

```mermaid
graph TD
    app["app.py · ui/\n(Streamlit UI)"]
    config["simulator/config\n(load · validate · scenarios)"]
    sim["simulator/simulation\n(Monte Carlo · options)"]
    analytics["simulator/analytics\n(summarize · sensitivity · drivers)"]
    policy["simulator/policy\n(guardrails · frontier · recommendation)"]
    rules["simulator/decision_rules\n(pick under other decision rules)"]
    switches["simulator/assumption_switches\n(input values that change the pick)"]
    provenance["simulator/provenance\n(registries · manifest)"]
    reporting["simulator/reporting\n(artifact generation)"]
    robustness["simulator/robustness\n(convergence · stress tests)"]

    app --> config
    app --> sim
    app --> analytics
    app --> policy
    app --> rules
    app --> switches
    app --> provenance
    app --> reporting
    sim --> config
    analytics --> sim
    policy --> analytics
    reporting --> analytics
    reporting --> policy
    reporting --> rules
    rules --> policy
    reporting --> switches
    switches --> policy
    switches --> sim
    robustness --> analytics
    robustness --> policy
```

## Install and run

The repo uses `uv`.

```bash
uv sync --extra dev
uv run streamlit run app.py                                  # the app (or: make app)
uv run python scripts/generate_case_study_artifacts.py       # published artifacts (or: make artifacts)
uv run pytest -q                                             # tests
uv run --extra dev ruff check .
uv run --extra dev mypy app.py ui simulator tests
```

If you activated a virtual environment by hand and it isn't this project's `.venv`, `uv` warns about the mismatch. Either run `source .venv/bin/activate`, or add `--active`:

```bash
uv run --active python scripts/generate_case_study_artifacts.py
```

## Documents

| Document | What it covers |
|---|---|
| [NARRATIVE.md](NARRATIVE.md) | The decision story. Start here. |
| [METHODS.md](METHODS.md) | The statistical techniques |
| [CASE_STUDY.md](CASE_STUDY.md) | Full published results |
| [EXECUTIVE_SUMMARY.md](EXECUTIVE_SUMMARY.md) | The short version |
| [METHODOLOGY.md](METHODOLOGY.md) | How to adapt the method |
| [simulator/model_spec.md](simulator/model_spec.md) | Model spec |
| [simulator/formulas.md](simulator/formulas.md) | Formulas |
| [simulator/economic_terms.md](simulator/economic_terms.md) | Economic terms |
| [docs/adr](docs/adr) | Architecture decisions |
| [CHANGELOG.md](CHANGELOG.md) | Changes |
| [artifacts/case_study](artifacts/case_study) | Generated artifacts |

## Evidence workflow

How real evidence would enter the model. Nothing is wired to production data. One public proxy dataset is checked in to exercise the pipeline for `baseline_failure_rate`.

- Evidence note: [simulator/data_sources.md](simulator/data_sources.md)
- Public data folder: [data/public/README.md](data/public/README.md)
- Source manifest: [data/public/sources.yaml](data/public/sources.yaml) and its [template](data/public/sources.template.yaml)
- Scripts: [scripts/profile_public_evidence.py](scripts/profile_public_evidence.py) (profiling) and [scripts/build_parameter_candidates.py](scripts/build_parameter_candidates.py) (candidates)
- Calibration contract: [simulator/calibration_contract.yaml](simulator/calibration_contract.yaml)
- Derived evidence folder: [artifacts/evidence/README.md](artifacts/evidence/README.md)
- Evidence profile: [artifacts/evidence/public_data_profile.json](artifacts/evidence/public_data_profile.json) and [artifacts/evidence/public_data_profile.md](artifacts/evidence/public_data_profile.md)
- Parameter candidates: [artifacts/evidence/parameter_candidates.json](artifacts/evidence/parameter_candidates.json) and [artifacts/evidence/parameter_candidates.md](artifacts/evidence/parameter_candidates.md)

## Related work

[public-signals-mislead](https://github.com/tomasz-solis/public-signals-mislead) looks at when public signals (Google Trends, Reddit sentiment) diverge from business outcomes. It is the earlier, descriptive half of this pair. This repo is the prescriptive half.

## Part of the Product Decision Lab

One of three headline projects in my [Product Decision Lab](https://github.com/tomasz-solis/product-decision-lab): tools for product teams deciding with incomplete evidence.

Tomasz Solis · [LinkedIn](https://www.linkedin.com/in/tomaszsolis) · [GitHub](https://github.com/tomasz-solis)
