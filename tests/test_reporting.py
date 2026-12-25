"""Tests for reporting helpers and generated markdown fragments."""

from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import cast

import pandas as pd
import pytest

from simulator.output_utils import material_driver_rows
from simulator.policy import PolicyFrontierRow
from simulator.report_markdown import CaseStudyArtifacts
from simulator.reporting import (
    _published_driver_analysis_rows,
    _stable_plotly_figure,
    build_case_study_artifacts,
    build_decision_rules_markdown,
    build_payoff_delta_markdown,
    build_policy_frontier_markdown,
    build_recommendation_markdown,
    build_sensitivity_markdown,
    build_stability_markdown,
    build_value_of_information_markdown,
    write_case_study_artifacts,
)
from simulator.visualizations import create_ranked_payoff_profile

CONFIG_PATH = "simulator/config.yaml"


@pytest.fixture(scope="module")
def artifacts() -> CaseStudyArtifacts:
    """One small bundle for the rendering tests. Copy it before changing it."""

    return build_case_study_artifacts(CONFIG_PATH, n_worlds=1500, seed=42)


def test_write_case_study_artifacts_emits_traceable_outputs(
    tmp_path: Path, artifacts: CaseStudyArtifacts
) -> None:
    """Artifact generation should write the expected JSON, CSV, and markdown files."""

    write_case_study_artifacts(artifacts, tmp_path)

    expected_files = {
        "summary.json",
        "diagnostics.json",
        "scenario_results.json",
        "sensitivity.json",
        "driver_analysis.json",
        "parameter_registry.json",
        "parameter_registry.csv",
        "policy_eligibility.json",
        "assumption_manifest.json",
        "recommendation.json",
        "payoff_delta_diagnostic.json",
        "policy_frontier.json",
        "policy_frontier_grid.json",
        "stability_runs.json",
        "stability_summary.json",
        "evidence_summary.json",
        "robustness.json",
        "metadata.json",
        "decision_summary.html",
        "recommendation.md",
        "summary_table.md",
        "diagnostics_table.md",
        "policy_eligibility.md",
        "scenario_table.md",
        "payoff_delta_diagnostic.md",
        "policy_frontier.md",
        "stability.md",
        "sensitivity_table.md",
        "robustness.md",
        "value_of_information.json",
        "value_of_information.md",
        "decision_rules.json",
        "decision_rules.md",
        "assumption_switches.json",
        "assumption_switches.md",
    }

    assert expected_files.issubset({path.name for path in tmp_path.iterdir()})


def test_write_case_study_artifacts_keeps_decision_summary_html_stable(
    tmp_path: Path, artifacts: CaseStudyArtifacts
) -> None:
    """The Plotly HTML export should keep a fixed DOM id and stable repeated output."""

    write_case_study_artifacts(artifacts, tmp_path)
    first_html = (tmp_path / "decision_summary.html").read_text(encoding="utf-8")

    write_case_study_artifacts(artifacts, tmp_path)
    second_html = (tmp_path / "decision_summary.html").read_text(encoding="utf-8")

    assert first_html == second_html
    assert 'id="decision-summary-chart"' in first_html
    assert 'document.getElementById("decision-summary-chart")' in first_html


def test_stable_plotly_figure_rounds_numeric_payloads() -> None:
    """The deterministic Plotly export helper should round chart values to six decimals."""

    summary = pd.DataFrame(
        [
            {
                "option": "stabilize_core",
                "mean_value_eur": 1.123456789,
                "median_value_eur": 2.987654321,
                "p05_value_eur": 3.123456789,
                "p95_value_eur": 4.987654321,
            }
        ]
    )

    stable_figure = _stable_plotly_figure(create_ranked_payoff_profile(summary))
    traces = stable_figure.to_plotly_json()["data"]

    assert traces[0]["x"][:2] == [3.123457, 4.987654]
    assert traces[1]["x"] == [1.123457]
    assert traces[2]["x"] == [2.987654]


def test_sensitivity_markdown_suppresses_noise_for_do_nothing(
    artifacts: CaseStudyArtifacts,
) -> None:
    """The published sensitivity fragment should not pretend that noise is insight."""

    markdown = build_sensitivity_markdown(artifacts)
    do_nothing_section = _section_for_option(markdown, "Do Nothing")

    assert "do_nothing_drift_cost_eur" in do_nothing_section
    assert "Partial rank corr" in do_nothing_section
    assert "baseline_failure_rate" not in do_nothing_section
    assert "stabilize_core_upfront_cost_eur" not in do_nothing_section


def test_material_driver_rows_drop_intervals_that_cross_zero() -> None:
    """Borderline driver rows should not survive when the interval still includes zero."""

    driver_analysis = pd.DataFrame(
        [
            {
                "option": "do_nothing",
                "parameter": "do_nothing_drift_cost_eur",
                "partial_rank_corr": 1.0,
                "ci_low": 1.0,
                "ci_high": 1.0,
            },
            {
                "option": "do_nothing",
                "parameter": "stabilize_core_upfront_cost_eur",
                "partial_rank_corr": 0.11,
                "ci_low": -0.04,
                "ci_high": 0.05,
            },
            {
                "option": "do_nothing",
                "parameter": "feature_extension_regression_prob_multiplier",
                "partial_rank_corr": 0.10,
                "ci_low": 0.02,
                "ci_high": 0.16,
            },
        ]
    )

    rows = material_driver_rows(
        driver_analysis=driver_analysis,
        option="do_nothing",
        threshold=0.10,
        limit=3,
    )

    assert list(rows["parameter"]) == [
        "do_nothing_drift_cost_eur",
        "feature_extension_regression_prob_multiplier",
    ]


def test_published_driver_analysis_rows_match_the_report_contract() -> None:
    """The published JSON should keep only stable, top-N decision-support rows per option."""

    driver_analysis = pd.DataFrame(
        [
            {
                "option": "feature_extension",
                "parameter": "kept_b",
                "partial_rank_corr": 0.22,
                "ci_low": 0.10,
                "ci_high": 0.30,
            },
            {
                "option": "feature_extension",
                "parameter": "dropped_for_limit",
                "partial_rank_corr": 0.18,
                "ci_low": 0.09,
                "ci_high": 0.25,
            },
            {
                "option": "feature_extension",
                "parameter": "kept_a",
                "partial_rank_corr": -0.22,
                "ci_low": -0.28,
                "ci_high": -0.11,
            },
            {
                "option": "feature_extension",
                "parameter": "dropped_for_noise",
                "partial_rank_corr": 0.11,
                "ci_low": -0.03,
                "ci_high": 0.19,
            },
            {
                "option": "stabilize_core",
                "parameter": "kept_c",
                "partial_rank_corr": 0.31,
                "ci_low": 0.17,
                "ci_high": 0.40,
            },
        ]
    )

    rows = _published_driver_analysis_rows(driver_analysis, threshold=0.10, limit=2)

    assert rows[["option", "parameter"]].to_dict("records") == [
        {"option": "feature_extension", "parameter": "kept_a"},
        {"option": "feature_extension", "parameter": "kept_b"},
        {"option": "stabilize_core", "parameter": "kept_c"},
    ]


def test_payoff_delta_markdown_stays_descriptive_and_drops_fake_thresholds(
    artifacts: CaseStudyArtifacts,
) -> None:
    """The payoff-diagnostic markdown should not pretend it is a policy threshold view."""

    markdown = build_payoff_delta_markdown(artifacts)

    assert "This section is descriptive" in markdown
    assert "Observed flip region" not in markdown
    assert "0.289982" not in markdown


def test_policy_frontier_markdown_reports_actual_switching_thresholds(
    artifacts: CaseStudyArtifacts,
) -> None:
    """The reporting layer should publish threshold changes that can flip selection."""

    markdown = build_policy_frontier_markdown(artifacts)

    assert "full-option frontier" in markdown
    assert "Display switching value" in markdown
    assert "First switching option" in markdown
    assert "Switching option(s)" in markdown


def test_policy_frontier_markdown_keeps_small_currency_thresholds_visible(
    artifacts: CaseStudyArtifacts,
) -> None:
    """Small positive thresholds should not be rounded down to zero in the frontier output."""

    row = cast(
        PolicyFrontierRow,
        {
            "threshold_name": "ev_tolerance_eur",
            "threshold_label": "EV tolerance",
            "unit": "eur",
            "current_value": 100.0,
            "switching_value": 300.0,
            "first_switching_option": "stabilize_core",
            "switch_type": "exact_match",
            "switch_direction": "more_permissive",
            "all_options_considered": True,
            "interpretation_note": "Example row.",
        },
    )
    artifacts = copy.deepcopy(artifacts)
    artifacts.policy_frontier["frontier_rows"][0] = row
    markdown = build_policy_frontier_markdown(artifacts)

    assert "€300" in markdown
    assert "€0" not in markdown


def test_recommendation_markdown_explains_guardrail_fallback_when_none_survive(
    artifacts: CaseStudyArtifacts,
) -> None:
    """The recommendation copy should say when the policy falls back to expected value."""

    markdown = build_recommendation_markdown(artifacts)

    assert "No option clears both guardrails" in markdown
    assert "Best excluded alternative" in markdown
    assert "Expected-value comparison" in markdown


def test_stability_markdown_reports_frequency_tables(artifacts: CaseStudyArtifacts) -> None:
    """The stability fragment should summarize rerun frequency cleanly."""

    markdown = build_stability_markdown(artifacts)

    assert "Recommendation frequency" in markdown
    assert "EV leader frequency" in markdown


def test_value_of_information_markdown_reports_evpi_and_evppi(
    artifacts: CaseStudyArtifacts,
) -> None:
    """The value-of-information fragment should quantify EVPI and per-parameter EVPPI."""

    markdown = build_value_of_information_markdown(artifacts)

    assert "EVPI" in markdown
    assert "Share of EVPI" in markdown
    assert "expected-value-optimal action" in markdown


def test_decision_rules_markdown_lists_every_rule_and_its_switch(
    artifacts: CaseStudyArtifacts,
) -> None:
    """The decision-rule fragment should show five rules on both bases."""

    markdown = build_decision_rules_markdown(artifacts)

    assert len(artifacts.decision_rules["rows"]) == 5
    assert "Counting changes from today" in markdown
    assert "Counting today's failure losses too" in markdown
    for label in ("Highest expected value", "Lowest P95 regret", "Highest P05"):
        assert f"| {label} |" in markdown
    assert "Certainty equivalent (exponential utility)" in markdown


def test_formula_appendix_covers_the_key_model_terms() -> None:
    """The docs should link to an equation view that uses the current parameter names."""

    case_study = Path("CASE_STUDY.md").read_text(encoding="utf-8")
    formulas = Path("simulator/formulas.md").read_text(encoding="utf-8")

    assert "simulator/formulas.md" in case_study
    for term in [
        "value_per_success_eur",
        "regression_event_prob",
        "delay_o",
        "Value_stabilize",
        "Value_extension",
    ]:
        assert term in formulas


def _section_for_option(markdown: str, heading: str) -> str:
    """Extract one option section from the sensitivity markdown fragment."""

    pattern = rf"### {re.escape(heading)}\n(.*?)(?:\n### |\Z)"
    match = re.search(pattern, markdown, re.DOTALL)
    if not match:
        raise AssertionError(f"Could not find section for {heading!r}.")
    return match.group(1)
