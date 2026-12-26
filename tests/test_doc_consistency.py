"""Tests that keep manual docs aligned with the current implementation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from simulator.assumption_switches import OPTION_COLUMNS
from simulator.config import get_decision_policy, load_config
from simulator.output_utils import format_eur_millions, format_input
from simulator.pilot import Pilot, pilot_value
from simulator.policy import pick_option
from simulator.project_paths import (
    CASE_STUDY_ARTIFACTS_DIR,
    CONFIG_PATH,
    PUBLIC_EVIDENCE_PROFILE_MARKDOWN,
)
from simulator.simulation import _run_simulation_from_config, run_simulation


def test_evidence_workflow_docs_point_to_the_generated_profile_note() -> None:
    """Evidence workflow docs should reference the real generated evidence note."""

    # Docs use forward-slash links, so compare against a POSIX-style path. Using
    # str() here would embed OS-specific separators and fail on Windows.
    expected_path = PUBLIC_EVIDENCE_PROFILE_MARKDOWN.as_posix()
    for path in [
        Path("README.md"),
        Path("simulator/data_sources.md"),
        Path("simulator/parameter_provenance.md"),
        Path("data/public/README.md"),
    ]:
        content = path.read_text(encoding="utf-8")
        assert expected_path in content
        if path != Path("README.md"):
            assert "artifacts/evidence/README.md" not in content


def test_model_spec_uses_current_frontier_language() -> None:
    """The model spec should describe the current artifact split instead of boundary language."""

    content = Path("simulator/model_spec.md").read_text(encoding="utf-8")

    assert "decision-boundary view" not in content
    assert "full-option policy frontier" in content
    assert "selected-vs-runner-up payoff diagnostic" in content


def _eur_k(value: float) -> str:
    """Format a euro amount the way the narrative writes it, for example -€105k."""

    sign = "-" if value < 0 else ""
    return f"{sign}€{abs(value) / 1000:.0f}k"


def test_narrative_figures_match_the_published_artifacts() -> None:
    """The narrative should quote the published EV and value-of-information figures."""

    narrative = Path("NARRATIVE.md").read_text(encoding="utf-8")
    scenario_rows = json.loads(
        (CASE_STUDY_ARTIFACTS_DIR / "scenario_results.json").read_text(encoding="utf-8")
    )
    expected_value = {
        row["option"]: row["mean_value_eur"]
        for row in scenario_rows
        if row["scenario"] == "mid_range_pressure"
    }
    voi = json.loads(
        (CASE_STUDY_ARTIFACTS_DIR / "value_of_information.json").read_text(encoding="utf-8")
    )
    top_evppi = max(voi["evppi_rows"], key=lambda row: row["evppi_eur"])

    for figure in (
        _eur_k(expected_value["stabilize_core"]),
        _eur_k(expected_value["do_nothing"]),
        _eur_k(voi["evpi_eur"]),
        _eur_k(top_evppi["evppi_eur"]),
    ):
        assert figure in narrative, f"NARRATIVE.md is missing the published figure {figure}"
    # The parameter the narrative says to measure first must be the EVPPI leader.
    assert f"`{top_evppi['parameter']}`" in narrative

    rules = json.loads(
        (CASE_STUDY_ARTIFACTS_DIR / "decision_rules.json").read_text(encoding="utf-8")
    )
    switches = {row["rule"]: row["against_today"]["switch_value"] for row in rules["rows"]}
    assert f"{switches['mean_cvar_blend']:.2f}" in narrative
    assert _eur_k(switches["certainty_equivalent"]) in narrative
    assert all(row["total_exposure"]["switch_value"] is None for row in rules["rows"])
    bad_case = rules["total_exposure_p05_eur"]
    for option in ("stabilize_core", "do_nothing"):
        assert format_eur_millions(bad_case[option]) in narrative


def test_narrative_break_evens_match_the_published_switches() -> None:
    """Every switch the narrative quotes should be the generated one, and none may be missing."""

    narrative = Path("NARRATIVE.md").read_text(encoding="utf-8")
    readme = Path("README.md").read_text(encoding="utf-8")
    switches = json.loads(
        (CASE_STUDY_ARTIFACTS_DIR / "assumption_switches.json").read_text(encoding="utf-8")
    )
    assert switches
    for row in switches:
        value = format_input(row["parameter"], row["switch_value"], row["direction"])
        assert value in narrative, f"NARRATIVE.md is missing {row['parameter']} at {value}"
    nearest = switches[0]
    assert (nearest["parameter"], nearest["switch_option"]) == (
        "extension_uptake",
        "feature_extension",
    )
    assert format_input("extension_uptake", nearest["switch_value"], "higher") in readme


def test_narrative_pilot_figures_reproduce() -> None:
    """The narrative quotes what one pilot is worth and where it switches, so rerun it."""

    narrative = Path("NARRATIVE.md").read_text(encoding="utf-8")
    policy = get_decision_policy(load_config(CONFIG_PATH))

    result = pilot_value(
        run_simulation(CONFIG_PATH), "extension_uptake", Pilot(400, 0.05), policy
    )

    assert result.switch_reading is not None
    assert f"reading of about {result.switch_reading:.0%}" in narrative
    assert f"worth about {_eur_k(result.gain_eur)}" in narrative


@pytest.mark.parametrize(("years", "expected"), [(1, "do_nothing"), (3, "stabilize_core")])
def test_narrative_horizon_picks_reproduce(years: int, expected: str) -> None:
    """The narrative names the pick at one and at three years, so rerun both."""

    cfg = load_config(CONFIG_PATH)
    cfg["simulation"]["time_horizon_years"] = years
    payoffs = _run_simulation_from_config(cfg)[list(OPTION_COLUMNS)]
    regret = payoffs.rsub(payoffs.max(axis=1), axis=0)

    pick, reason = pick_option(
        tuple(payoffs.mean()),
        tuple(payoffs.quantile(0.05)),
        tuple(regret.quantile(0.95)),
        get_decision_policy(cfg),
    )

    assert OPTION_COLUMNS[pick] == expected
    assert reason == "only_option_passing_guardrails"
