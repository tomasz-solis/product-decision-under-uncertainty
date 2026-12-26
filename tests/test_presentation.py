"""Tests for presentation helpers."""

from __future__ import annotations

import pandas as pd

from simulator.presentation import (
    assumption_switch_display_table,
    call_statement,
    change_the_call_rows,
    driver_analysis_interpretation_note,
    exposure_note,
    value_of_information_note,
)


def test_driver_analysis_interpretation_note_reads_like_plain_english() -> None:
    """Driver narration should turn ranked signals into business-readable text."""

    frame = pd.DataFrame(
        [
            {
                "option": "stabilize_core",
                "parameter": "baseline_failure_rate",
                "partial_rank_corr": 0.86,
            },
            {
                "option": "stabilize_core",
                "parameter": "stabilize_core_launch_delay_months",
                "partial_rank_corr": -0.62,
            },
        ]
    )

    result = driver_analysis_interpretation_note(frame, "stabilize_core", top_n=2)

    assert "Checkout failure rate (higher tends to help)" in result
    assert "Stabilize Core launch delay (lower tends to help)" in result
    assert "Stabilize Core's payoff" in result
    assert "does not show what would change the pick" in result


def test_driver_analysis_interpretation_note_handles_empty_option() -> None:
    """The narration helper should stay calm when no rows exist for an option."""

    frame = pd.DataFrame(columns=["option", "parameter", "partial_rank_corr"])

    result = driver_analysis_interpretation_note(frame, "stabilize_core")

    assert result == "No material drivers identified for this option."


def test_driver_analysis_interpretation_note_uses_material_filter_when_available() -> None:
    """The narration helper should match the filtered decision-support view."""

    frame = pd.DataFrame(
        [
            {
                "option": "stabilize_core",
                "parameter": "baseline_failure_rate",
                "partial_rank_corr": 0.41,
                "ci_low": -0.03,
                "ci_high": 0.58,
            },
            {
                "option": "stabilize_core",
                "parameter": "cost_per_failure_eur",
                "partial_rank_corr": 0.22,
                "ci_low": 0.16,
                "ci_high": 0.28,
            },
        ]
    )

    result = driver_analysis_interpretation_note(
        frame,
        "stabilize_core",
        threshold=0.10,
    )

    assert "Cost per failure (higher tends to help)" in result
    assert "Checkout failure rate" not in result


def test_call_statement_marks_the_missed_guardrail_on_a_fallback() -> None:
    """A fallback pick names the guardrail it misses and marks the gap."""

    before, marked, after = call_statement("guardrails_relaxed_highest_ev", -61_000.0, 136_000.0)
    assert "misses the floor by" in before
    assert marked == "€61k"
    assert after == "."

    _, marked_both, after_both = call_statement(
        "guardrails_relaxed_highest_ev", -61_000.0, -5_000.0
    )
    assert marked_both == "€61k"
    assert "regret cap by €5k" in after_both


def test_call_statement_marks_the_tightest_margin_when_the_pick_passes() -> None:
    """A passing pick marks its smallest slack, on the guardrail it belongs to."""

    before, marked, after = call_statement("passes", 200_000.0, 14_000.0)
    assert before.startswith("It clears both guardrails")
    assert marked == "€14k"
    assert after == " on the regret cap."


def _switch(parameter: str, direction: str, option: str, reason: str, value: float) -> dict:
    return {
        "parameter": parameter,
        "typical_value": 0.30,
        "switch_value": value,
        "direction": direction,
        "switch_option": option,
        "switch_reason_type": reason,
        "share_of_range": 0.1,
    }


def test_change_the_call_rows_list_assumptions_then_limits() -> None:
    """Assumptions come first, one per input and direction, each with its reason."""

    frontier = [
        {
            "threshold_label": "Downside floor",
            "current_value": -300_000.0,
            "switching_value": None,
            "first_switching_option": None,
        },
        {
            "threshold_label": "Regret cap",
            "current_value": 750_000.0,
            "switching_value": 1_417_000.0,
            "first_switching_option": "do_nothing",
        },
    ]
    clears = "only_option_passing_guardrails"
    fallback = "guardrails_relaxed_highest_ev"
    switches = [
        _switch("extension_uptake", "higher", "feature_extension", clears, 0.325),
        _switch("stabilize_failure_reduction", "lower", "feature_extension", fallback, 0.525),
        _switch("stabilize_failure_reduction", "lower", "do_nothing", clears, 0.45),
    ]
    rows = change_the_call_rows(frontier, switches)  # type: ignore[arg-type]

    assert [row["setting"] for row in rows] == [
        "Extension uptake",
        "Failures Stabilize Core removes",
        "Regret cap",
        "Downside floor",
    ]
    # Rounding goes away from the typical value, so the printed number still flips the pick.
    assert rows[0]["to"] == "33% or more"
    # A later switch in the same direction closes the range.
    assert rows[1]["to"] == "45% to 52%"
    assert "only option that clears both guardrails" in rows[0]["why"]
    assert "highest expected value" in rows[1]["why"]
    assert rows[2]["to"] == "€1,417k"
    assert rows[3]["becomes"] == "No change"
    table = assumption_switch_display_table(switches)  # type: ignore[arg-type]
    # The table uses the same text as the first screen, and only the last range is open.
    assert list(table["If it were"]) == ["33% or more", "45% to 52%", "45% or less"]

    rising = [
        _switch("extension_uptake", "higher", "feature_extension", clears, 0.325),
        _switch("extension_uptake", "higher", "do_nothing", clears, 0.4),
    ]
    assert change_the_call_rows([], rising)[0]["to"] == "33% to 40%"  # type: ignore[arg-type]


def test_value_of_information_note_shows_only_for_the_expected_value_leader() -> None:
    """The line names the largest single-input value, and only for the EV leader."""

    result = {
        "ev_optimal_option": "stabilize_core",
        "evppi_rows": [
            {"parameter": "not_a_model_input", "evppi_eur": 90_000.0},
            {"parameter": "stabilize_core_launch_delay_months", "evppi_eur": 41_400.0},
        ],
    }

    assert value_of_information_note(result, "stabilize_core") == (
        "On expected value, knowing Stabilize Core launch delay exactly before deciding is "
        "worth at most about €41k in this model."
    )
    assert value_of_information_note(result, "do_nothing") is None
    nothing = {
        "ev_optimal_option": "stabilize_core",
        "evppi_rows": [{"parameter": "extension_uptake", "evppi_eur": 0.0}],
    }
    assert value_of_information_note(nothing, "stabilize_core") is None


def test_exposure_note_only_claims_what_the_numbers_show() -> None:
    """The note flips with the numbers and stays silent when Do Nothing is the pick."""

    comparison = {
        "policy_selected_option": "stabilize_core",
        "total_exposure_p05_eur": {"stabilize_core": -4.4e6, "do_nothing": -5.6e6},
        "rows": [
            {"rule": "highest_bad_case", "against_today": {"selected_option": "do_nothing"}}
        ],
    }
    better = exposure_note(comparison)  # type: ignore[arg-type]
    assert better is not None
    assert "Stabilize Core has the better bad case: -€4.4M against -€5.6M" in better

    comparison["total_exposure_p05_eur"] = {"stabilize_core": -6.0e6, "do_nothing": -5.6e6}
    worse = exposure_note(comparison)  # type: ignore[arg-type]
    assert worse is not None and "Do Nothing still has the better bad case" in worse

    comparison["policy_selected_option"] = "do_nothing"
    assert exposure_note(comparison) is None  # type: ignore[arg-type]
