"""Table-formatting helpers for the app and generated outputs."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import pandas as pd

from simulator.assumption_switches import AssumptionSwitchRow
from simulator.config import REQUIRED_PARAMS
from simulator.decision_rules import DecisionRuleComparison, RulePick
from simulator.output_utils import (
    driver_note,
    format_eur,
    format_eur_compact,
    format_eur_millions,
    format_input,
    format_pct,
    format_threshold_eur,
    input_label,
    labeled_option,
    material_driver_rows,
    material_sensitivity_rows,
    sensitivity_note,
)
from simulator.policy import (
    FAILURE_REASON_LABELS,
    FULL_FRONTIER_SWITCH_LABELS,
    RUNNER_UP_FRONTIER_STATUS_LABELS,
    PolicyFrontierRow,
)
from simulator.simulation import OPTION_LABELS

# Information worth less than this is reported as worth nothing.
VALUE_OF_INFORMATION_MIN_EUR = 1.0
_GUARDRAIL_NAMES = {"downside": "floor", "regret": "regret cap"}
# Eligible options only: an option that fails a guardrail can still have a higher expected value.
HIGHEST_EV_ELIGIBLE_TEXT = (
    "clears both guardrails and has the highest expected value of the options that do"
)
SWITCH_REASON_LABELS = {
    "only_option_passing_guardrails": "It is then the only option that clears both guardrails.",
    "guardrails_relaxed_highest_ev": (
        "It then has the highest expected value. No option clears both guardrails."
    ),
    "highest_ev_eligible": f"It then {HIGHEST_EV_ELIGIBLE_TEXT}.",
    "ev_tolerance_override": "It then clears both guardrails and wins the regret tie-break.",
}


def call_statement(
    reason_type: str, downside_slack_eur: float, regret_slack_eur: float
) -> tuple[str, str, str]:
    """Return the first-screen statement as ``(before, marked, after)``.

    ``marked`` is the one gap the page highlights: the guardrail the pick misses
    (the floor first when it misses both) or, when it passes, its tightest margin.
    """

    slacks = {"downside": downside_slack_eur, "regret": regret_slack_eur}
    if reason_type == "guardrails_relaxed_highest_ev":
        missed = [name for name, slack in slacks.items() if slack < 0.0]
        first = missed[0] if missed else min(slacks, key=lambda name: slacks[name])
        after = "."
        if len(missed) > 1:
            other = missed[1]
            after = f" and the {_GUARDRAIL_NAMES[other]} by {format_eur_compact(-slacks[other])}."
        return (
            "The highest expected value. No option clears both guardrails, "
            f"and this one misses the {_GUARDRAIL_NAMES[first]} by ",
            format_eur_compact(abs(slacks[first])),
            after,
        )
    lead = {
        "only_option_passing_guardrails": "The only option that clears both guardrails.",
        "ev_tolerance_override": (
            "Inside the EV tolerance band and lower on tail regret, so it wins the tie-break."
        ),
    }.get(reason_type, f"It {HIGHEST_EV_ELIGIBLE_TEXT}.")
    tightest = min(slacks, key=lambda name: slacks[name])
    return (
        f"{lead} Its tightest margin is ",
        format_eur_compact(slacks[tightest]),
        f" on the {_GUARDRAIL_NAMES[tightest]}.",
    )


def change_the_call_rows(
    frontier_rows: list[PolicyFrontierRow],
    switches: Sequence[AssumptionSwitchRow],
    max_assumptions: int = 3,
) -> list[dict[str, str]]:
    """Return the "what would change the call" rows: assumptions first, then the limits.

    Each row names one setting, its current value, the value at which the pick changes,
    the new pick and why. Assumptions show the first switch for each input and direction,
    nearest first. Limits come from the policy frontier, with the ones that switch first.
    """

    rows: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for switch in switches:
        key = (switch["parameter"], switch["direction"])
        if key in seen or len(rows) == max_assumptions:
            continue
        seen.add(key)
        rows.append(
            {
                "group": "assumption",
                "setting": input_label(switch["parameter"]),
                "from": format_input(switch["parameter"], switch["typical_value"]),
                "to": _switch_value_text(switch, switches),
                "becomes": labeled_option(switch["switch_option"]),
                "why": SWITCH_REASON_LABELS[switch["switch_reason_type"]],
            }
        )

    limits: list[dict[str, str]] = []
    for frontier in frontier_rows:
        switching_value = frontier["switching_value"]
        switching_option = frontier["first_switching_option"]
        if switching_value is not None and switching_option is not None:
            to, becomes = format_eur_compact(switching_value), labeled_option(switching_option)
        else:
            to, becomes = "any value", "No change"
        limits.append(
            {
                "group": "limit",
                "setting": frontier["threshold_label"],
                "from": format_eur_compact(frontier["current_value"]),
                "to": to,
                "becomes": becomes,
                "why": "",
            }
        )
    return rows + sorted(limits, key=lambda row: row["becomes"] == "No change")


def _switch_value_text(
    switch: AssumptionSwitchRow, switches: Sequence[AssumptionSwitchRow]
) -> str:
    """Return the values that give this pick, for example "33% or more" or "7.2% to 7.6%".

    The range closes where the next switch for the same input and direction starts.
    ``switches`` is ordered nearest first, as ``assumption_switches`` returns it.
    """

    parameter, direction = switch["parameter"], switch["direction"]
    if direction == "typical":
        return f"confirmed at {format_input(parameter, switch['switch_value'])}"
    value = format_input(parameter, switch["switch_value"], direction)
    same = [
        other
        for other in switches
        if (other["parameter"], other["direction"]) == (parameter, direction)
    ]
    further = same[same.index(switch) + 1 :]
    if not further:
        return f"{value} or {'more' if direction == 'higher' else 'less'}"
    end = format_input(parameter, further[0]["switch_value"], direction)
    return f"{value} to {end}" if direction == "higher" else f"{end} to {value}"


def assumption_switch_display_table(switches: Sequence[AssumptionSwitchRow]) -> pd.DataFrame:
    """Return every assumption switch as a display table, nearest first."""

    return pd.DataFrame(
        [
            {
                "Input": input_label(switch["parameter"]),
                "Typical": format_input(switch["parameter"], switch["typical_value"]),
                "If it were": _switch_value_text(switch, switches),
                "The pick becomes": labeled_option(switch["switch_option"]),
                "Why": SWITCH_REASON_LABELS[switch["switch_reason_type"]],
            }
            for switch in switches
        ],
        columns=["Input", "Typical", "If it were", "The pick becomes", "Why"],
    )


def value_of_information_note(
    value_of_information: Mapping[str, Any], selected_option: str
) -> str | None:
    """Return what knowing the most valuable single input would be worth, or ``None``.

    The figure is measured against the highest expected value option, so it says nothing
    about a pick that is not that option.
    """

    if selected_option != value_of_information["ev_optimal_option"]:
        return None
    # Extra names in a config move no payoff, and they are user text.
    rows = [
        row for row in value_of_information["evppi_rows"] if row["parameter"] in REQUIRED_PARAMS
    ]
    if not rows or rows[0]["evppi_eur"] < VALUE_OF_INFORMATION_MIN_EUR:
        return None
    label = input_label(str(rows[0]["parameter"]))
    if not label.startswith(tuple(OPTION_LABELS.values())):
        label = label[0].lower() + label[1:]
    return (
        f"On expected value, knowing {label} exactly before deciding is worth at most about "
        f"{format_eur_compact(rows[0]['evppi_eur'])} in this model."
    )


def summary_display_table(summary: pd.DataFrame) -> pd.DataFrame:
    """Return a formatted summary table for display."""

    table = summary.copy()
    table["Option"] = table["option"].map(labeled_option)
    table["Expected Value"] = table["mean_value_eur"].map(format_eur)
    table["P05"] = table["p05_value_eur"].map(format_eur)
    table["Median"] = table["median_value_eur"].map(format_eur)
    table["P95"] = table["p95_value_eur"].map(format_eur)
    return table[["Option", "Expected Value", "P05", "Median", "P95"]]


def diagnostics_display_table(diagnostics: pd.DataFrame) -> pd.DataFrame:
    """Return a formatted diagnostics table for display."""

    table = diagnostics.copy()
    table["Option"] = table["option"].map(labeled_option)
    table["Win Rate"] = table["win_rate"].map(format_pct)
    table["Mean Regret"] = table["mean_regret_eur"].map(format_eur)
    table["P95 Regret"] = table["p95_regret_eur"].map(format_eur)
    return table[["Option", "Win Rate", "Mean Regret", "P95 Regret"]]


def eligibility_display_table(eligibility: pd.DataFrame) -> pd.DataFrame:
    """Return a formatted guardrail-eligibility table for display."""

    table = eligibility.copy()
    table["Option"] = table["option"].map(labeled_option)
    table["Expected Value"] = table["mean_value_eur"].map(format_eur)
    table["P05"] = table["p05_value_eur"].map(format_eur)
    table["Downside Slack"] = table["downside_slack_eur"].map(format_eur)
    table["P95 Regret"] = table["p95_regret_eur"].map(format_eur)
    table["Regret Slack"] = table["regret_slack_eur"].map(format_eur)
    table["Eligible"] = table["eligible"].map(lambda value: "yes" if bool(value) else "no")
    table["Failure Reason"] = table["failure_reason"].map(
        lambda value: (
            "passes both guardrails"
            if pd.isna(value)
            else FAILURE_REASON_LABELS.get(str(value), str(value))
        )
    )
    return table[
        [
            "Option",
            "Expected Value",
            "P05",
            "Downside Slack",
            "P95 Regret",
            "Regret Slack",
            "Eligible",
            "Failure Reason",
        ]
    ]


def scenario_display_table(scenarios: pd.DataFrame) -> pd.DataFrame:
    """Return a formatted scenario table for display."""

    table = scenarios.copy()
    table["Selected Option"] = table["selected_option"].map(labeled_option)
    table["Option"] = table["option"].map(labeled_option)
    table["Expected Value"] = table["mean_value_eur"].map(format_eur)
    table["P05"] = table["p05_value_eur"].map(format_eur)
    table["P95 Regret"] = table["p95_regret_eur"].map(format_eur)
    table["Eligible"] = table["eligible"].map(lambda value: "yes" if bool(value) else "no")
    table["Win Rate"] = table["win_rate"].map(format_pct)
    table = table.rename(columns={"scenario": "Scenario"})
    return table[
        [
            "Scenario",
            "Selected Option",
            "Option",
            "Expected Value",
            "P05",
            "P95 Regret",
            "Eligible",
            "Win Rate",
        ]
    ]


def decision_rule_display_table(
    comparison: DecisionRuleComparison,
    format_amount: Callable[[float], str] = format_eur,
) -> pd.DataFrame:
    """Return the decision-rule comparison as a display table.

    ``format_amount`` formats the risk tolerance, so the app and the markdown
    fragment share one table with their own currency style.
    """

    def describe(rule: str, pick: RulePick, has_setting: bool) -> str:
        """Return one pick, with the risk setting at which it changes."""

        label = labeled_option(pick["selected_option"])
        value, option = pick["switch_value"], pick["switch_option"]
        if not has_setting:
            return label
        if value is None or option is None:
            return f"{label} at every setting tested"
        where = (
            f"from a tail weight of {value:.2f}"
            if rule == "mean_cvar_blend"
            else f"below a risk tolerance of {format_amount(value)}"
        )
        return f"{label}, then {labeled_option(option)} {where}"

    return pd.DataFrame(
        [
            {
                "Rule": row["rule_label"],
                "Counting changes from today": describe(
                    row["rule"], row["against_today"], row["switch_parameter"] is not None
                ),
                "Counting today's failure losses too": describe(
                    row["rule"], row["total_exposure"], row["switch_parameter"] is not None
                ),
            }
            for row in comparison["rows"]
        ]
    )


def exposure_note(comparison: DecisionRuleComparison) -> str | None:
    """Return what the ongoing failure losses do to the pick's bad case against Do Nothing."""

    selected = comparison["policy_selected_option"]
    if selected == "do_nothing":
        return None
    bad_case = comparison["total_exposure_p05_eur"]
    pick, stay = bad_case[selected], bad_case["do_nothing"]
    label = labeled_option(selected)
    if pick <= stay:
        return (
            "Counting the money the checkout already loses to failures, Do Nothing still has the "
            f"better bad case: {format_eur_millions(stay)} against {format_eur_millions(pick)} "
            f"for {label}."
        )
    numbers = (
        f"{label} has the better bad case: {format_eur_millions(pick)} against "
        f"{format_eur_millions(stay)} for Do Nothing."
    )
    today_picks = {row["rule"]: row["against_today"] for row in comparison["rows"]}
    if today_picks["highest_bad_case"]["selected_option"] != "do_nothing":
        return f"Counting the money the checkout already loses to failures, {numbers}"
    return (
        "Do Nothing looks safest only because the figures count changes from today. The checkout "
        "already loses money to failures, and Do Nothing leaves those losses in place. "
        f"Count them and {numbers}"
    )


def payoff_delta_display_table(delta_rows: pd.DataFrame) -> pd.DataFrame:
    """Return a formatted payoff-delta diagnostic table for display."""

    if delta_rows.empty:
        return pd.DataFrame(columns=["Parameter", "Delta rho", "Sampled range", "Interpretation"])
    table = delta_rows.copy()
    table["Parameter"] = table["parameter"].map(lambda value: input_label(str(value)))
    table["Delta rho"] = table["delta_spearman_corr"].map(lambda value: f"{value:+.2f}")
    table["Sampled range"] = table.apply(
        lambda row: f"{row['sampled_min_value']:,.3f} to {row['sampled_max_value']:,.3f}",
        axis=1,
    )
    table["Interpretation"] = table["interpretation_note"]
    return table[["Parameter", "Delta rho", "Sampled range", "Interpretation"]]


def frontier_display_table(frontier_rows: pd.DataFrame) -> pd.DataFrame:
    """Return a formatted full-option policy-frontier table for display."""

    if frontier_rows.empty:
        return pd.DataFrame(
            columns=[
                "Threshold",
                "Current value",
                "Switching value",
                "Switching option",
                "Switch type",
            ]
        )
    table = frontier_rows.copy()
    table["Threshold"] = table["threshold_label"]
    table["Current value"] = table["current_value"].map(format_threshold_eur)
    table["Switching value"] = table["switching_value"].map(
        lambda value: "not observed" if pd.isna(value) else format_threshold_eur(float(value))
    )
    table["Switching option"] = table["first_switching_option"].map(
        lambda value: "not observed" if pd.isna(value) else labeled_option(str(value))
    )
    table["Switch type"] = table["switch_type"].map(
        lambda value: FULL_FRONTIER_SWITCH_LABELS.get(str(value), str(value))
    )
    table["Direction"] = table["switch_direction"].map(
        lambda value: "not observed" if pd.isna(value) else str(value).replace("_", " ")
    )
    table["Interpretation"] = table["interpretation_note"]
    return table[
        [
            "Threshold",
            "Current value",
            "Switching value",
            "Switching option",
            "Switch type",
            "Direction",
            "Interpretation",
        ]
    ]


def comparison_frontier_display_table(frontier_rows: pd.DataFrame) -> pd.DataFrame:
    """Return a formatted secondary comparison table for display."""

    if frontier_rows.empty:
        return pd.DataFrame(
            columns=["Threshold", "Current value", "Comparison threshold", "Status"]
        )
    table = frontier_rows.copy()
    table["Threshold"] = table["threshold_label"]
    table["Current value"] = table["current_value"].map(format_threshold_eur)
    table["Comparison threshold"] = table["switching_value"].map(
        lambda value: "not needed" if pd.isna(value) else format_threshold_eur(float(value))
    )
    table["Status"] = table["status"].map(
        lambda value: RUNNER_UP_FRONTIER_STATUS_LABELS.get(str(value), str(value))
    )
    table["Interpretation"] = table["interpretation_note"]
    return table[
        [
            "Threshold",
            "Current value",
            "Comparison threshold",
            "Status",
            "Interpretation",
        ]
    ]


def top_sensitivity_rows(
    sensitivity: pd.DataFrame,
    option: str,
    threshold: float,
    limit: int,
) -> pd.DataFrame:
    """Return the strongest material sensitivity rows for one option."""

    if "partial_rank_corr" in sensitivity.columns:
        table = material_driver_rows(
            driver_analysis=sensitivity,
            option=option,
            threshold=threshold,
            limit=limit,
        ).copy()
        if table.empty:
            return pd.DataFrame(columns=["Parameter", "Partial rank corr", "95% CI"])
        table["Parameter"] = table["parameter"].map(lambda value: input_label(str(value)))
        table["Partial rank corr"] = table["partial_rank_corr"].map(lambda value: f"{value:+.2f}")
        table["95% CI"] = table.apply(
            lambda row: f"{float(row['ci_low']):+.2f} to {float(row['ci_high']):+.2f}",
            axis=1,
        )
        return table[["Parameter", "Partial rank corr", "95% CI"]]

    table = material_sensitivity_rows(
        sensitivity=sensitivity,
        option=option,
        threshold=threshold,
        limit=limit,
    ).copy()
    if table.empty:
        return pd.DataFrame(columns=["Parameter", "Spearman"])
    table["Parameter"] = table["parameter"].map(lambda value: input_label(str(value)))
    table["Spearman"] = table["spearman_corr"].map(lambda value: f"{value:+.2f}")
    return table[["Parameter", "Spearman"]]


def sensitivity_summary_note(
    sensitivity: pd.DataFrame, option: str, threshold: float
) -> str | None:
    """Return a short note about material sensitivity coverage."""

    if "partial_rank_corr" in sensitivity.columns:
        return driver_note(sensitivity, option, threshold)
    return sensitivity_note(sensitivity, option, threshold)


def driver_analysis_interpretation_note(
    driver_df: pd.DataFrame,
    selected_option: str,
    top_n: int = 3,
    threshold: float | None = None,
) -> str:
    """Return a plain-English sentence summarizing the strongest driver findings."""

    if threshold is None:
        option_rows = (
            driver_df.loc[driver_df["option"] == selected_option]
            .sort_values("partial_rank_corr", key=abs, ascending=False)
            .head(top_n)
        )
    else:
        option_rows = material_driver_rows(
            driver_analysis=driver_df,
            option=selected_option,
            threshold=threshold,
            limit=top_n,
        )
    if option_rows.empty:
        if threshold is None:
            return "No material drivers identified for this option."
        return "No driver clears the materiality threshold for this option."

    parts: list[str] = []
    for _, row in option_rows.iterrows():
        name = input_label(str(row["parameter"]))
        direction = (
            "higher tends to help" if float(row["partial_rank_corr"]) > 0 else "lower tends to help"
        )
        parts.append(f"{name} ({direction})")

    if len(parts) == 1:
        top_names = parts[0]
    else:
        top_names = ", ".join(parts[:-1]) + f", and {parts[-1]}"

    return (
        f"Holding the other inputs fixed, {labeled_option(selected_option)}'s payoff moves most with "
        f"{top_names}. That does not show what would change the pick."
    )
