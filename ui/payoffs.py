"""Payoffs tab: the range of each option, and every scenario."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from simulator.app_state import AppOutputs
from simulator.output_utils import (
    format_eur,
    labeled_option,
)
from simulator.presentation import summary_display_table
from simulator.visualizations import (
    create_ranked_payoff_profile,
    create_scenario_comparison,
)
from ui.common import render_note_card, render_plotly_figure, render_section_copy


def scenario_selection_display_table(
    scenario_results: pd.DataFrame,
    scenario_metadata: dict[str, dict[str, str]],
) -> pd.DataFrame:
    """Return one row per scenario with the selected option and its core metrics."""

    selected_rows = scenario_results.loc[
        scenario_results["option"] == scenario_results["selected_option"]
    ].copy()
    selected_rows["Scenario"] = selected_rows["scenario"].map(
        lambda value: scenario_metadata.get(str(value), {}).get("label", str(value))
    )
    selected_rows["Selected option"] = selected_rows["selected_option"].map(labeled_option)
    selected_rows["Expected value"] = selected_rows["mean_value_eur"].map(format_eur)
    selected_rows["P05"] = selected_rows["p05_value_eur"].map(format_eur)
    selected_rows["P95 regret"] = selected_rows["p95_regret_eur"].map(format_eur)
    selected_rows["Eligible"] = selected_rows["eligible"].map(
        lambda value: "Yes" if bool(value) else "No"
    )
    return selected_rows[
        ["Scenario", "Selected option", "Expected value", "P05", "P95 regret", "Eligible"]
    ]


def render_payoffs_section(
    outputs: AppOutputs, scenario_metadata: dict[str, dict[str, str]]
) -> None:
    """Render the payoff distribution and the scenario comparison."""

    st.subheader("Payoff distribution")
    render_section_copy(
        "Each option is a range from P05 to P95. The circle is expected value and the "
        "diamond is the median. The pick is solid ink, the others are outlines."
    )
    render_note_card(
        "Read this chart",
        (
            "A wider range means more uncertainty. A higher P05 means a safer downside. The "
            "table below has the exact numbers."
        ),
    )
    render_plotly_figure(
        create_ranked_payoff_profile(
            outputs.summary,
            recommended_option=outputs.recommendation.selected_option,
        )
    )
    st.dataframe(summary_display_table(outputs.summary), width="stretch", hide_index=True)

    st.subheader("Scenario comparison")
    render_section_copy(
        "The options across the declared business scenarios, to show whether the "
        "recommendation holds beyond one scenario."
    )
    render_plotly_figure(
        create_scenario_comparison(
            outputs.scenario_results,
            scenario_metadata,
            recommended_option=outputs.recommendation.selected_option,
        )
    )
    st.dataframe(
        scenario_selection_display_table(outputs.scenario_results, scenario_metadata),
        width="stretch",
        hide_index=True,
    )
