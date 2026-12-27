"""Drivers tab: which inputs move an option's payoff. Descriptive only."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from simulator.app_state import AppOutputs
from simulator.output_utils import labeled_option
from simulator.presentation import (
    driver_analysis_interpretation_note,
    payoff_delta_display_table,
    sensitivity_summary_note,
    top_sensitivity_rows,
)
from simulator.simulation import OPTION_LABELS
from simulator.visualizations import create_sensitivity_waterfall
from ui.common import render_note_card, render_plotly_figure, render_section_copy


def render_analysis_section(outputs: AppOutputs, analysis: Any) -> None:
    """Render driver analysis and descriptive diagnostics."""

    st.subheader("Driver analysis")
    render_section_copy(
        "Descriptive: which inputs move one option's payoff most, after controlling for the "
        "others. For what would change the call, see the Limits and assumptions tab."
    )
    selected_option = st.selectbox(
        "Inspect option",
        options=list(OPTION_LABELS.keys()),
        index=list(OPTION_LABELS.keys()).index(outputs.recommendation.selected_option),
        format_func=labeled_option,
    )
    render_note_card(
        "Read this chart",
        "Positive values mean the parameter tends to help the option as it rises. Negative values mean it tends to hurt. Larger absolute values matter more than small ones.",
    )
    sensitivity_left, sensitivity_right = st.columns([3, 2])
    with sensitivity_left:
        render_plotly_figure(
            create_sensitivity_waterfall(
                outputs.driver_analysis,
                selected_option,
                threshold=analysis.sensitivity_materiality_threshold_abs_spearman,
            )
        )
    with sensitivity_right:
        st.dataframe(
            top_sensitivity_rows(
                outputs.driver_analysis,
                selected_option,
                threshold=analysis.sensitivity_materiality_threshold_abs_spearman,
                limit=analysis.sensitivity_max_rows_per_option,
            ),
            width="stretch",
            hide_index=True,
        )
        # The table, the chart and the note under them all use the configured threshold.
        note = sensitivity_summary_note(
            outputs.driver_analysis,
            selected_option,
            threshold=analysis.sensitivity_materiality_threshold_abs_spearman,
        )
        if note:
            render_note_card("Driver note", note.replace("`", ""))
    st.caption(
        driver_analysis_interpretation_note(
            outputs.driver_analysis,
            selected_option,
            threshold=analysis.sensitivity_materiality_threshold_abs_spearman,
        )
    )

    comparison_heading = (
        "Selected-vs-policy-runner-up payoff diagnostic"
        if outputs.recommendation.policy_runner_up is not None
        else "Selected-vs-best-excluded payoff diagnostic"
    )
    st.subheader(comparison_heading)
    render_section_copy(
        "Descriptive: which parameters move with the payoff gap between the selected option "
        "and its comparison. It explains the contest but doesn't define policy."
    )
    st.dataframe(
        payoff_delta_display_table(pd.DataFrame(outputs.payoff_delta["delta_rows"])),
        width="stretch",
        hide_index=True,
    )
