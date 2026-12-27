"""Limits and assumptions tab: what defines the pick, and what would change it."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from simulator.app_state import AppOutputs
from simulator.assumption_switches import AssumptionSwitchRow
from simulator.presentation import (
    assumption_switch_display_table,
    decision_rule_display_table,
    eligibility_display_table,
    exposure_note,
    frontier_display_table,
)
from simulator.visualizations import (
    create_frontier_switch_chart,
    create_guardrail_chart,
)
from ui.common import format_guardrails, render_note_card, render_plotly_figure, render_section_copy


def render_policy_section(
    outputs: AppOutputs,
    decision_policy: Any,
    switches: list[AssumptionSwitchRow],
) -> None:
    """Render the policy-defining charts, the assumption switches and the rule comparison."""

    st.subheader("Guardrail eligibility")
    render_section_copy(
        "An option stays eligible only if its P05 is above the floor and its P95 regret is "
        "below the cap. This filter defines the policy."
    )
    st.caption(
        f"Active guardrails: {format_guardrails(decision_policy)}. Change them in the sidebar."
    )
    render_note_card(
        "Read this chart",
        "On the downside panel, points to the right of the dashed line pass. On the regret panel, points to the left of the dashed line pass. If no option passes both, the policy falls back to expected value.",
    )
    render_plotly_figure(
        create_guardrail_chart(
            outputs.policy_eligibility,
            minimum_p05_value_eur=decision_policy.minimum_p05_value_eur,
            maximum_p95_regret_eur=decision_policy.maximum_p95_regret_eur,
            recommended_option=outputs.recommendation.selected_option,
        )
    )
    st.dataframe(
        eligibility_display_table(outputs.policy_eligibility),
        width="stretch",
        hide_index=True,
    )

    st.subheader("Policy frontier")
    render_section_copy(
        "How far each threshold can move before the recommendation changes, which is how "
        "much slack the policy really has."
    )
    render_plotly_figure(
        create_frontier_switch_chart(
            outputs.policy_frontier,
            outputs.policy_frontier_grid,
        )
    )
    st.dataframe(
        frontier_display_table(pd.DataFrame(outputs.policy_frontier["frontier_rows"])),
        width="stretch",
        hide_index=True,
    )

    st.subheader("Assumption switches")
    render_section_copy(
        "Each row says: if this input were X and every other input kept its range, the pick "
        "would change. Nearest first. Correlated inputs are not moved with it."
    )
    if switches:
        st.dataframe(assumption_switch_display_table(switches), width="stretch", hide_index=True)
    else:
        st.caption("No single input changes the pick anywhere in its range.")

    st.subheader("Decision-rule comparison")
    render_section_copy(
        "The same simulated worlds scored under five other rules, twice. The first column "
        "counts changes from today. The second also counts the money the checkout already "
        "loses to failures. A rule that reads bad outcomes can switch between the two."
    )
    note = exposure_note(outputs.decision_rules)
    if note is not None:
        st.markdown(note)
    st.dataframe(
        decision_rule_display_table(outputs.decision_rules),
        width="stretch",
        hide_index=True,
    )
