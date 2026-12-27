"""Reference tab: dictionary, provenance, stability and downloads."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from simulator.app_state import AppOutputs, PublishedGovernance
from simulator.output_utils import (
    format_eur,
    labeled_option,
)
from simulator.presentation import (
    comparison_frontier_display_table,
    diagnostics_display_table,
    scenario_display_table,
)
from simulator.visualizations import create_stability_chart
from ui.common import (
    render_metric_card_grid,
    render_note_card,
    render_plotly_figure,
    render_section_copy,
)


def governance_display_table(governance: PublishedGovernance) -> pd.DataFrame:
    """Return a compact provenance and evidence table for the published artifacts."""

    evidence = governance.evidence_summary
    metadata = governance.metadata
    evidence_status = (
        "No public sources registered yet"
        if int(evidence["source_count"]) == 0
        else f"{evidence['source_count']} public source(s) registered"
    )
    rows = [
        {"Field": "Declared model version", "Value": str(metadata["declared_model_version"])},
        {"Field": "Freshness status", "Value": str(governance.freshness_status)},
        {"Field": "Code fingerprint", "Value": str(metadata["code_sha256"])[:12]},
        {"Field": "Lockfile fingerprint", "Value": str(metadata["lockfile_sha256"])[:12]},
        {
            "Field": "Assumption manifest coverage",
            "Value": (
                f"{governance.manifest_counts['params']} parameters, "
                f"{governance.manifest_counts['dependencies']} dependencies, "
                f"{governance.manifest_counts['scenarios']} scenarios"
            ),
        },
        {"Field": "Public evidence status", "Value": evidence_status},
        {"Field": "Evidence artifact path", "Value": str(governance.evidence_note_path)},
        {"Field": "Frontier semantics", "Value": str(governance.frontier_semantics)},
    ]
    return pd.DataFrame(rows)


def render_stability_summary_cards(stability: dict[str, Any]) -> None:
    """Render compact stability summary cards instead of a misleading frequency bar."""

    run_count = int(stability["run_count"])
    recommendation_rows = list(stability["recommendation_frequency"])
    ev_leader_rows = list(stability["ev_leader_frequency"])
    selected_row = recommendation_rows[0] if recommendation_rows else None
    ev_leader_row = ev_leader_rows[0] if ev_leader_rows else None

    cards = [
        {
            "label": "Recommendation held",
            "value": (
                "No reruns" if selected_row is None else f"{int(selected_row['count'])}/{run_count}"
            ),
            "detail": (
                "No published-case reruns were available."
                if selected_row is None
                else f"{labeled_option(str(selected_row['selected_option']))} remained selected across the reruns."
            ),
        },
        {
            "label": "EV leader consistency",
            "value": (
                "No reruns"
                if ev_leader_row is None
                else f"{int(ev_leader_row['count'])}/{run_count}"
            ),
            "detail": (
                "No EV-leader check was available."
                if ev_leader_row is None
                else f"{labeled_option(str(ev_leader_row['ev_leader']))} led expected value in the reruns."
            ),
        },
        {
            "label": "Selected-option P05 spread",
            "value": format_eur(float(stability["selected_p05_range_eur"])),
            "detail": "Lower spread means the downside view moved less as seeds and world counts changed.",
        },
    ]
    render_metric_card_grid(cards)


def metric_dictionary_sections() -> dict[str, pd.DataFrame]:
    """Return grouped glossary tables for the app's dictionary tab."""

    return {
        "Decision rule": pd.DataFrame(
            [
                {
                    "Term": "Guardrailed expected value",
                    "Meaning": "The app first removes options that fail policy guardrails, then picks the best remaining expected value.",
                    "How to use it": "Treat it as the formal decision rule, not as a generic label for expected value.",
                },
                {
                    "Term": "Eligible option",
                    "Meaning": "An option that clears both the downside floor and the regret cap.",
                    "How to use it": "Only eligible options can win before the fallback logic is considered.",
                },
                {
                    "Term": "Downside floor",
                    "Meaning": "The minimum acceptable P05 value for an option.",
                    "How to use it": "If an option sits below this floor, its downside is judged too weak for the current policy.",
                },
                {
                    "Term": "Regret cap",
                    "Meaning": "The maximum acceptable P95 regret for an option. Regret is the gap to the best option in hindsight, and 95% of worlds stay under P95 regret.",
                    "How to use it": "If an option sits above this cap, its bad-case gap to the best action is too large for the current policy.",
                },
                {
                    "Term": "Assumption switch",
                    "Meaning": "The value of one input at which the pick changes, if this input were that value and every other input kept its range.",
                    "How to use it": "The nearest switches show which input to check before committing.",
                },
                {
                    "Term": "Policy frontier",
                    "Meaning": "The threshold movement needed before the recommendation changes.",
                    "How to use it": "Use it to see how much policy slack you have before another option becomes preferred.",
                },
            ]
        ),
        "Risk and payoff": pd.DataFrame(
            [
                {
                    "Term": "Expected value",
                    "Meaning": "The average discounted outcome across all simulated worlds.",
                    "How to use it": "The central value metric. Read it together with downside and regret.",
                },
                {
                    "Term": "Downside P05",
                    "Meaning": "The 5th percentile outcome. Ninety-five percent of simulated outcomes land above it.",
                    "How to use it": "Use it as the main downside anchor when the business cares about avoiding bad tails.",
                },
                {
                    "Term": "P95",
                    "Meaning": "The 95th percentile outcome.",
                    "How to use it": "Use it to understand upside potential, not as the main policy constraint.",
                },
                {
                    "Term": "Mean regret",
                    "Meaning": "The average gap between an option and the hindsight-best option in each world.",
                    "How to use it": "Lower is better. It ranks options the same way expected value does, so the policy caps P95 regret instead.",
                },
                {
                    "Term": "P95 regret",
                    "Meaning": "The gap to the hindsight-best option that 95% of simulated worlds stay under.",
                    "How to use it": "The regret cap reads this number. Lower is better.",
                },
            ]
        ),
        "Drivers": pd.DataFrame(
            [
                {
                    "Term": "Partial rank correlation",
                    "Meaning": "A driver score that estimates how one assumption moves the selected option after controlling for the others.",
                    "How to use it": "Size shows how closely the input moves the option's payoff. Sign shows direction: positive means more of it tends to help. It does not show what would change the pick.",
                },
                {
                    "Term": "95% CI",
                    "Meaning": "A bootstrap confidence interval around the partial rank correlation.",
                    "How to use it": "Tighter intervals mean the driver signal is more stable across resamples.",
                },
                {
                    "Term": "Delta rho",
                    "Meaning": "Descriptive: how closely a parameter moves with the payoff gap between the selected and comparison options.",
                    "How to use it": "This helps explain the diagnostic comparison, but it does not define policy.",
                },
                {
                    "Term": "Selected-vs-best-excluded payoff diagnostic",
                    "Meaning": "Descriptive: what moves the gap between the recommendation and its closest alternative.",
                    "How to use it": "Use it to understand the contest around the current decision, not to set limits.",
                },
            ]
        ),
        "Governance": pd.DataFrame(
            [
                {
                    "Term": "Published-case stability",
                    "Meaning": "A rerun check that varies seeds and world counts on the published configuration.",
                    "How to use it": "If the recommendation keeps flipping, the published case may still be too sampling-sensitive.",
                },
                {
                    "Term": "Freshness status",
                    "Meaning": "Whether the checked-in governance artifacts still match the current code, config, and dependency state.",
                    "How to use it": "A stale status is a real warning, not a cosmetic mismatch.",
                },
                {
                    "Term": "Assumption manifest",
                    "Meaning": "The traceable registry of parameter, policy, dependency, and scenario assumptions.",
                    "How to use it": "Use it to audit what was assumed, why, and by whom.",
                },
            ]
        ),
    }


def render_metric_dictionary() -> None:
    """Render the grouped metric dictionary inside the dedicated app tab."""

    dictionary_tabs = st.tabs(list(metric_dictionary_sections()))
    for tab, (_label, table) in zip(
        dictionary_tabs,
        metric_dictionary_sections().items(),
        strict=False,
    ):
        with tab:
            # st.table renders a static HTML table whose cells wrap onto new
            # lines, so the long definitions fit the page width instead of forcing
            # the horizontal scroll / truncation of the fixed-height dataframe grid.
            st.table(table.set_index("Term"))


def _render_stability_section(published_governance: PublishedGovernance) -> None:
    """Render the sampling check on the published case."""

    stability = published_governance.stability_summary
    comparison_p05_range = stability["comparison_p05_range_eur"]
    stability_caption = (
        f"Published-case reruns: {stability['run_count']} across multiple seeds and world counts. "
        f"Selected-option P05 range: {format_eur(float(stability['selected_p05_range_eur']))}."
    )
    if comparison_p05_range is not None:
        stability_caption += (
            f" Comparison-option P05 range: {format_eur(float(comparison_p05_range))}."
        )
    st.subheader("Published-case stability")
    render_section_copy(
        "A sampling check on the published configuration. Stable frequencies and narrow "
        "ranges mean the recommendation is less sensitive to Monte Carlo noise."
    )
    st.caption(stability_caption)
    render_stability_summary_cards(stability)
    render_plotly_figure(create_stability_chart(published_governance.stability_runs))


def render_reference_section(
    outputs: AppOutputs,
    scenario_metadata: dict[str, dict[str, str]],
    published_governance: PublishedGovernance,
    is_custom_config: bool,
    brief_markdown: str,
) -> None:
    """Render the reference tabs with provenance, downloads, and raw tables."""

    reference_dictionary, reference_provenance, reference_downloads = st.tabs(
        ["Metric dictionary", "Provenance and evidence", "Downloads and raw tables"]
    )

    with reference_dictionary:
        st.subheader("Metric dictionary")
        render_section_copy(
            "Check here when a term sounds technical. The key question is whether a metric "
            "drives the policy or only helps explain it."
        )
        render_metric_dictionary()

    with reference_provenance:
        st.subheader("Provenance and evidence")
        render_section_copy(
            "Links the published artifacts to the current model version, dependencies, "
            "assumption manifest and public evidence profile."
        )
        if is_custom_config:
            st.warning(
                "These provenance, evidence, freshness and stability details describe the "
                "built-in published case. This run is exploratory and isn't covered by them."
            )
        st.dataframe(
            governance_display_table(published_governance),
            width="stretch",
            hide_index=True,
        )
        render_note_card(
            "Evidence note",
            str(published_governance.evidence_summary["note"]),
        )
        _render_stability_section(published_governance)

    with reference_downloads:
        st.subheader("Board readout")
        render_section_copy(
            "The button under the call downloads the one-page decision brief as HTML. This is "
            "the same brief as Markdown."
        )
        st.download_button(
            "Decision brief (Markdown)",
            data=brief_markdown,
            file_name="decision_brief.md",
            mime="text/markdown",
            help="Paste into a doc, ticket, or wiki.",
        )

        st.subheader("Downloads")
        render_section_copy(
            "CSV downloads for outside review or further analysis. The raw tables below add the "
            "diagnostics, the second frontier and every option in every scenario."
        )
        download_left, download_middle, download_third, download_right = st.columns(4)
        with download_left:
            st.download_button(
                "Summary CSV",
                data=outputs.summary.to_csv(index=False),
                file_name="summary.csv",
                mime="text/csv",
            )
        with download_middle:
            st.download_button(
                "Diagnostics CSV",
                data=outputs.diagnostics.to_csv(index=False),
                file_name="diagnostics.csv",
                mime="text/csv",
            )
        with download_third:
            st.download_button(
                "Eligibility CSV",
                data=outputs.policy_eligibility.to_csv(index=False),
                file_name="policy_eligibility.csv",
                mime="text/csv",
            )
        with download_right:
            st.download_button(
                "Scenario CSV",
                data=outputs.scenario_results.to_csv(index=False),
                file_name="scenario_results.csv",
                mime="text/csv",
            )

        with st.expander("Raw tables", expanded=False):
            st.markdown("**Diagnostics**")
            st.dataframe(
                diagnostics_display_table(outputs.diagnostics),
                width="stretch",
                hide_index=True,
            )
            st.markdown("**Secondary comparison frontier**")
            st.dataframe(
                comparison_frontier_display_table(
                    pd.DataFrame(outputs.policy_frontier["secondary_comparison_rows"])
                ),
                width="stretch",
                hide_index=True,
            )
            st.markdown("**Scenario table**")
            st.dataframe(
                scenario_display_table(
                    outputs.scenario_results.assign(
                        scenario=outputs.scenario_results["scenario"].map(
                            lambda value: scenario_metadata[str(value)]["label"]
                        )
                    )
                ),
                width="stretch",
                hide_index=True,
            )
