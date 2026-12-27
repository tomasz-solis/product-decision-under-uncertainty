"""Top of the page: the call, and what would change it."""

from __future__ import annotations

import html
from typing import Any, TypedDict

import streamlit as st
from streamlit.delta_generator import DeltaGenerator

from simulator.app_state import AppOutputs, PublishedGovernance
from simulator.assumption_switches import AssumptionSwitchRow
from simulator.config import (
    DecisionPolicyConfig,
    get_decision_policy,
    get_declared_model_version,
    get_scenario_metadata,
    get_seed,
    get_simulation_settings,
    load_config,
)
from simulator.output_utils import (
    build_run_context,
    format_eur_compact,
    labeled_option,
)
from simulator.presentation import (
    call_statement,
    change_the_call_rows,
    value_of_information_note,
)
from simulator.project_paths import CONFIG_PATH
from ui.common import format_guardrails, render_section_copy


class SelectedOptionSnapshot(TypedDict):
    """Typed summary of the currently selected option's core decision metrics."""

    option: str
    label: str
    mean_value_eur: float
    p05_value_eur: float
    p95_regret_eur: float
    downside_slack_eur: float
    regret_slack_eur: float


def published_case_caption() -> str:
    """Caption distinguishing the published run from interactive reruns."""

    return (
        "The checked-in markdown artifacts come from the default scenario and the "
        "default run settings."
    )


def governance_warning_message(governance: PublishedGovernance) -> str | None:
    """Return the governance freshness banner text, if the app should show one."""

    if governance.freshness_status in {"stale", "unknown"}:
        return governance.freshness_message
    return None


def _selected_option_snapshot(outputs: AppOutputs) -> SelectedOptionSnapshot:
    """Return the selected option's main summary, regret, and guardrail metrics."""

    selected_option = outputs.recommendation.selected_option
    summary_row = outputs.summary.set_index("option").loc[selected_option]
    diagnostics_row = outputs.diagnostics.set_index("option").loc[selected_option]
    eligibility_row = outputs.policy_eligibility.set_index("option").loc[selected_option]
    return {
        "option": selected_option,
        "label": labeled_option(selected_option),
        "mean_value_eur": float(summary_row["mean_value_eur"]),
        "p05_value_eur": float(summary_row["p05_value_eur"]),
        "p95_regret_eur": float(diagnostics_row["p95_regret_eur"]),
        "downside_slack_eur": float(eligibility_row["downside_slack_eur"]),
        "regret_slack_eur": float(eligibility_row["regret_slack_eur"]),
    }


def show_governance_warning(governance: PublishedGovernance) -> None:
    """Render the freshness banner for the published governance bundle."""

    warning_message = governance_warning_message(governance)
    if warning_message is None:
        return
    if governance.freshness_status == "stale":
        st.warning(warning_message)
    else:
        st.info(warning_message)


def render_run_summary(
    cfg: dict[str, Any],
    *,
    scenario: str,
    seed: int,
    n_worlds: int,
    selected_policy: DecisionPolicyConfig,
    is_custom_config: bool,
) -> None:
    """Render whether this run is the published case: same config, settings and guardrails."""

    published_cfg = load_config(CONFIG_PATH)
    simulation = get_simulation_settings(published_cfg)
    published_scenario = str(simulation["scenario"])
    run_context = build_run_context(
        selected_settings={
            "scenario": scenario,
            "scenario_label": str(get_scenario_metadata(cfg)[scenario]["label"]),
            "seed": int(seed),
            "n_worlds": int(n_worlds),
            "guardrails": format_guardrails(selected_policy),
            "inputs": "your config" if is_custom_config else "the built-in config",
        },
        published_settings={
            "scenario": published_scenario,
            "scenario_label": str(
                get_scenario_metadata(published_cfg)[published_scenario]["label"]
            ),
            "seed": int(get_seed(published_cfg)),
            "n_worlds": int(simulation["n_worlds"]),
            "guardrails": format_guardrails(get_decision_policy(published_cfg)),
            "inputs": "the built-in config",
        },
    )
    st.caption(published_case_caption())
    st.caption(f"{run_context['heading']}. {run_context['detail']}")
    if not bool(run_context["matches_published"]):
        st.caption(str(run_context["note"]))


def render_masthead(cfg: dict[str, Any], *, scenario_label: str, seed: int, n_worlds: int) -> None:
    """Render the one-line masthead: the Lab, this app, and the run settings in mono."""

    settings = [
        scenario_label,
        f"{n_worlds:,} worlds",
        f"Seed {seed}",
        f"Model {get_declared_model_version(cfg)}",
    ]
    items = "".join(f"<span>{html.escape(item)}</span>" for item in settings)
    st.markdown(
        "<header class='lab-masthead'>"
        "<p class='lab-masthead__name'><strong>Product Decision Lab</strong>"
        "<span>Decision under uncertainty</span></p>"
        f"<p class='lab-masthead__run'>{items}</p>"
        "</header>",
        unsafe_allow_html=True,
    )


def render_call_header(
    outputs: AppOutputs, decision_policy: DecisionPolicyConfig
) -> DeltaGenerator:
    """Render the call as the headline, the one marked gap, and the three ruled figures.

    Returns the column beside the caption, where the brief download goes once it exists.
    """

    snapshot = _selected_option_snapshot(outputs)
    before, marked, after = call_statement(
        outputs.recommendation.selected_reason_type,
        snapshot["downside_slack_eur"],
        snapshot["regret_slack_eur"],
    )
    figures = [
        ("Expected value", "average outcome", snapshot["mean_value_eur"]),
        (
            "Bad case",
            f"5th percentile, floor {format_eur_compact(decision_policy.minimum_p05_value_eur)}",
            snapshot["p05_value_eur"],
        ),
        (
            "Regret in a bad case",
            f"95th percentile, cap {format_eur_compact(decision_policy.maximum_p95_regret_eur)}",
            snapshot["p95_regret_eur"],
        ),
    ]
    rows = "".join(
        "<div>"
        f"<dt>{html.escape(label)}"
        + (f"<span>{html.escape(limit)}</span>" if limit else "")
        + f"</dt><dd>{html.escape(format_eur_compact(value))}</dd></div>"
        for label, limit, value in figures
    )
    st.markdown(
        "<section class='lab-call'>"
        f"<h1 class='lab-call__headline'>{html.escape(str(snapshot['label']))}</h1>"
        "<div class='lab-call__body'>"
        f"<p class='lab-call__statement'>{html.escape(before)}"
        f"<mark class='lab-mark'>{html.escape(marked)}</mark>{html.escape(after)}</p>"
        f"<dl class='lab-figures'>{rows}</dl>"
        "</div></section>",
        unsafe_allow_html=True,
    )
    caption_column, brief_column = st.columns([3, 1])
    caption_column.caption(
        "Figures count changes from today, so they compare the investments. They leave out the "
        "money the checkout already loses to failures."
    )
    return brief_column


def render_change_the_call(outputs: AppOutputs, switches: list[AssumptionSwitchRow]) -> None:
    """Render the nearest assumption switches and the limits that would change the pick."""

    st.subheader("What would change the call")
    render_section_copy(
        "First, the assumptions. Each row says: if this input were X and every other input "
        "kept its range, the call would change. At most three are here, nearest first. The rest "
        "are in the Limits and assumptions tab. Then your own limits, and how far each would "
        "have to move."
    )
    if not switches:
        st.caption("No single input changes the pick anywhere in its range.")
    group_titles = {"assumption": "If one input were different", "limit": "If you moved your limit"}
    current_group = ""
    rows_markup = []
    for row in change_the_call_rows(outputs.policy_frontier["frontier_rows"], switches):
        if row["group"] != current_group:
            current_group = row["group"]
            rows_markup.append(
                "<tr class='lab-group'><th scope='colgroup' colspan='4'>"
                f"{html.escape(group_titles[current_group])}</th></tr>"
            )
        becomes_class = "lab-quiet" if row["becomes"] == "No change" else "lab-strong"
        why = f"<span class='lab-why'>{html.escape(row['why'])}</span>" if row["why"] else ""
        rows_markup.append(
            "<tr>"
            f"<th scope='row'>{html.escape(row['setting'])}</th>"
            f"<td class='lab-num' data-label='Now'>{html.escape(row['from'])}</td>"
            f"<td class='lab-num' data-label='Changes at'>{html.escape(row['to'])}</td>"
            f"<td class='{becomes_class}' data-label='The call becomes'>"
            f"{html.escape(row['becomes'])}{why}</td>"
            "</tr>"
        )
    body = "".join(rows_markup)
    st.markdown(
        "<div class='lab-table-wrap'><table class='lab-table'><thead><tr>"
        "<th scope='col'>Input or limit</th><th scope='col'>Now</th>"
        "<th scope='col'>Changes at</th><th scope='col'>The call becomes</th>"
        f"</tr></thead><tbody>{body}</tbody></table></div>",
        unsafe_allow_html=True,
    )
    note = value_of_information_note(
        outputs.value_of_information, outputs.recommendation.selected_option
    )
    if note is not None:
        st.caption(note)
