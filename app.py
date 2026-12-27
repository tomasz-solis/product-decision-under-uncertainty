"""Streamlit app for exploring the Product Decision Under Uncertainty case study."""

from __future__ import annotations

import streamlit as st

from simulator.assumption_switches import assumption_switches
from simulator.config import (
    get_analysis_settings,
    get_decision_policy,
    get_scenario_metadata,
    load_config,
)
from ui.brief import build_decision_brief
from ui.call import (
    render_call_header,
    render_change_the_call,
    render_masthead,
    render_run_summary,
    show_governance_warning,
)
from ui.common import inject_app_styles
from ui.compute import (
    build_current_metadata,
    compute_assumption_grid,
    compute_outputs,
    load_published_governance,
)
from ui.data_source import overridden_input_labels, resolve_data_source
from ui.drivers import render_analysis_section
from ui.limits import render_policy_section
from ui.payoffs import render_payoffs_section
from ui.reference import render_reference_section
from ui.sidebar import render_sidebar


def render_app() -> None:
    """Entry point for the Streamlit interface."""

    st.set_page_config(page_title="Product Decision Under Uncertainty", layout="wide")
    inject_app_styles()
    config_path, config_key, config_error = resolve_data_source()
    is_custom_config = config_key != "default"
    cfg = load_config(config_path)
    analysis = get_analysis_settings(cfg)
    default_policy = get_decision_policy(cfg)
    scenario_metadata = get_scenario_metadata(cfg)
    published_governance = load_published_governance()

    n_worlds, seed, scenario, selected_policy = render_sidebar(cfg, default_policy)
    render_masthead(
        cfg,
        scenario_label=str(scenario_metadata[scenario]["label"]),
        seed=seed,
        n_worlds=n_worlds,
    )
    show_governance_warning(published_governance)
    if config_error is not None:
        st.warning(config_error)
    proxy_active = config_error is None and bool(st.session_state.get("_pduu_use_evidence"))
    overridden = overridden_input_labels(cfg, scenario)
    if proxy_active and not overridden:
        st.info(
            "Illustration: the typical checkout failure rate comes from a public proxy, an HM "
            "Land Registry service. Its range and every other input are unchanged."
        )
    if is_custom_config and not proxy_active:
        st.info(
            "Running your config. Inputs come from it and were not checked against any evidence. "
            "The provenance and freshness panels describe the built-in case, not this run."
        )
    elif not is_custom_config:
        st.caption("Inputs are synthetic: set by judgment, with the reason for each recorded.")
    if is_custom_config and overridden:
        st.warning(
            f"The {scenario_metadata[scenario]['label']} scenario sets its own values for "
            f"{', '.join(overridden)}. The values you chose are not used in this view."
        )

    with st.spinner(f"Running {n_worlds:,} worlds. The first run takes a few seconds."):
        outputs = compute_outputs(
            str(config_path),
            n_worlds,
            seed,
            scenario,
            selected_policy.minimum_p05_value_eur,
            selected_policy.maximum_p95_regret_eur,
            selected_policy.ev_tolerance_eur,
        )
    current_metadata = build_current_metadata(
        cfg,
        n_worlds=n_worlds,
        seed=seed,
        scenario=scenario,
        scenario_metadata=scenario_metadata,
        outputs=outputs,
    )

    brief_column = render_call_header(outputs, selected_policy)
    with st.spinner("Testing each input for the value that would change the call."):
        grid = compute_assumption_grid(str(config_path), n_worlds, seed, scenario)
    switches = assumption_switches(grid, selected_policy, outputs.recommendation.selected_option)
    render_change_the_call(outputs, switches)
    render_run_summary(
        cfg,
        scenario=scenario,
        seed=seed,
        n_worlds=n_worlds,
        selected_policy=selected_policy,
        is_custom_config=is_custom_config,
    )
    brief_markdown, brief_html = build_decision_brief(
        outputs, current_metadata, selected_policy, switches
    )
    brief_column.download_button(
        "Decision brief (HTML)",
        data=brief_html,
        file_name="decision_brief.html",
        mime="text/html",
        help="Open in a browser and print to PDF for a slide-ready one-pager.",
    )
    payoffs_tab, limits_tab, drivers_tab, reference_tab = st.tabs(
        ["Payoffs", "Limits and assumptions", "Drivers (descriptive)", "Reference"]
    )
    with payoffs_tab:
        render_payoffs_section(outputs, scenario_metadata)
    with limits_tab:
        render_policy_section(outputs, selected_policy, switches)
    with drivers_tab:
        render_analysis_section(outputs, analysis)
    with reference_tab:
        render_reference_section(
            outputs, scenario_metadata, published_governance, is_custom_config, brief_markdown
        )


if __name__ == "__main__":
    render_app()
