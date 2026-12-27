"""Run settings and guardrails."""

from __future__ import annotations

from typing import Any

import streamlit as st

from simulator.config import (
    MAX_N_WORLDS,
    DecisionPolicyConfig,
    get_scenario_metadata,
    get_seed,
    get_simulation_settings,
)


def render_sidebar(
    cfg: dict[str, Any],
    default_policy: DecisionPolicyConfig,
) -> tuple[int, int, str, DecisionPolicyConfig]:
    """Render the sidebar controls and return the selected run settings and policy."""

    simulation = get_simulation_settings(cfg)
    scenario_metadata = get_scenario_metadata(cfg)
    scenario_names = list(scenario_metadata)

    with st.sidebar:
        st.header("Run settings")
        worlds_value = int(simulation["n_worlds"])
        seed_value = int(get_seed(cfg))
        n_worlds = st.number_input(
            "Simulation runs",
            min_value=min(1_000, worlds_value),
            max_value=MAX_N_WORLDS,
            value=worlds_value,
            step=1_000,
        )
        seed = st.number_input(
            "Seed",
            min_value=min(0, seed_value),
            max_value=max(10_000_000, seed_value),
            value=seed_value,
            step=1,
        )
        scenario = st.selectbox(
            "Scenario",
            options=scenario_names,
            index=scenario_names.index(simulation["scenario"]),
            format_func=lambda key: scenario_metadata[key]["label"],
        )
        st.caption(scenario_metadata[scenario]["description"])

        st.markdown("**Policy guardrails**")
        st.caption(
            "These set the team's risk tolerance. Move them to see what would change the call; "
            "the recommendation, charts and frontier update live."
        )
        floor_value = float(default_policy.minimum_p05_value_eur)
        regret_value = float(default_policy.maximum_p95_regret_eur)
        tolerance_value = float(default_policy.ev_tolerance_eur)
        floor_lo, floor_hi = guardrail_widget_bounds(floor_value, -2_000_000.0, 0.0)
        regret_lo, regret_hi = guardrail_widget_bounds(regret_value, 0.0, 2_000_000.0)
        tolerance_lo, tolerance_hi = guardrail_widget_bounds(tolerance_value, 0.0, 1_000_000.0)
        minimum_p05_value_eur = st.number_input(
            "Downside floor: keep P05 at or above (EUR)",
            min_value=floor_lo,
            max_value=floor_hi,
            value=floor_value,
            step=25_000.0,
        )
        maximum_p95_regret_eur = st.number_input(
            "Regret cap: keep P95 regret at or below (EUR)",
            min_value=regret_lo,
            max_value=regret_hi,
            value=regret_value,
            step=25_000.0,
        )
        ev_tolerance_eur = st.number_input(
            "EV tolerance band (EUR)",
            min_value=tolerance_lo,
            max_value=tolerance_hi,
            value=tolerance_value,
            step=10_000.0,
        )

    selected_policy = DecisionPolicyConfig(
        name=default_policy.name,
        minimum_p05_value_eur=float(minimum_p05_value_eur),
        maximum_p95_regret_eur=float(maximum_p95_regret_eur),
        ev_tolerance_eur=float(ev_tolerance_eur),
    )
    return int(n_worlds), int(seed), str(scenario), selected_policy


def guardrail_widget_bounds(value: float, floor: float, ceil: float) -> tuple[float, float]:
    """Widen ``[floor, ceil]`` so a validated config value is always inside the slider.

    ``validate_config`` accepts policy values beyond the default widget ranges (e.g. a
    positive downside floor, or an unusually large regret cap), so seeding a
    ``number_input`` with such a value would make Streamlit raise outside the upload
    try/except. Widening the bounds to include the value removes that crash class for any
    config the engine accepts, from any source, without clamping (mis-stating) the value.
    """

    return (min(floor, value), max(ceil, value))
