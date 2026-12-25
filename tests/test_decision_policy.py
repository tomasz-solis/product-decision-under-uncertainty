"""Tests for the explicit decision-policy layer."""

from __future__ import annotations

import numpy as np
import pandas as pd

from simulator.analytics import decision_diagnostics, summarize_results
from simulator.config import AnalysisConfig, DecisionPolicyConfig
from simulator.policy import (
    build_policy_eligibility_table,
    payoff_delta_diagnostic,
    policy_frontier_analysis,
    policy_frontier_grid,
    select_recommendation,
)


def _tail_risk_worlds() -> pd.DataFrame:
    """Return 100 worlds where the EV leader carries the fatter regret tail.

    Stabilize Core pays 460k in 90 worlds and 100k in 10. Feature Extension always pays
    400k. Stabilize Core leads on expected value (424k vs 400k) but trails by 300k in
    its bad worlds, while Feature Extension never trails by more than 60k.
    """

    stabilize_core = np.array([460000.0] * 90 + [100000.0] * 10)
    return pd.DataFrame(
        {
            "do_nothing": -1000000.0,
            "stabilize_core": stabilize_core,
            "feature_extension": 400000.0,
            "new_capability": -1000000.0,
        }
    )


def test_policy_prefers_lower_tail_regret_within_tolerance_band() -> None:
    """Inside the EV tolerance band, the option with the lower P95 regret should win."""

    results = _tail_risk_worlds()
    summary = summarize_results(results)
    diagnostics = decision_diagnostics(results)
    policy = DecisionPolicyConfig(
        name="guardrailed_expected_value",
        minimum_p05_value_eur=-300000.0,
        maximum_p95_regret_eur=350000.0,
        ev_tolerance_eur=60000.0,
    )

    result = select_recommendation(summary, diagnostics, policy)

    assert result.eligible_options == ("stabilize_core", "feature_extension")
    assert result.selected_option == "feature_extension"
    assert result.binding_constraint == "ev_tolerance_then_regret"


def test_mean_regret_restates_expected_value_so_the_cap_reads_tail_regret() -> None:
    """EV plus mean regret is the same for every option, so mean regret cannot rank them."""

    results = _tail_risk_worlds()
    scored = summarize_results(results).merge(decision_diagnostics(results), on="option")

    totals = scored["mean_value_eur"] + scored["mean_regret_eur"]
    assert np.allclose(totals, totals.iloc[0])
    # Tail regret carries information the EV ranking does not: the orders disagree.
    by_ev = scored.sort_values("mean_value_eur", ascending=False)["option"].tolist()
    by_tail_regret = scored.sort_values("p95_regret_eur")["option"].tolist()
    assert by_ev[0] == "stabilize_core"
    assert by_tail_regret[0] == "feature_extension"


def test_policy_falls_back_to_highest_ev_when_guardrails_fail() -> None:
    """If nothing clears the guardrails, the policy should relax and choose the EV leader."""

    summary = pd.DataFrame(
        [
            {
                "option": "stabilize_core",
                "mean_value_eur": 500000.0,
                "median_value_eur": 480000.0,
                "p05_value_eur": -500000.0,
                "p95_value_eur": 900000.0,
            },
            {
                "option": "feature_extension",
                "mean_value_eur": 450000.0,
                "median_value_eur": 430000.0,
                "p05_value_eur": -450000.0,
                "p95_value_eur": 800000.0,
            },
        ]
    )
    diagnostics = pd.DataFrame(
        [
            {
                "option": "stabilize_core",
                "win_rate": 0.5,
                "mean_regret_eur": 50000.0,
                "median_regret_eur": 650000.0,
                "p95_regret_eur": 700000.0,
            },
            {
                "option": "feature_extension",
                "win_rate": 0.45,
                "mean_regret_eur": 100000.0,
                "median_regret_eur": 590000.0,
                "p95_regret_eur": 600000.0,
            },
        ]
    )
    policy = DecisionPolicyConfig(
        name="guardrailed_expected_value",
        minimum_p05_value_eur=-300000.0,
        maximum_p95_regret_eur=300000.0,
        ev_tolerance_eur=25000.0,
    )

    result = select_recommendation(summary, diagnostics, policy)

    assert result.selected_option == "stabilize_core"
    assert result.binding_constraint == "guardrails_relaxed"


def test_policy_marks_only_surviving_option_explicitly() -> None:
    """The policy output should explain when only one option survives guardrails."""

    summary = pd.DataFrame(
        [
            {
                "option": "do_nothing",
                "mean_value_eur": 100000.0,
                "median_value_eur": 95000.0,
                "p05_value_eur": -120000.0,
                "p95_value_eur": 250000.0,
            },
            {
                "option": "feature_extension",
                "mean_value_eur": 140000.0,
                "median_value_eur": 130000.0,
                "p05_value_eur": -520000.0,
                "p95_value_eur": 450000.0,
            },
        ]
    )
    diagnostics = pd.DataFrame(
        [
            {
                "option": "do_nothing",
                "win_rate": 0.45,
                "mean_regret_eur": 90000.0,
                "median_regret_eur": 150000.0,
                "p95_regret_eur": 180000.0,
            },
            {
                "option": "feature_extension",
                "win_rate": 0.55,
                "mean_regret_eur": 50000.0,
                "median_regret_eur": 190000.0,
                "p95_regret_eur": 220000.0,
            },
        ]
    )
    policy = DecisionPolicyConfig(
        name="guardrailed_expected_value",
        minimum_p05_value_eur=-300000.0,
        maximum_p95_regret_eur=300000.0,
        ev_tolerance_eur=25000.0,
    )

    result = select_recommendation(summary, diagnostics, policy)
    eligibility = build_policy_eligibility_table(summary, diagnostics, policy)

    assert result.selected_option == "do_nothing"
    assert result.binding_constraint == "only_option_passing_guardrails"
    assert result.eligible_option_count == 1
    assert result.best_excluded_option == "feature_extension"
    assert result.best_excluded_failure_reason == "misses_downside_floor"
    assert not bool(
        eligibility.loc[eligibility["option"] == "feature_extension", "eligible"].iloc[0]
    )


def test_payoff_delta_diagnostic_is_descriptive_not_threshold_like() -> None:
    """The payoff-delta helper should rank descriptive delta drivers only."""

    baseline_failure_rate = np.repeat(np.linspace(0.02, 0.10, 20), 20)
    extension_uptake = np.tile(np.linspace(0.10, 0.90, 20), 20)
    results = pd.DataFrame(
        {
            "baseline_failure_rate": baseline_failure_rate,
            "extension_uptake": extension_uptake,
            "stabilize_core": 150000.0 + (4000000.0 * baseline_failure_rate),
            "feature_extension": 120000.0 + (1200000.0 * extension_uptake),
            "do_nothing": -50000.0,
            "new_capability": -250000.0,
        }
    )
    analysis = AnalysisConfig(
        sensitivity_materiality_threshold_abs_spearman=0.0,
        sensitivity_max_rows_per_option=3,
        decision_boundary_top_parameters=2,
    )
    recommendation = select_recommendation(
        pd.DataFrame(
            [
                {
                    "option": "stabilize_core",
                    "mean_value_eur": 300000.0,
                    "median_value_eur": 300000.0,
                    "p05_value_eur": 0.0,
                    "p95_value_eur": 500000.0,
                },
                {
                    "option": "feature_extension",
                    "mean_value_eur": 250000.0,
                    "median_value_eur": 250000.0,
                    "p05_value_eur": 0.0,
                    "p95_value_eur": 450000.0,
                },
            ]
        ),
        pd.DataFrame(
            [
                {
                    "option": "stabilize_core",
                    "win_rate": 0.6,
                    "mean_regret_eur": 50000.0,
                    "median_regret_eur": 90000.0,
                    "p95_regret_eur": 100000.0,
                },
                {
                    "option": "feature_extension",
                    "win_rate": 0.4,
                    "mean_regret_eur": 100000.0,
                    "median_regret_eur": 110000.0,
                    "p95_regret_eur": 120000.0,
                },
            ]
        ),
        DecisionPolicyConfig(
            name="guardrailed_expected_value",
            minimum_p05_value_eur=-100000.0,
            maximum_p95_regret_eur=300000.0,
            ev_tolerance_eur=25000.0,
        ),
    )

    diagnostic = payoff_delta_diagnostic(results, recommendation, analysis)

    assert diagnostic["delta_rows"][0]["parameter"] == "extension_uptake"
    assert "observed_flip_region_low" not in diagnostic["delta_rows"][0]


def test_policy_frontier_grid_brackets_real_switching_region() -> None:
    """The full frontier should report the first actual switch, not the runner-up shortcut."""

    summary = pd.DataFrame(
        [
            {
                "option": "feature_extension",
                "mean_value_eur": 160000.0,
                "median_value_eur": 150000.0,
                "p05_value_eur": -540000.0,
                "p95_value_eur": 420000.0,
            },
            {
                "option": "do_nothing",
                "mean_value_eur": 110000.0,
                "median_value_eur": 105000.0,
                "p05_value_eur": -140000.0,
                "p95_value_eur": 240000.0,
            },
        ]
    )
    diagnostics = pd.DataFrame(
        [
            {
                "option": "feature_extension",
                "win_rate": 0.55,
                "mean_regret_eur": 50000.0,
                "median_regret_eur": 180000.0,
                "p95_regret_eur": 210000.0,
            },
            {
                "option": "do_nothing",
                "win_rate": 0.45,
                "mean_regret_eur": 100000.0,
                "median_regret_eur": 220000.0,
                "p95_regret_eur": 250000.0,
            },
        ]
    )
    policy = DecisionPolicyConfig(
        name="guardrailed_expected_value",
        minimum_p05_value_eur=-300000.0,
        maximum_p95_regret_eur=450000.0,
        ev_tolerance_eur=100000.0,
    )

    recommendation = select_recommendation(summary, diagnostics, policy)
    frontier = policy_frontier_analysis(summary, diagnostics, policy, recommendation)
    grid = policy_frontier_grid(summary, diagnostics, policy, recommendation)

    assert recommendation.selected_option == "do_nothing"
    assert frontier["frontier_rows"][0]["switching_value"] == -140000.0
    assert frontier["frontier_rows"][0]["first_switching_option"] == "feature_extension"
    assert frontier["frontier_rows"][0]["switch_type"] == "grid_bracket"
    downside_rows = grid.loc[grid["threshold_name"] == "minimum_p05_value_eur"]
    assert downside_rows["switch_from_baseline"].any()


def test_full_option_frontier_tracks_policy_runner_up_and_best_excluded_separately() -> None:
    """The frontier should distinguish the policy runner-up from the best excluded option."""

    summary = pd.DataFrame(
        [
            {
                "option": "feature_extension",
                "mean_value_eur": 130000.0,
                "median_value_eur": 125000.0,
                "p05_value_eur": -500000.0,
                "p95_value_eur": 420000.0,
            },
            {
                "option": "do_nothing",
                "mean_value_eur": 100000.0,
                "median_value_eur": 96000.0,
                "p05_value_eur": -80000.0,
                "p95_value_eur": 240000.0,
            },
            {
                "option": "stabilize_core",
                "mean_value_eur": 95000.0,
                "median_value_eur": 93000.0,
                "p05_value_eur": -90000.0,
                "p95_value_eur": 220000.0,
            },
        ]
    )
    diagnostics = pd.DataFrame(
        [
            {
                "option": "feature_extension",
                "win_rate": 0.50,
                "mean_regret_eur": 50000.0,
                "median_regret_eur": 82000.0,
                "p95_regret_eur": 85000.0,
            },
            {
                "option": "do_nothing",
                "win_rate": 0.30,
                "mean_regret_eur": 80000.0,
                "median_regret_eur": 48000.0,
                "p95_regret_eur": 50000.0,
            },
            {
                "option": "stabilize_core",
                "win_rate": 0.20,
                "mean_regret_eur": 85000.0,
                "median_regret_eur": 29000.0,
                "p95_regret_eur": 30000.0,
            },
        ]
    )
    policy = DecisionPolicyConfig(
        name="guardrailed_expected_value",
        minimum_p05_value_eur=-150000.0,
        maximum_p95_regret_eur=60000.0,
        ev_tolerance_eur=10000.0,
    )

    recommendation = select_recommendation(summary, diagnostics, policy)
    frontier = policy_frontier_analysis(summary, diagnostics, policy, recommendation)

    assert recommendation.selected_option == "stabilize_core"
    assert recommendation.policy_runner_up == "do_nothing"
    assert recommendation.best_excluded_option == "feature_extension"
    assert frontier["frontier_rows"][0]["first_switching_option"] == "do_nothing"
    assert frontier["secondary_comparison_rows"][2]["switching_value"] == 5000.0


def test_policy_frontier_grids_respect_non_negative_threshold_domains() -> None:
    """Regret-cap and EV-tolerance sweeps should never cross below zero."""

    summary = pd.DataFrame(
        [
            {
                "option": "do_nothing",
                "mean_value_eur": 1000.0,
                "median_value_eur": 1000.0,
                "p05_value_eur": 1000.0,
                "p95_value_eur": 1000.0,
            },
            {
                "option": "stabilize_core",
                "mean_value_eur": 700.0,
                "median_value_eur": 700.0,
                "p05_value_eur": 800.0,
                "p95_value_eur": 700.0,
            },
        ]
    )
    diagnostics = pd.DataFrame(
        [
            {
                "option": "do_nothing",
                "win_rate": 0.6,
                "mean_regret_eur": 50000.0,
                "median_regret_eur": 250.0,
                "p95_regret_eur": 250.0,
            },
            {
                "option": "stabilize_core",
                "win_rate": 0.4,
                "mean_regret_eur": 50300.0,
                "median_regret_eur": 50.0,
                "p95_regret_eur": 50.0,
            },
        ]
    )
    policy = DecisionPolicyConfig(
        name="guardrailed_expected_value",
        minimum_p05_value_eur=0.0,
        maximum_p95_regret_eur=100.0,
        ev_tolerance_eur=100.0,
    )

    recommendation = select_recommendation(summary, diagnostics, policy)
    grid = policy_frontier_grid(summary, diagnostics, policy, recommendation)

    regret_rows = grid.loc[grid["threshold_name"] == "maximum_p95_regret_eur"]
    tolerance_rows = grid.loc[grid["threshold_name"] == "ev_tolerance_eur"]
    assert regret_rows["tested_value"].min() >= 0.0
    assert tolerance_rows["tested_value"].min() >= 0.0
