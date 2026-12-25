"""Tests for the decision-rule comparison on worlds with known answers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from simulator.analytics import decision_diagnostics, summarize_results
from simulator.config import DecisionPolicyConfig
from simulator.decision_rules import (
    certainty_equivalent,
    conditional_value_at_risk,
    decision_rule_comparison,
)
from simulator.policy import RecommendationResult, select_recommendation


def _recommend(results: pd.DataFrame) -> RecommendationResult:
    """Return the guardrail-policy pick for one results frame."""

    policy = DecisionPolicyConfig(
        name="guardrailed_expected_value",
        minimum_p05_value_eur=-300000.0,
        maximum_p95_regret_eur=350000.0,
        ev_tolerance_eur=0.0,
    )
    return select_recommendation(summarize_results(results), decision_diagnostics(results), policy)


def _tail_risk_worlds() -> pd.DataFrame:
    """Stabilize Core leads on EV (424k vs 400k) but pays 100k in 10 of 100 worlds."""

    return pd.DataFrame(
        {
            "do_nothing": -1000000.0,
            "stabilize_core": np.array([460000.0] * 90 + [100000.0] * 10),
            "feature_extension": 400000.0,
            "new_capability": -1000000.0,
        }
    )


def _dominant_worlds() -> pd.DataFrame:
    """Stabilize Core beats every other option in every world."""

    return pd.DataFrame(
        {
            "do_nothing": np.linspace(-200000.0, -100000.0, 100),
            "stabilize_core": np.linspace(300000.0, 500000.0, 100),
            "feature_extension": np.linspace(100000.0, 200000.0, 100),
            "new_capability": np.linspace(-900000.0, -800000.0, 100),
        }
    )


def test_cvar_is_the_mean_of_the_worst_tail() -> None:
    """CVaR 5% of 100 evenly spaced payoffs is the mean of the five lowest."""

    values = np.arange(1.0, 101.0)
    assert conditional_value_at_risk(values, 0.05) == pytest.approx(
        np.mean([1, 2, 3, 4, 5]), abs=0.6
    )


def test_certainty_equivalent_bounds_and_scale() -> None:
    """A sure payoff is its own certainty equivalent, and risk never adds value."""

    assert certainty_equivalent(np.full(50, 250000.0), 100000.0) == pytest.approx(250000.0)

    risky = np.array([1e9, -1e9])  # large enough to overflow a naive exp
    cautious = certainty_equivalent(risky, 1e6)
    near_neutral = certainty_equivalent(risky, 1e14)
    assert np.isfinite(cautious)
    assert cautious < near_neutral <= float(risky.mean()) + 1.0
    with pytest.raises(ValueError, match="positive"):
        certainty_equivalent(risky, 0.0)


def test_rules_disagree_when_the_ev_leader_carries_the_tail() -> None:
    """Risk-averse rules should leave the EV leader, each at a known point."""

    results = _tail_risk_worlds()
    comparison = decision_rule_comparison(results, _recommend(results), np.zeros(len(results)))
    rows = {row["rule"]: row["against_today"] for row in comparison["rows"]}

    assert rows["expected_value"]["selected_option"] == "stabilize_core"
    assert rows["lowest_tail_regret"]["selected_option"] == "feature_extension"
    assert rows["highest_bad_case"]["selected_option"] == "feature_extension"
    # 424k - 324k * weight falls below 400k once the weight passes 24/324 = 0.074.
    assert rows["mean_cvar_blend"]["switch_value"] == pytest.approx(0.08)
    assert rows["mean_cvar_blend"]["switch_option"] == "feature_extension"
    assert rows["certainty_equivalent"]["switch_option"] == "feature_extension"
    switch_tolerance = rows["certainty_equivalent"]["switch_value"]
    assert switch_tolerance is not None
    stabilize = results["stabilize_core"].to_numpy()
    assert certainty_equivalent(stabilize, switch_tolerance) < 400000.0
    assert certainty_equivalent(stabilize, switch_tolerance * 1.5) > 400000.0
    # With nothing carried, both bases are the same question.
    for row in comparison["rows"]:
        assert row["against_today"] == row["total_exposure"]


def test_a_dominant_option_never_switches() -> None:
    """An option that wins in every world should win under every rule, on both bases."""

    results = _dominant_worlds()
    carried = np.linspace(1_000_000.0, 3_000_000.0, len(results))
    comparison = decision_rule_comparison(results, _recommend(results), carried)
    for row in comparison["rows"]:
        for pick in (row["against_today"], row["total_exposure"]):
            assert pick["selected_option"] == "stabilize_core"
            assert pick["switch_value"] is None
            assert pick["switch_option"] is None


def test_carried_losses_change_the_bad_case_but_not_expected_value_or_regret() -> None:
    """An option that pays off when today's losses are high is safer once they count."""

    carried = np.linspace(0.0, 1_000_000.0, 101)
    results = pd.DataFrame(
        {
            "do_nothing": np.zeros(101),
            "stabilize_core": 0.8 * carried - 300_000.0,
            "feature_extension": -500_000.0,
            "new_capability": -900_000.0,
        }
    )
    comparison = decision_rule_comparison(results, _recommend(results), carried)
    rows = {row["rule"]: row for row in comparison["rows"]}

    for rule in ("expected_value", "lowest_tail_regret"):
        assert rows[rule]["against_today"] == rows[rule]["total_exposure"]
    assert rows["highest_bad_case"]["against_today"]["selected_option"] == "do_nothing"
    assert rows["highest_bad_case"]["total_exposure"]["selected_option"] == "stabilize_core"
