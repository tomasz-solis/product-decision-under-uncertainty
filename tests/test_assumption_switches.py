"""Tests for the search that finds which input values change the pick."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from simulator.assumption_switches import (
    AssumptionPoint,
    assumption_grid,
    assumption_switches,
)
from simulator.config import DecisionPolicyConfig, get_decision_policy, load_config
from simulator.policy import pick_option, select_recommendation
from simulator.project_paths import CONFIG_PATH
from simulator.simulation import OPTION_COLUMNS


def _policy(floor: float, cap: float, tolerance: float = 0.0) -> DecisionPolicyConfig:
    return DecisionPolicyConfig(
        name="guardrailed_expected_value",
        minimum_p05_value_eur=floor,
        maximum_p95_regret_eur=cap,
        ev_tolerance_eur=tolerance,
    )


def _line(values: list[float], expected_value: dict[float, tuple[float, ...]]) -> list:
    """Return a grid for one input whose options always clear or always miss the limits."""

    return [
        AssumptionPoint(
            parameter="input",
            value=value,
            typical_value=5.0,
            expected_value=expected_value[value],
            p05_value=(0.0,) * 4,
            p95_regret=(0.0,) * 4,
        )
        for value in values
    ]


def test_pick_option_matches_the_published_policy_code() -> None:
    """The fast pick used in sweeps must equal select_recommendation on any figures."""

    rng = np.random.default_rng(7)
    reasons = set()
    for _ in range(400):
        ev, p05, regret = (rng.normal(0.0, 100.0, 4), rng.normal(-50.0, 100.0, 4), None)
        regret = rng.uniform(0.0, 300.0, 4)
        policy = _policy(rng.normal(-50.0, 80.0), rng.uniform(0.0, 300.0), rng.uniform(0.0, 80.0))
        summary = pd.DataFrame(
            {
                "option": OPTION_COLUMNS,
                "mean_value_eur": ev,
                "p05_value_eur": p05,
                "median_value_eur": ev,
                "p95_value_eur": ev + 100.0,
            }
        )
        diagnostics = pd.DataFrame(
            {
                "option": OPTION_COLUMNS,
                "win_rate": 0.25,
                "mean_regret_eur": regret / 2.0,
                "median_regret_eur": regret / 2.0,
                "p95_regret_eur": regret,
            }
        )
        full = select_recommendation(summary, diagnostics, policy)
        index, reason = pick_option(ev.tolist(), p05.tolist(), regret.tolist(), policy)
        assert (OPTION_COLUMNS[index], reason) == (
            full.selected_option,
            full.selected_reason_type,
        )
        reasons.add(reason)
    assert len(reasons) == 4  # the random cases reached every branch


def test_switch_point_is_found_where_two_options_cross() -> None:
    """Option 1 is worth the input's value and option 2 is worth 7, so they cross at 7."""

    values = [0.0, 5.0, 10.0]
    grid = _line(values, {value: (0.0, 10.0 - value, 7.0 - 4.0, 0.0) for value in values})
    rows = assumption_switches(grid, _policy(-1.0, 1.0), OPTION_COLUMNS[1])

    assert len(rows) == 1
    assert rows[0]["direction"] == "higher"
    assert rows[0]["switch_option"] == OPTION_COLUMNS[2]
    # 10 - x falls below 3 at x = 7. The search reports the next tested value, 5/8 apart.
    assert 7.0 <= rows[0]["switch_value"] <= 7.0 + 5.0 / 8.0
    assert rows[0]["share_of_range"] == pytest.approx((rows[0]["switch_value"] - 5.0) / 10.0)


def test_confirming_the_typical_value_is_one_row() -> None:
    """If certainty alone changes the pick, say so once instead of in both directions."""

    values = [0.0, 5.0, 10.0]
    grid = _line(values, {value: (0.0, 50.0, 7.0, 0.0) for value in values})
    rows = assumption_switches(grid, _policy(-1.0, 1.0), OPTION_COLUMNS[2])
    assert [(row["direction"], row["switch_option"]) for row in rows] == [
        ("typical", OPTION_COLUMNS[1])
    ]
    assert rows[0]["switch_value"] == 5.0


def test_no_switch_when_the_pick_leads_everywhere() -> None:
    """An option that always leads gives an empty table, not a made-up row."""

    values = [0.0, 5.0, 10.0]
    grid = _line(values, {value: (0.0, 50.0 + value, 7.0, 0.0) for value in values})
    assert assumption_switches(grid, _policy(-1.0, 1.0), OPTION_COLUMNS[1]) == []


def test_published_case_switches_hold_when_the_simulator_reruns_them() -> None:
    """Holding uptake just past the switch must really change the pick, and before it must not."""

    policy = get_decision_policy(load_config(CONFIG_PATH))
    grid = [
        point for point in assumption_grid(CONFIG_PATH) if point.parameter == "extension_uptake"
    ]
    rows = assumption_switches(grid, policy, "stabilize_core")

    assert rows[0]["switch_option"] == "feature_extension"
    assert 0.30 < rows[0]["switch_value"] < 0.36
    picks = {
        round(point.value, 3): OPTION_COLUMNS[
            pick_option(point.expected_value, point.p05_value, point.p95_regret, policy)[0]
        ]
        for point in grid
    }
    assert picks[0.3] == "stabilize_core"
    assert picks[0.35] == "feature_extension"
