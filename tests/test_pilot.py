"""Tests for pricing an imperfect pilot.

The frame is small enough to check by hand: ``share`` decides which of two options is
better, and the other two options never win.
"""

from __future__ import annotations

from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

from simulator.analytics import (
    OPTION_COLUMNS,
    decision_diagnostics,
    summarize_results,
    value_of_information,
)
from simulator.config import DecisionPolicyConfig, get_decision_policy, load_config
from simulator.pilot import Pilot, pilot_value
from simulator.policy import select_recommendation
from simulator.simulation import run_simulation

NO_LIMITS = DecisionPolicyConfig(
    name="expected_value",
    minimum_p05_value_eur=-1e12,
    maximum_p95_regret_eur=1e12,
    ev_tolerance_eur=0.0,
)


@pytest.fixture(scope="module")
def worlds() -> pd.DataFrame:
    """Stabilize Core leads on average; Feature Extension wins when ``share`` is above 0.6."""

    share = np.linspace(0.0, 1.0, 2001)
    return pd.DataFrame(
        {
            "share": share,
            "unrelated": np.random.default_rng(0).random(len(share)),
            "do_nothing": -1000.0,
            "stabilize_core": 60.0,
            "feature_extension": 100.0 * share,
            "new_capability": -1000.0,
        }
    )


def test_a_near_perfect_pilot_reaches_the_ceiling(worlds: pd.DataFrame) -> None:
    """With no error left, the gain is the mean of max(0, 100u - 60), which is 8."""

    result = pilot_value(worlds, "share", Pilot(10_000_000, 0.0), NO_LIMITS)

    assert result.gain_eur == pytest.approx(8.0, rel=0.01)
    ceiling = value_of_information(worlds)["evppi_rows"][0]["evppi_eur"]
    assert result.gain_eur == pytest.approx(ceiling, rel=0.02)
    assert result.current_pick == "stabilize_core"
    assert result.switch_probability == pytest.approx(0.4, abs=0.01)
    assert result.switch_reading == pytest.approx(0.6, abs=0.01)


def test_the_rollout_gap_limits_what_more_users_can_buy(worlds: pd.DataFrame) -> None:
    """Fifty times more users can't make up for a pilot that misses the rollout."""

    small_loose = pilot_value(worlds, "share", Pilot(400, 0.30), NO_LIMITS).gain_eur
    big_loose = pilot_value(worlds, "share", Pilot(20_000, 0.30), NO_LIMITS).gain_eur
    small_tight = pilot_value(worlds, "share", Pilot(400, 0.05), NO_LIMITS).gain_eur

    assert 0.0 < small_loose <= big_loose < small_tight < 8.0
    assert big_loose - small_loose < 0.1 * (small_tight - small_loose)


def test_an_unrelated_input_is_worth_nothing_to_pilot(worlds: pd.DataFrame) -> None:
    """Reading an input that doesn't affect the options can't improve the pick."""

    result = pilot_value(worlds, "unrelated", Pilot(400, 0.05), NO_LIMITS)

    assert result.gain_eur == pytest.approx(0.0, abs=0.1)


def test_a_flattered_reading_can_be_worse_than_no_pilot(worlds: pd.DataFrame) -> None:
    """The team trusts the reading, so a hidden lift buys the wrong option."""

    honest = pilot_value(worlds, "share", Pilot(400, 0.05), NO_LIMITS)
    flattered = pilot_value(worlds, "share", Pilot(400, 0.05, unseen_lift=0.5), NO_LIMITS)

    assert flattered.gain_eur < 0.0 < honest.gain_eur
    assert flattered.switch_reading == pytest.approx(honest.switch_reading, abs=0.02)


def test_waiting_comes_off_the_gain(worlds: pd.DataFrame) -> None:
    """If every option loses 5 while the pilot runs, the gain falls by exactly 5."""

    later = worlds.copy()
    later[OPTION_COLUMNS] -= 5.0
    pilot = Pilot(400, 0.05)

    now = pilot_value(worlds, "share", pilot, NO_LIMITS).gain_eur
    paused = pilot_value(worlds, "share", pilot, NO_LIMITS, payoffs_after_pilot=later).gain_eur

    assert paused == pytest.approx(now - 5.0)


def test_readings_that_change_the_pick_overstate_the_truth(worlds: pd.DataFrame) -> None:
    """High readings are part luck, so the truth behind them is lower on average."""

    result = pilot_value(worlds, "share", Pilot(400, 0.20), NO_LIMITS)

    assert result.mean_reading_if_switched is not None
    assert result.mean_truth_if_switched is not None
    assert result.mean_truth_if_switched < result.mean_reading_if_switched


def test_the_pick_after_the_pilot_follows_the_guardrails(worlds: pd.DataFrame) -> None:
    """An option that loses in one world in five never clears the floor, however high it reads."""

    risky = worlds.assign(
        feature_extension=np.where(np.arange(len(worlds)) % 5 == 0, -100.0, 190 * worlds["share"])
    )
    floor_at_zero = DecisionPolicyConfig("floor", 0.0, 1e12, 0.0)
    pilot = Pilot(400, 0.05)

    assert pilot_value(risky, "share", pilot, NO_LIMITS).switch_probability > 0.3
    result = pilot_value(risky, "share", pilot, floor_at_zero)
    assert result.switch_probability == 0.0
    assert result.switch_reading is None
    assert result.gain_eur == pytest.approx(0.0, abs=1e-9)


def test_the_switch_reading_is_a_single_threshold(worlds: pd.DataFrame) -> None:
    """Every reading above it changes the pick, so its upper tail is the switch probability."""

    result = pilot_value(worlds, "share", Pilot(400, 0.10), NO_LIMITS)

    assert result.switch_reading is not None
    share = worlds["share"].to_numpy()
    spread = np.sqrt(share * (1 - share) / 400 + 0.10**2)
    above = [1 - NormalDist().cdf(z) for z in (result.switch_reading - share) / spread]
    assert result.switch_probability == pytest.approx(float(np.mean(above)), abs=0.01)


def test_no_switch_reading_when_low_readings_change_the_pick(worlds: pd.DataFrame) -> None:
    """The edge of the grid is not a threshold."""

    falling = worlds.assign(feature_extension=100.0 * (1.0 - worlds["share"]))
    result = pilot_value(falling, "share", Pilot(400, 0.05), NO_LIMITS)

    assert result.switch_probability == pytest.approx(0.4, abs=0.02)
    assert result.switch_reading is None


def test_payoffs_from_other_worlds_are_rejected(worlds: pd.DataFrame) -> None:
    """Rows are matched by position, so a shuffled frame would give a wrong gain."""

    with pytest.raises(ValueError, match="same worlds"):
        pilot_value(worlds, "share", Pilot(400, 0.05), NO_LIMITS,
                    payoffs_after_pilot=worlds.sample(frac=1, random_state=0))


def test_a_useless_pilot_changes_nothing_in_the_published_case() -> None:
    """On the real model, a reading with no information keeps the published pick."""

    config = Path(__file__).resolve().parents[1] / "simulator" / "config.yaml"
    policy = get_decision_policy(load_config(config))
    run = run_simulation(config, n_worlds=4000)
    current = select_recommendation(summarize_results(run), decision_diagnostics(run), policy)

    result = pilot_value(run, "extension_uptake", Pilot(400, 10.0), policy)

    assert result.current_pick == current.selected_option
    assert result.gain_eur == pytest.approx(0.0, abs=1.0)


@pytest.mark.parametrize("pilot", [Pilot(0, 0.05), Pilot(100, -0.01)])
def test_impossible_pilots_are_rejected(worlds: pd.DataFrame, pilot: Pilot) -> None:
    """A pilot needs users, and an error can't be negative."""

    with pytest.raises(ValueError, match="at least one user"):
        pilot_value(worlds, "share", pilot, NO_LIMITS)


def test_only_a_share_can_be_piloted(worlds: pd.DataFrame) -> None:
    """The sampling error formula holds for shares only."""

    with pytest.raises(ValueError, match="must be a share"):
        pilot_value(worlds.assign(share=worlds["share"] * 50), "share", Pilot(10, 0.1), NO_LIMITS)
