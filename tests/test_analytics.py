"""Tests for analytics helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from simulator.analytics import (
    _partial_rank_correlations,
    _ResampledRanks,
    driver_analysis,
    independence_ablation,
)
from simulator.simulation import run_simulation

CONFIG_PATH = "simulator/config.yaml"


def test_partial_rank_correlations_stay_bounded_near_singular_matrix() -> None:
    """Perfect collinearity should still return finite pseudoinverse estimates."""

    features = pd.DataFrame(
        {
            "baseline_failure_rate": [0.05, 0.10, 0.15, 0.20],
            "regression_event_prob": [0.05, 0.10, 0.15, 0.20],
        }
    )
    target = pd.Series([1.0, 2.0, 4.0, 3.0], name="value")

    result = _partial_rank_correlations(features, target)

    assert result == pytest.approx(
        {
            "baseline_failure_rate": 0.8,
            "regression_event_prob": 0.8,
        }
    )


def test_resampled_ranks_match_ranking_the_resample_directly() -> None:
    """Counting draws must give the same correlations as re-ranking the drawn rows, ties included."""

    rng = np.random.default_rng(3)
    frame = pd.DataFrame(
        {"a": rng.normal(size=300), "tied": rng.integers(0, 5, size=300), "c": rng.normal(size=300)}
    )
    drawn = rng.integers(0, 300, size=300)

    fast = _ResampledRanks(frame).correlation(np.bincount(drawn, minlength=300))

    direct = frame.iloc[drawn].reset_index(drop=True).rank().corr().to_numpy()
    assert fast == pytest.approx(direct, abs=1e-12)


def test_constant_inputs_have_no_driver_signal() -> None:
    """An input that never varies cannot drive an option's payoff."""

    results = run_simulation(CONFIG_PATH, n_worlds=2000, seed=42)
    constant = [name for name in results.columns if results[name].nunique() == 1]
    drivers = driver_analysis(results, bootstrap_samples=5)
    rows = drivers.loc[drivers["parameter"].isin(constant)]

    assert not rows.empty
    assert (rows[["partial_rank_corr", "ci_low", "ci_high"]] == 0.0).all().all()


def test_independence_ablation_returns_expected_shape() -> None:
    """Dependency ablation should compare correlated and independent reruns cleanly."""

    result = independence_ablation(CONFIG_PATH, n_worlds=500, seed=42)

    assert result["selected_option"] in {
        "do_nothing",
        "stabilize_core",
        "feature_extension",
        "new_capability",
    }
    assert isinstance(result["recommendation_changed"], bool)
    comparison_rows = result["comparison_rows"]
    assert isinstance(comparison_rows, list)
    assert len(comparison_rows) == 4
