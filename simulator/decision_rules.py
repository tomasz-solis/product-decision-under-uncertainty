"""Compare the published pick with other standard decision rules.

The guardrail policy is one way to trade expected value against risk. This module
reruns the choice under five other rules on the same sampled worlds.

Every rule is scored twice, because the starting point matters. "Against today" counts
each option's change from the current path. "Total exposure" also subtracts the failure
losses today's path already carries. The losses cancel out of expected-value gaps and
regret. They do not cancel out of a rule that reads one option's bad outcomes.

Two rules need a risk-attitude parameter the model has no evidence for. They are
reported as a switching point (how risk-averse the decision maker must be before
the pick changes) and never as a pick at an invented setting.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TypedDict

import numpy as np
import pandas as pd

from simulator.policy import RecommendationResult
from simulator.simulation import OPTION_COLUMNS

# The same 5% tail the downside floor (P05) and the regret cap (P95) read.
TAIL_PROBABILITY = 0.05
_TAIL_WEIGHT_GRID = np.round(np.linspace(0.0, 1.0, 101), 2)
# Risk tolerance is swept relative to the payoff scale so the grid fits any config.
_RISK_TOLERANCE_MULTIPLIERS = np.geomspace(100.0, 0.01, 401)
_RULES = (
    ("expected_value", "Highest expected value", None),
    ("lowest_tail_regret", "Lowest P95 regret", None),
    ("highest_bad_case", "Highest P05", None),
    ("mean_cvar_blend", "Expected value blended with CVaR 5%", "tail weight"),
    (
        "certainty_equivalent",
        "Certainty equivalent (exponential utility)",
        "risk tolerance (EUR)",
    ),
)


class RulePick(TypedDict):
    """One rule's pick on one basis, and the risk setting at which it changes."""

    selected_option: str
    switch_value: float | None
    switch_option: str | None


class DecisionRuleRow(TypedDict):
    """One decision rule scored against today and on total exposure."""

    rule: str
    rule_label: str
    switch_parameter: str | None
    against_today: RulePick
    total_exposure: RulePick


class DecisionRuleComparison(TypedDict):
    """The pick under each decision rule for one simulated run."""

    tail_probability: float
    policy_selected_option: str
    total_exposure_p05_eur: dict[str, float]
    rows: list[DecisionRuleRow]


def conditional_value_at_risk(
    values: np.ndarray, tail_probability: float = TAIL_PROBABILITY
) -> float:
    """Return the mean payoff in the worst ``tail_probability`` share of worlds."""

    cutoff = np.quantile(values, tail_probability)
    return float(values[values <= cutoff].mean())


def certainty_equivalent(values: np.ndarray, risk_tolerance_eur: float) -> float:
    """Return the exponential-utility certainty equivalent of a payoff sample.

    ``risk_tolerance_eur`` is the utility scale: a decision maker with tolerance R is
    roughly indifferent to a 50/50 bet that wins R or loses R/2. The certainty
    equivalent approaches the mean as R grows. Computed with a log-sum-exp shift so
    large payoffs do not overflow.
    """

    if risk_tolerance_eur <= 0.0:
        raise ValueError("risk_tolerance_eur must be positive.")
    scaled = -values / risk_tolerance_eur
    shift = float(scaled.max())
    return float(-risk_tolerance_eur * (shift + np.log(np.mean(np.exp(scaled - shift)))))


def decision_rule_comparison(
    results: pd.DataFrame,
    recommendation: RecommendationResult,
    carried_loss: np.ndarray,
) -> DecisionRuleComparison:
    """Return the pick under each decision rule and where the risk-averse rules switch.

    ``carried_loss`` is the failure loss today's path carries in each world, from
    ``status_quo_failure_loss``. The guardrail policy is not a row: when it falls back to
    expected value it repeats that rule, so counting it would double the vote.
    """

    values = results[OPTION_COLUMNS].to_numpy(dtype=float)
    total = values - np.asarray(carried_loss, dtype=float)[:, None]
    today_picks, total_picks = _rule_picks(values), _rule_picks(total)
    rows: list[DecisionRuleRow] = [
        {
            "rule": rule,
            "rule_label": label,
            "switch_parameter": switch_parameter,
            "against_today": today_picks[rule],
            "total_exposure": total_picks[rule],
        }
        for rule, label, switch_parameter in _RULES
    ]
    return {
        "tail_probability": TAIL_PROBABILITY,
        "policy_selected_option": recommendation.selected_option,
        "total_exposure_p05_eur": dict(
            zip(
                OPTION_COLUMNS,
                np.quantile(total, TAIL_PROBABILITY, axis=0).tolist(),
                strict=True,
            )
        ),
        "rows": rows,
    }


def _rule_picks(values: np.ndarray) -> dict[str, RulePick]:
    """Return every rule's pick for one payoff matrix (worlds by options)."""

    expected_values = values.mean(axis=0)
    regret = values.max(axis=1, keepdims=True) - values
    tail_regret = np.quantile(regret, 1.0 - TAIL_PROBABILITY, axis=0)
    bad_case = np.quantile(values, TAIL_PROBABILITY, axis=0)
    tail_values = np.array(
        [conditional_value_at_risk(values[:, index]) for index in range(len(OPTION_COLUMNS))]
    )
    ev_option = OPTION_COLUMNS[int(np.argmax(expected_values))]
    tail_weight, tail_weight_option = _first_switch(
        _TAIL_WEIGHT_GRID,
        lambda weight: (1.0 - weight) * expected_values + weight * tail_values,
        ev_option,
    )

    # The spread, not the level, sets the scale, so both bases sweep a comparable range.
    payoff_scale = float(np.quantile(np.abs(values - expected_values), 0.95))
    risk_tolerance, risk_tolerance_option = (None, None)
    if payoff_scale > 0.0:
        risk_tolerance, risk_tolerance_option = _first_switch(
            payoff_scale * _RISK_TOLERANCE_MULTIPLIERS,
            lambda tolerance: np.array(
                [
                    certainty_equivalent(values[:, index], tolerance)
                    for index in range(len(OPTION_COLUMNS))
                ]
            ),
            ev_option,
        )
    return {
        "expected_value": _pick(ev_option),
        "lowest_tail_regret": _pick(OPTION_COLUMNS[int(np.argmin(tail_regret))]),
        "highest_bad_case": _pick(OPTION_COLUMNS[int(np.argmax(bad_case))]),
        "mean_cvar_blend": _pick(ev_option, tail_weight, tail_weight_option),
        "certainty_equivalent": _pick(ev_option, risk_tolerance, risk_tolerance_option),
    }


def _first_switch(
    grid: np.ndarray,
    score: Callable[[float], np.ndarray],
    baseline_option: str,
) -> tuple[float | None, str | None]:
    """Return the first grid value, in sweep order, where the best option changes."""

    for value in grid:
        scores = score(float(value))
        option = OPTION_COLUMNS[int(np.argmax(scores))]
        if option != baseline_option:
            return float(value), option
    return None, None


def _pick(
    selected_option: str,
    switch_value: float | None = None,
    switch_option: str | None = None,
) -> RulePick:
    """Build one rule pick."""

    return {
        "selected_option": selected_option,
        "switch_value": switch_value,
        "switch_option": switch_option,
    }
