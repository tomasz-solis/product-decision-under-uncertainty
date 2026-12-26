"""Price a pilot that measures one uncertain input imperfectly before the decision.

``value_of_information`` prices perfect knowledge, which is a ceiling. A real pilot
reads the input with two kinds of error: sampling noise, which more users remove, and
the gap between the pilot and the full rollout, which more users don't.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from simulator.analytics import OPTION_COLUMNS
from simulator.config import DecisionPolicyConfig
from simulator.policy import pick_option

# shortcut: readings closer than this are treated as equal, fine for shares above about 1%.
_FINEST_READING = 0.003
_GRID_STEPS_PER_SD = 10.0
_GRID_REACH_SD = 4.0


@dataclass(frozen=True)
class Pilot:
    """A pilot that reads a share, such as uptake.

    ``rollout_gap_sd`` is how far, in share points, the pilot's true level typically sits
    from the full rollout's level: other users, novelty, a loose metric definition.
    ``unseen_lift`` shifts every reading by an amount the team doesn't know about.
    """

    users: int
    rollout_gap_sd: float
    unseen_lift: float = 0.0


@dataclass(frozen=True)
class PilotValue:
    """What the pilot does to the decision, in euros of expected value.

    ``gain_eur`` compares picking after the pilot with picking now, both with the team's
    policy. It can be negative. ``switch_reading`` is where a rising reading first changes
    the pick. It is None if no reading does, or if low readings are the ones that do.
    """

    current_pick: str
    gain_eur: float
    switch_probability: float
    switch_reading: float | None
    mean_reading_if_switched: float | None
    mean_truth_if_switched: float | None


def pilot_value(
    worlds: pd.DataFrame,
    parameter: str,
    pilot: Pilot,
    policy: DecisionPolicyConfig,
    *,
    payoffs_after_pilot: pd.DataFrame | None = None,
) -> PilotValue:
    """Return the expected gain from running ``pilot`` on ``parameter`` before choosing.

    For each possible reading, the sampled worlds are reweighted by how well they explain
    it, the policy picks again on the reweighted worlds, and the gains are averaged over
    readings. Correlated inputs move with the parameter. ``payoffs_after_pilot`` holds the
    same worlds with the option payoffs that apply once the pilot is over, for example
    with every launch delayed. The cost of running the pilot is not included.
    """

    if pilot.users < 1 or pilot.rollout_gap_sd < 0.0:
        raise ValueError("A pilot needs at least one user and a gap of zero or more.")
    truth = worlds[parameter].to_numpy(dtype=float)
    if truth.min() < 0.0 or truth.max() > 1.0:
        raise ValueError(f"'{parameter}' must be a share between 0 and 1.")

    if payoffs_after_pilot is not None and not payoffs_after_pilot.index.equals(worlds.index):
        raise ValueError("'payoffs_after_pilot' must hold the same worlds in the same order.")

    before = worlds[OPTION_COLUMNS].to_numpy(dtype=float)
    after = (
        before
        if payoffs_after_pilot is None
        else payoffs_after_pilot[OPTION_COLUMNS].to_numpy(dtype=float)
    )
    uniform = np.ones(len(truth))
    current = _PolicyOnWorlds(before, policy).pick(uniform)
    rule = _PolicyOnWorlds(after, policy)

    spread = np.sqrt(truth * (1.0 - truth) / pilot.users + pilot.rollout_gap_sd**2)
    spread = np.maximum(spread, _FINEST_READING)
    reach = _GRID_REACH_SD * float(spread.max())
    low = float(truth.min()) - reach + min(pilot.unseen_lift, 0.0)
    high = float(truth.max()) + reach + max(pilot.unseen_lift, 0.0)
    steps = int(np.ceil((high - low) / float(spread.min()) * _GRID_STEPS_PER_SD)) + 1
    readings = np.linspace(low, high, steps)

    value = np.zeros(len(truth))
    mass = np.zeros(len(truth))
    switched = np.zeros(len(truth))
    switched_reading = 0.0
    switch_reading: float | None = None
    previous = current
    for step, reading in enumerate(readings):
        # Relative to the best-fitting world, so far-off readings don't round to zero.
        fit = -0.5 * ((reading - truth) / spread) ** 2 - np.log(spread)
        believed = np.exp(fit - fit.max())
        choice = rule.pick(believed)
        actual = np.exp(-0.5 * ((reading - truth - pilot.unseen_lift) / spread) ** 2) / spread
        value += actual * after[:, choice]
        mass += actual
        if step > 0 and previous == current != choice and switch_reading is None:
            switch_reading = float(reading)
        previous = choice
        if choice != current:
            switched += actual
            switched_reading += float(reading * actual.sum())

    share = switched / mass
    switch_probability = float(share.mean())
    happened = switch_probability > 0.0
    return PilotValue(
        current_pick=OPTION_COLUMNS[current],
        gain_eur=float((value / mass).mean() - before[:, current].mean()),
        switch_probability=switch_probability,
        switch_reading=switch_reading,
        mean_reading_if_switched=(
            float(switched_reading / switched.sum()) if happened else None
        ),
        mean_truth_if_switched=(
            float((share * truth).sum() / share.sum()) if happened else None
        ),
    )


class _PolicyOnWorlds:
    """The team's policy applied to one set of worlds under changing weights."""

    def __init__(self, payoffs: np.ndarray, policy: DecisionPolicyConfig) -> None:
        self._payoffs = payoffs
        self._regret = payoffs.max(axis=1, keepdims=True) - payoffs
        self._payoff_order = np.argsort(payoffs, axis=0)
        self._regret_order = np.argsort(self._regret, axis=0)
        self._policy = policy

    def pick(self, weights: np.ndarray) -> int:
        """Return the index of the option the policy picks under ``weights``."""

        means = weights @ self._payoffs / weights.sum()
        p05 = self._quantiles(self._payoffs, self._payoff_order, weights, 0.05)
        p95_regret = self._quantiles(self._regret, self._regret_order, weights, 0.95)
        return pick_option(means.tolist(), p05, p95_regret, self._policy)[0]

    @staticmethod
    def _quantiles(
        values: np.ndarray, order: np.ndarray, weights: np.ndarray, level: float
    ) -> list[float]:
        found = []
        for column in range(values.shape[1]):
            rows = order[:, column]
            running = np.cumsum(weights[rows])
            position = int(np.searchsorted(running, level * running[-1]))
            found.append(float(values[rows[min(position, len(rows) - 1)], column]))
        return found
