"""Find the input values at which the recommendation changes.

Each uncertain input is held at one value at a time, across its own low-to-high range,
while every other input keeps its sampled values. That answers "what if this input were X
and every other input kept its range". Correlated inputs are not moved with it. The sampled
worlds are reused, so a change in the pick comes from the input and not from sampling noise.

Holding an input at one value also removes its uncertainty, so an option can start to clear
the guardrails without leading on expected value. ``switch_reason_type`` records which it was.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

import numpy as np

from simulator.config import (
    DecisionPolicyConfig,
    ParamSpec,
    apply_scenario,
    get_seed,
    get_simulation_settings,
    load_config,
    parse_param_specs,
)
from simulator.policy import pick_option
from simulator.simulation import (
    OPTION_COLUMNS,
    REQUIRED_PARAMS,
    option_payoffs,
    option_timings,
    run_simulation,
)

SWITCH_WORLDS = 20_000
_GRID_STEPS = 8
# Option figures move smoothly with one input, so they are interpolated between grid runs.
_SUBSTEPS = 8
_TIMING_INPUTS = ("_launch_delay_months", "_benefit_ramp_months", "_cost_overrun_multiplier")


@dataclass(frozen=True)
class AssumptionPoint:
    """Option results with one input held at one value."""

    parameter: str
    value: float
    typical_value: float
    expected_value: tuple[float, ...]
    p05_value: tuple[float, ...]
    p95_regret: tuple[float, ...]


class AssumptionSwitchRow(TypedDict):
    """One value at which the pick changes as an input moves away from its typical value.

    ``direction`` is "lower", "higher", or "typical" when confirming the typical value is enough.
    """

    parameter: str
    typical_value: float
    switch_value: float
    direction: str
    switch_option: str
    switch_reason_type: str
    share_of_range: float


def assumption_grid(
    config_path: str | Path,
    scenario: str | None = None,
    seed: int | None = None,
    n_worlds: int = SWITCH_WORLDS,
) -> list[AssumptionPoint]:
    """Return option results for every uncertain input at each grid value.

    Guardrails are not used here, so the app caches this and applies the current limits
    afterwards through ``assumption_switches``.
    """

    cfg = load_config(config_path)
    scenario_name = str(scenario or get_simulation_settings(cfg)["scenario"])
    cfg = apply_scenario(cfg, scenario_name)
    simulation = get_simulation_settings(cfg)
    chosen_seed = int(get_seed(cfg) if seed is None else seed)
    results = run_simulation(
        config_path, n_worlds=n_worlds, seed=chosen_seed, scenario=scenario_name
    )
    params = results[[name for name in results.columns if name in REQUIRED_PARAMS]]
    # The same release-risk draws run_simulation used for this seed.
    risk_seed = np.random.SeedSequence(chosen_seed).spawn(2)[1]
    risk_draws = np.random.default_rng(int(risk_seed.generate_state(1)[0])).random(n_worlds)

    base_timings = option_timings(params, simulation)

    points: list[AssumptionPoint] = []
    for name, spec in parse_param_specs(cfg).items():
        if spec.dist == "constant" or name not in params:
            continue
        low, typical, high = _range_for_spec(spec)
        if low == high:
            continue  # A known value has no range to move across.
        # The typical value is always a grid point, so both directions start from it.
        for value in np.unique(np.round([*np.linspace(low, high, _GRID_STEPS + 1), typical], 9)):
            held = params.assign(**{name: float(value)})
            timings = (
                option_timings(held, simulation) if name.endswith(_TIMING_INPUTS) else base_timings
            )
            payoffs = option_payoffs(held, simulation, risk_draws, timings)[
                OPTION_COLUMNS
            ].to_numpy(dtype=float)
            regret = payoffs.max(axis=1, keepdims=True) - payoffs
            points.append(
                AssumptionPoint(
                    parameter=name,
                    value=float(value),
                    typical_value=typical,
                    expected_value=tuple(payoffs.mean(axis=0).tolist()),
                    p05_value=tuple(np.quantile(payoffs, 0.05, axis=0).tolist()),
                    p95_regret=tuple(np.quantile(regret, 0.95, axis=0).tolist()),
                )
            )
    return points


def assumption_switches(
    grid: list[AssumptionPoint],
    policy: DecisionPolicyConfig,
    selected_option: str,
) -> list[AssumptionSwitchRow]:
    """Return the switches for one policy, nearest first by share of each input's range."""

    by_parameter: dict[str, list[AssumptionPoint]] = {}
    for point in grid:
        by_parameter.setdefault(point.parameter, []).append(point)

    rows: list[AssumptionSwitchRow] = []
    for parameter, points in by_parameter.items():
        typical = points[0].typical_value
        width = points[-1].value - points[0].value
        lower = [point for point in reversed(points) if point.value <= typical]
        higher = [point for point in points if point.value >= typical]
        # Holding an input at its typical value can already change the pick. That is
        # one row, and both directions then start from the new pick.
        for direction, side in (("typical", higher[:1]), ("lower", lower), ("higher", higher)):
            if direction == "typical":
                start_option = selected_option
            current_option = start_option
            for point in _interpolated(side):
                index, reason_type = pick_option(
                    point.expected_value, point.p05_value, point.p95_regret, policy
                )
                option = OPTION_COLUMNS[index]
                if option != current_option:
                    rows.append(
                        {
                            "parameter": parameter,
                            "typical_value": typical,
                            "switch_value": point.value,
                            "direction": direction,
                            "switch_option": option,
                            "switch_reason_type": reason_type,
                            "share_of_range": abs(point.value - typical) / width,
                        }
                    )
                    current_option = option
            if direction == "typical":
                start_option = current_option
    return sorted(rows, key=lambda row: (row["share_of_range"], row["parameter"]))


def _interpolated(points: list[AssumptionPoint]) -> Iterator[AssumptionPoint]:
    """Yield each point followed by evenly spaced points on the way to the next one."""

    for left, right in zip(points, points[1:], strict=False):
        for step in range(_SUBSTEPS):
            share = step / _SUBSTEPS
            yield AssumptionPoint(
                parameter=left.parameter,
                value=_blend(left.value, right.value, share),
                typical_value=left.typical_value,
                expected_value=_blend_all(left.expected_value, right.expected_value, share),
                p05_value=_blend_all(left.p05_value, right.p05_value, share),
                p95_regret=_blend_all(left.p95_regret, right.p95_regret, share),
            )
    if points:
        yield points[-1]


def _blend(left: float, right: float, share: float) -> float:
    """Return the value ``share`` of the way from left to right."""

    return left + (right - left) * share


def _blend_all(
    left: tuple[float, ...], right: tuple[float, ...], share: float
) -> tuple[float, ...]:
    """Blend two sets of option figures."""

    return tuple(_blend(a, b, share) for a, b in zip(left, right, strict=True))


def _range_for_spec(spec: ParamSpec) -> tuple[float, float, float]:
    """Return ``(low, typical, high)`` for an uncertain input."""

    if spec.dist == "lognormal":
        median, high = float(spec.median or 0.0), float(spec.p95 or 0.0)
        # P05 of a lognormal mirrors P95 around the median on a log scale.
        return median**2 / high, median, high
    low, high = float(spec.low or 0.0), float(spec.high or 0.0)
    typical = float(spec.mode) if spec.mode is not None else (low + high) / 2.0
    return low, typical, high
