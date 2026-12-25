"""Shared output helpers used by reporting, presentation, and charts."""

from __future__ import annotations

import math
from collections.abc import Mapping

import pandas as pd

from simulator.simulation import OPTION_LABELS


def format_eur(value: float) -> str:
    """Format a euro amount for display."""

    return f"EUR {value:,.0f}"


def format_eur_markdown(value: float) -> str:
    """Format a euro amount for markdown tables."""

    return f"-€{-value:,.0f}" if round(value) < 0 else f"€{value:,.0f}"


def format_eur_compact(value: float) -> str:
    """Format a euro amount in thousands for headline figures, e.g. ``-€361k``."""

    sign = "-" if value < 0 else ""
    magnitude = abs(value)
    if magnitude < 1_000:
        return f"{sign}€{magnitude:,.0f}"
    return f"{sign}€{magnitude / 1_000:,.0f}k"


def format_eur_millions(value: float) -> str:
    """Format a euro amount in millions with one decimal, e.g. ``-€4.4M``."""

    return f"{'-' if value < 0 else ''}€{abs(value) / 1_000_000:,.1f}M"


def format_pct(value: float) -> str:
    """Format a proportion as a percentage string."""

    return f"{value:.0%}"


def format_number(value: float) -> str:
    """Format a raw numeric value with adaptive precision."""

    if float(value).is_integer():
        return f"{value:,.0f}"
    magnitude = abs(value)
    if magnitude >= 1_000.0:
        return f"{value:,.1f}"
    if magnitude >= 10.0:
        return f"{value:,.2f}"
    return f"{value:,.3f}"


def format_threshold_eur(value: float) -> str:
    """Format a threshold value without collapsing small amounts to zero."""

    return f"EUR {format_number(value)}"


def format_threshold_eur_markdown(value: float) -> str:
    """Format a threshold value for markdown without coarse business rounding."""

    return f"-€{format_number(-value)}" if value < 0 else f"€{format_number(value)}"


def clean_label(text: str) -> str:
    """Turn a snake-case-like token into title case."""

    return text.replace("_", " ").replace("-", " ").title()


_INPUT_LABELS = {
    "baseline_failure_rate": "Checkout failure rate",
    "failure_to_churn_rel": "Trust lost per failure",
    "cost_per_failure_eur": "Cost per failure",
    "value_per_success_eur": "Value per success",
    "stabilize_failure_reduction": "Failures Stabilize Core removes",
    "extension_uptake": "Extension uptake",
    "extension_exposure_reduction": "Failures the extension removes for adopters",
    "extension_value_per_uptake_eur": "Value per extension user",
    "extension_loss_rate": "Extension value lost to decay",
    "new_capability_uplift": "New Capability uplift",
    "regression_event_prob": "Chance of a bad release",
    "regression_event_cost_eur": "Cost of a bad release",
    "do_nothing_drift_cost_eur": "Yearly cost of drift",
}
_INPUT_SUFFIX_LABELS = {
    "_launch_delay_months": "launch delay",
    "_benefit_ramp_months": "ramp-up time",
    "_cost_overrun_multiplier": "cost overrun",
    "_upfront_cost_eur": "upfront cost",
    "_annual_maintenance_cost_eur": "yearly upkeep",
    "_regression_prob_multiplier": "release risk",
}


def input_label(name: str) -> str:
    """Return the plain label for one model input."""

    if name in _INPUT_LABELS:
        return _INPUT_LABELS[name]
    for suffix, label in _INPUT_SUFFIX_LABELS.items():
        option = name.removesuffix(suffix)
        if option != name:
            return f"{labeled_option(option)} {label}"
    return clean_label(name)


def format_input(name: str, value: float, direction: str | None = None) -> str:
    """Format one model input in its own unit.

    ``direction`` ("higher" or "lower") rounds away from the typical value. The printed
    number then still changes the pick, which rounding to the nearest step would not promise.
    """

    if name.endswith("_eur"):
        step, template = (1_000.0, "€{:,.0f}") if value >= 10_000.0 else (0.1, "€{:,.2f}")
    elif name.endswith("_months"):
        step, template = 0.1, "{:.1f} months"
    elif name.endswith("_multiplier"):
        step, template = 0.01, "{:.2f}x"
    else:
        step, template = (0.01, "{:.0%}") if value >= 0.2 else (0.001, "{:.1%}")
    if direction is not None:
        scaled = round(value / step, 6)
        value = (math.ceil(scaled) if direction == "higher" else math.floor(scaled)) * step
    return template.format(value)


def confidence_interval_excludes_zero(ci_low: float, ci_high: float) -> bool:
    """Return whether a confidence interval stays on one side of zero."""

    return (ci_low > 0.0 and ci_high > 0.0) or (ci_low < 0.0 and ci_high < 0.0)


def material_sensitivity_rows(
    sensitivity: pd.DataFrame,
    option: str,
    threshold: float,
    limit: int,
) -> pd.DataFrame:
    """Return the material sensitivity rows for one option."""

    rows = (
        sensitivity.loc[sensitivity["option"] == option]
        .assign(abs_spearman=lambda frame: frame["spearman_corr"].abs())
        .sort_values("abs_spearman", ascending=False)
    )
    rows = rows.loc[rows["abs_spearman"] >= threshold].head(limit).copy()
    return rows.drop(columns=["abs_spearman"], errors="ignore").reset_index(drop=True)


def sensitivity_note(
    sensitivity: pd.DataFrame,
    option: str,
    threshold: float,
) -> str | None:
    """Return a note about whether an option has only one or no material drivers."""

    rows = material_sensitivity_rows(
        sensitivity=sensitivity,
        option=option,
        threshold=threshold,
        limit=100,
    )
    if rows.empty:
        return f"No parameter clears the materiality threshold of |rho| >= {threshold:.2f}."
    if len(rows) == 1:
        parameter = input_label(str(rows.iloc[0]["parameter"]))
        return f"Only `{parameter}` clears the materiality threshold of |rho| >= {threshold:.2f}."
    return None


def material_driver_rows(
    driver_analysis: pd.DataFrame,
    option: str,
    threshold: float,
    limit: int,
) -> pd.DataFrame:
    """Return the strongest decision-support drivers for one option."""

    rows = (
        driver_analysis.loc[driver_analysis["option"] == option]
        .assign(abs_partial_rank_corr=lambda frame: frame["partial_rank_corr"].abs())
        .sort_values(["abs_partial_rank_corr", "parameter"], ascending=[False, True])
    )
    rows = rows.loc[rows["abs_partial_rank_corr"] >= threshold]
    if {"ci_low", "ci_high"}.issubset(rows.columns):
        rows = rows.loc[
            rows.apply(
                lambda row: confidence_interval_excludes_zero(
                    float(row["ci_low"]),
                    float(row["ci_high"]),
                ),
                axis=1,
            )
        ]
    rows = rows.head(limit).copy()
    return rows.drop(columns=["abs_partial_rank_corr"], errors="ignore").reset_index(drop=True)


def driver_note(
    driver_analysis: pd.DataFrame,
    option: str,
    threshold: float,
) -> str | None:
    """Return a short note about decision-support driver coverage."""

    rows = material_driver_rows(
        driver_analysis=driver_analysis,
        option=option,
        threshold=threshold,
        limit=100,
    )
    if rows.empty:
        return f"No driver clears the materiality threshold of |partial rho| >= {threshold:.2f}."
    if len(rows) == 1:
        parameter = input_label(str(rows.iloc[0]["parameter"]))
        return (
            f"Only `{parameter}` clears the materiality threshold of "
            f"|partial rho| >= {threshold:.2f}."
        )
    return None


def labeled_option(option: str) -> str:
    """Return the user-facing label for an option key."""

    return OPTION_LABELS.get(option, clean_label(option))


def build_run_context(
    selected_settings: Mapping[str, int | str],
    published_settings: Mapping[str, int | str],
) -> dict[str, str | bool]:
    """Describe the currently selected app run and whether it matches the published case."""

    matches_published = all(
        selected_settings[key] == published_settings[key] for key in published_settings
    )
    selected_label = _scenario_label(selected_settings)
    published_label = _scenario_label(published_settings)
    heading = f"Run summary: {selected_label}"
    detail = (
        f"Scenario `{selected_label}`, seed `{selected_settings['seed']}`, "
        f"`{selected_settings['n_worlds']:,}` worlds."
    )
    note = ""
    if not matches_published:
        note = (
            "Exploratory rerun. The published case uses "
            f"`{published_label}`, seed `{published_settings['seed']}`, and "
            f"`{published_settings['n_worlds']:,}` worlds."
        )
        changed = [
            name
            for name in ("inputs", "guardrails")
            if name in published_settings and selected_settings[name] != published_settings[name]
        ]
        if changed:
            note += f" This run also changes the {' and the '.join(changed)}."
    return {
        "heading": heading,
        "detail": detail,
        "note": note,
        "matches_published": matches_published,
    }


def _scenario_label(settings: Mapping[str, int | str]) -> str:
    """Return the human-readable scenario label for one run context."""

    explicit_label = str(settings.get("scenario_label", "")).strip()
    if explicit_label:
        return explicit_label
    return clean_label(str(settings["scenario"]))
