"""Plotly helpers aligned with the reporting and app contracts."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from simulator.output_utils import (
    input_label,
    labeled_option,
    material_sensitivity_rows,
)
from simulator.policy import PolicyFrontierResult

# Paper and ink, as in DESIGN.md section 5: the pick is solid ink and every other
# option is an outline. Position, shape, pattern and dash carry the meaning.
PAPER = "#f1f2f2"
INK = "#15171a"
MUTE = "#5b6068"
RULE = "#c6c9cc"

# Bars sit side by side in the scenario chart, so the options that were not picked
# also need a pattern each. The legend names them.
OPTION_PATTERNS = {
    "do_nothing": ".",
    "stabilize_core": "x",
    "feature_extension": "",
    "new_capability": "/",
}


# Room for the title and, on a phone, a legend of four rows under it.
TOP_MARGIN = 120

# Half the height of a range bar, in the row units of the payoff chart.
RANGE_HALF_HEIGHT = 0.16


def create_ranked_payoff_profile(
    summary: pd.DataFrame,
    *,
    recommended_option: str | None = None,
) -> go.Figure:
    """Create a ranked payoff-range view centered on the decision trade-off."""

    ordered = summary.sort_values("mean_value_eur", ascending=False).reset_index(drop=True)
    figure = go.Figure()
    selected_option = recommended_option or str(ordered.iloc[0]["option"])
    labels = [_option_tick(str(option), selected_option) for option in ordered["option"]]
    y_positions = list(range(len(ordered)))[::-1]

    for y_position, (_, row) in zip(y_positions, ordered.iterrows(), strict=False):
        option = str(row["option"])
        is_pick = option == selected_option
        low, high = float(row["p05_value_eur"]), float(row["p95_value_eur"])
        top, bottom = y_position + RANGE_HALF_HEIGHT, y_position - RANGE_HALF_HEIGHT
        figure.add_trace(
            go.Scatter(
                x=[low, high, high, low, low],
                y=[top, top, bottom, bottom, top],
                mode="lines",
                line=dict(color=INK, width=1.5),
                fill="toself",
                fillcolor=INK if is_pick else PAPER,
                hoveron="points",
                hovertemplate=(
                    f"{labeled_option(option)}<br>"
                    "End of the P05 to P95 range: %{x:,.0f} EUR<extra></extra>"
                ),
                showlegend=False,
            )
        )
        figure.add_trace(
            go.Scatter(
                x=[float(row["mean_value_eur"])],
                y=[y_position],
                mode="markers",
                marker=dict(color=PAPER if is_pick else INK, size=13),
                name=labeled_option(option),
                hovertemplate=(
                    f"{labeled_option(option)}<br>"
                    "Expected value: %{x:,.0f} EUR<extra></extra>"
                ),
                showlegend=False,
            )
        )
        figure.add_trace(
            go.Scatter(
                x=[float(row["median_value_eur"])],
                y=[y_position],
                mode="markers",
                marker=dict(
                    color=INK if is_pick else PAPER,
                    size=10,
                    symbol="diamond",
                    line=dict(width=2, color=PAPER if is_pick else INK),
                ),
                hovertemplate=(
                    f"{labeled_option(option)}<br>"
                    "Median value: %{x:,.0f} EUR<extra></extra>"
                ),
                showlegend=False,
            )
        )

    figure.update_yaxes(
        tickmode="array",
        tickvals=y_positions,
        ticktext=labels,
        showgrid=False,
        zeroline=False,
    )
    figure.update_xaxes(title_text="Discounted value (EUR)", zeroline=True)
    figure.update_layout(
        title="Ranked payoff range",
        height=470,
        margin=dict(l=24, r=24, t=56, b=60),
    )
    _apply_currency_axis(figure, axis="x")
    _apply_theme(figure)
    lowest, highest = float(ordered["p05_value_eur"].min()), float(ordered["p95_value_eur"].max())
    padding = (highest - lowest) * 0.04
    figure.update_xaxes(zerolinecolor=INK, range=[lowest - padding, highest + padding])
    return figure


def create_guardrail_chart(
    policy_eligibility: pd.DataFrame,
    *,
    minimum_p05_value_eur: float,
    maximum_p95_regret_eur: float,
    recommended_option: str,
) -> go.Figure:
    """Create a two-panel view that shows which guardrail binds for each option."""

    ordered = policy_eligibility.sort_values("mean_value_eur", ascending=False).reset_index(drop=True)
    ticks = [_option_tick(str(option), recommended_option) for option in ordered["option"]]

    figure = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        subplot_titles=(
            "Downside floor<br>right side passes",
            "Regret cap<br>left side passes",
        ),
        horizontal_spacing=0.12,
    )
    for option, tick, p05_value, regret_value in zip(
        ordered["option"],
        ticks,
        ordered["p05_value_eur"],
        ordered["p95_regret_eur"],
        strict=False,
    ):
        label = labeled_option(str(option))
        marker = dict(
            color=INK if str(option) == recommended_option else PAPER,
            size=14,
            line=dict(width=2, color=INK),
        )
        figure.add_trace(
            go.Scatter(
                x=[float(p05_value)],
                y=[tick],
                mode="markers",
                marker=marker,
                showlegend=False,
                hovertemplate=_build_hover_template(
                    label,
                    "P05 value: %{x:,.0f} EUR",
                    "Must stay above the downside floor.",
                ),
            ),
            row=1,
            col=1,
        )
        figure.add_trace(
            go.Scatter(
                x=[float(regret_value)],
                y=[tick],
                mode="markers",
                marker=marker,
                showlegend=False,
                hovertemplate=_build_hover_template(
                    label,
                    "P95 regret: %{x:,.0f} EUR",
                    "Must stay below the regret cap.",
                ),
            ),
            row=1,
            col=2,
        )

    figure.add_vline(
        x=float(minimum_p05_value_eur),
        line_color=INK,
        line_dash="dash",
        line_width=1.5,
        row=1,
        col=1,
    )
    figure.add_vline(
        x=float(maximum_p95_regret_eur),
        line_color=INK,
        line_dash="dash",
        line_width=1.5,
        row=1,
        col=2,
    )
    figure.update_layout(
        title="Guardrail position by option",
        height=460,
        margin=dict(l=24, r=24, t=96, b=60),
    )
    figure.update_xaxes(title_text="P05 value (EUR)", row=1, col=1)
    figure.update_xaxes(title_text="P95 regret (EUR)", row=1, col=2)
    _apply_currency_axis(figure, axis="x", row=1, col=1)
    _apply_currency_axis(figure, axis="x", row=1, col=2)
    _apply_theme(figure)
    figure.update_yaxes(autorange="reversed")  # best expected value on top
    figure.update_xaxes(nticks=3, tickangle=0)
    return figure


def create_frontier_switch_chart(
    policy_frontier: PolicyFrontierResult,
    policy_frontier_grid: pd.DataFrame,
) -> go.Figure:
    """Create a threshold runway chart that shows current values and switch points."""

    frontier_rows = pd.DataFrame(policy_frontier["frontier_rows"])
    figure = go.Figure()
    named: set[str] = set()

    def in_legend(name: str) -> bool:
        """Name each kind of mark once, whichever threshold draws it first."""
        if name in named:
            return False
        named.add(name)
        return True

    for _, row in frontier_rows.iterrows():
        threshold_label = str(row["threshold_label"])
        threshold_grid = policy_frontier_grid.loc[
            policy_frontier_grid["threshold_name"] == row["threshold_name"]
        ]
        if not threshold_grid.empty:
            figure.add_trace(
                go.Scatter(
                    x=[
                        float(threshold_grid["tested_value"].min()),
                        float(threshold_grid["tested_value"].max()),
                    ],
                    y=[threshold_label, threshold_label],
                    mode="lines",
                    line=dict(color=RULE, width=10),
                    name="Tested range",
                    hovertemplate="Tested range: %{x:,.0f} EUR<extra></extra>",
                    showlegend=in_legend("Tested range"),
                )
            )
        figure.add_trace(
            go.Scatter(
                x=[float(row["current_value"])],
                y=[threshold_label],
                mode="markers",
                marker=dict(color=INK, size=15, symbol="diamond"),
                name="Current limit",
                hovertemplate=_build_hover_template(
                    threshold_label,
                    "Current value: %{x:,.0f} EUR",
                ),
                showlegend=in_legend("Current limit"),
            )
        )
        if pd.notna(row["switching_value"]):
            figure.add_trace(
                go.Scatter(
                    x=[float(row["switching_value"])],
                    y=[threshold_label],
                    mode="markers",
                    marker=dict(color=PAPER, size=14, line=dict(width=2, color=INK)),
                    name="First value that changes the pick",
                    hovertemplate=_build_hover_template(
                        threshold_label,
                        "First switching value: %{x:,.0f} EUR",
                    ),
                    showlegend=in_legend("First value that changes the pick"),
                )
            )

    figure.update_layout(
        title="Threshold switch runway",
        height=400,
        margin=dict(l=24, r=24, t=TOP_MARGIN, b=60),
        xaxis_title="Threshold value (EUR)",
    )
    _apply_currency_axis(figure, axis="x")
    _apply_theme(figure)
    return figure


def create_stability_chart(stability_runs: pd.DataFrame) -> go.Figure:
    """Create a compact published-case stability chart focused on spread by world count."""

    figure = go.Figure()

    if stability_runs.empty:
        _apply_theme(figure)
        figure.update_layout(height=360, margin=dict(l=24, r=24, t=TOP_MARGIN, b=60))
        return figure

    spread = (
        stability_runs.groupby("n_worlds", observed=True)
        .agg(
            selected_ev_range_eur=(
                "selected_mean_value_eur",
                lambda series: float(series.max() - series.min()),
            ),
            selected_p05_range_eur=(
                "selected_p05_value_eur",
                lambda series: float(series.max() - series.min()),
            ),
        )
        .reset_index()
    )
    figure.add_trace(
        go.Scatter(
            x=spread["n_worlds"],
            y=spread["selected_ev_range_eur"],
            mode="lines+markers",
            name="EV range",
            line=dict(color=MUTE, width=2, dash="dash"),
            marker=dict(color=PAPER, size=9, line=dict(width=2, color=MUTE)),
            hovertemplate="%{x:,} worlds<br>EV range: %{y:,.0f} EUR<extra></extra>",
        ),
    )
    figure.add_trace(
        go.Scatter(
            x=spread["n_worlds"],
            y=spread["selected_p05_range_eur"],
            mode="lines+markers",
            name="P05 range",
            line=dict(color=INK, width=3),
            marker=dict(color=INK, size=9),
            hovertemplate="%{x:,} worlds<br>P05 range: %{y:,.0f} EUR<extra></extra>",
        )
    )
    figure.update_layout(
        title="Metric spread by world count",
        height=400,
        margin=dict(l=24, r=24, t=TOP_MARGIN, b=60),
        xaxis_title="Simulation worlds",
        yaxis_title="Observed range (EUR)",
    )
    _apply_currency_axis(figure, axis="y")
    _apply_theme(figure)
    return figure


def create_scenario_comparison(
    scenario_results: pd.DataFrame,
    scenario_metadata: dict[str, dict[str, str]],
    *,
    recommended_option: str | None = None,
) -> go.Figure:
    """Create one bar trace per option across named scenarios."""

    figure = go.Figure()
    for option_value, group in scenario_results.groupby("option", sort=False):
        option = str(option_value)
        label = labeled_option(option)
        figure.add_trace(
            go.Bar(
                name=label,
                x=[
                    scenario_metadata[str(value)]["label"]
                    if str(value) in scenario_metadata
                    else str(value)
                    for value in group["scenario"]
                ],
                y=group["mean_value_eur"],
                marker=_bar_style(option, is_pick=option == recommended_option),
                hovertemplate=_build_hover_template(
                    label,
                    "Scenario: %{x}",
                    "Expected value: %{y:,.0f} EUR",
                ),
            )
        )
    figure.update_layout(
        title="Expected value by scenario",
        barmode="group",
        height=440,
        margin=dict(l=24, r=24, t=TOP_MARGIN, b=60),
        bargap=0.24,
    )
    _apply_currency_axis(figure, axis="y")
    _apply_theme(figure)
    return figure


def create_sensitivity_waterfall(
    sensitivity: pd.DataFrame,
    option: str,
    threshold: float = 0.10,
) -> go.Figure:
    """Create a horizontal bar chart for the material sensitivity rows of one option."""

    metric_column = "spearman_corr"
    title = "Spearman correlation"
    rows = sensitivity
    if "partial_rank_corr" in sensitivity.columns:
        metric_column = "partial_rank_corr"
        title = "Partial rank correlation"
        rows = (
            sensitivity.loc[sensitivity["option"] == option]
            .assign(abs_metric=lambda frame: frame[metric_column].abs())
            .sort_values("abs_metric", ascending=False)
            .loc[lambda frame: frame["abs_metric"] >= threshold]
            .head(8)
            .copy()
        )
    else:
        rows = material_sensitivity_rows(
            sensitivity=sensitivity,
            option=option,
            threshold=threshold,
            limit=8,
        )
    figure = go.Figure(
        go.Bar(
            x=rows[metric_column],
            y=[input_label(value) for value in rows["parameter"]],
            orientation="h",
            marker_color=INK,
            text=[f"{value:+.2f}" for value in rows[metric_column]],
            textposition="outside",
            textangle=0,
            cliponaxis=False,
            hovertemplate=_build_hover_template(
                labeled_option(option),
                "Parameter: %{y}",
                f"{title}: %{{x:+.2f}}",
            ),
        )
    )
    figure.update_layout(
        title=f"Decision drivers for {labeled_option(option)}",
        height=500,
        margin=dict(l=24, r=56, t=56, b=60),
        xaxis_title=title,
    )
    if not rows.empty:
        max_abs_value = max(abs(float(rows[metric_column].min())), abs(float(rows[metric_column].max())))
        reach = max_abs_value + 0.55  # leaves room for a value beside each bar on a phone
        figure.update_xaxes(range=[-reach, reach], tickvals=[-1, -0.5, 0, 0.5, 1])
    _apply_theme(figure)
    figure.update_yaxes(autorange="reversed", showgrid=False)  # strongest driver on top
    return figure


def _build_hover_template(title: str, *lines: str) -> str:
    """Build a Plotly hover template without evaluating Plotly placeholders in Python."""

    return "<br>".join((title, *lines, "<extra></extra>"))


def _option_tick(option: str, selected_option: str) -> str:
    """Return the axis label of one option, in bold when it is the pick."""

    label = labeled_option(option)
    return f"<b>{label}</b>" if option == selected_option else label


def _bar_style(option: str, *, is_pick: bool) -> dict[str, Any]:
    """Return a solid ink bar for the pick, and a patterned outline for the rest."""

    if is_pick:
        return dict(color=INK, line=dict(color=INK, width=1.5))
    return dict(
        color=PAPER,
        line=dict(color=INK, width=1.5),
        pattern=dict(
            shape=OPTION_PATTERNS.get(option, ""),
            fgcolor=INK,
            fgopacity=1,
            bgcolor=PAPER,
            size=7,
            solidity=0.2,
        ),
    )


def _apply_currency_axis(
    figure: go.Figure,
    *,
    axis: str,
    row: int | None = None,
    col: int | None = None,
) -> None:
    """Format one Plotly axis with readable euro abbreviations."""

    updater = figure.update_xaxes if axis == "x" else figure.update_yaxes
    updater(
        tickprefix="€",
        tickformat="~s",
        exponentformat="none",
        separatethousands=True,
        row=row,
        col=col,
    )


def _apply_theme(figure: go.Figure) -> None:
    """Set the shared type, rules and paper ground on a finished figure."""

    figure.update_layout(
        paper_bgcolor=PAPER,
        plot_bgcolor=PAPER,
        font=dict(
            family="Hanken Grotesk, Helvetica Neue, Arial, sans-serif",
            color=INK,
            size=13,
        ),
        title=dict(
            font=dict(size=18, color=INK),
            x=0,
            xanchor="left",
            y=1,
            yref="container",
            yanchor="top",
            pad=dict(t=8),
        ),
        hoverlabel=dict(
            bgcolor=PAPER,
            bordercolor=INK,
            font=dict(color=INK, size=13),
        ),
        uniformtext=dict(minsize=11, mode="hide"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            bgcolor=PAPER,
            font=dict(size=12, color=INK),
            itemclick=False,
            itemdoubleclick=False,
        ),
    )
    figure.update_annotations(font=dict(size=13, color=INK))
    figure.update_xaxes(
        showgrid=True,
        gridcolor=RULE,
        zerolinecolor=RULE,
        tickfont=dict(size=12, color=INK),
        title_font=dict(size=14, color=INK),
        automargin=True,
    )
    figure.update_yaxes(
        showgrid=True,
        gridcolor=RULE,
        zerolinecolor=RULE,
        tickfont=dict(size=12, color=INK),
        title_font=dict(size=14, color=INK),
        automargin=True,
    )
