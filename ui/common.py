"""Styles and small pieces that more than one module uses."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import streamlit as st

from simulator.config import DecisionPolicyConfig
from simulator.output_utils import format_eur

PLOTLY_CONFIG: dict[str, object] = {
    "displayModeBar": False,
    "displaylogo": False,
    "responsive": True,
    "scrollZoom": False,
}

_APP_STYLES_PATH = Path(__file__).parents[1] / "static" / "app_styles.css"
_THEME_TOKENS_PATH = Path(__file__).parents[1] / "static" / "theme-tokens.css"


def inject_app_styles() -> None:
    """Apply the app-specific visual system on top of Streamlit defaults."""
    tokens = _THEME_TOKENS_PATH.read_text(encoding="utf-8")
    css = _APP_STYLES_PATH.read_text(encoding="utf-8")
    st.markdown(f"<style>{tokens}{css}</style>", unsafe_allow_html=True)


def render_section_copy(text: str) -> None:
    """Render one section explainer paragraph in the app's muted body style."""

    st.markdown(
        f"<p class='section-copy'>{html.escape(text)}</p>",
        unsafe_allow_html=True,
    )


def render_note_card(title: str, body: str) -> None:
    """Render a compact explanatory note card."""

    st.markdown(
        (
            "<div class='note-card'>"
            f"<p class='note-card__title'>{html.escape(title)}</p>"
            f"<p class='note-card__body'>{html.escape(body)}</p>"
            "</div>"
        ),
        unsafe_allow_html=True,
    )


def render_plotly_figure(figure: Any) -> None:
    """Render one Plotly figure with a consistent Streamlit wrapper config."""

    st.plotly_chart(
        figure,
        width="stretch",
        theme=None,
        config=PLOTLY_CONFIG,
    )


def render_metric_card_grid(cards: list[dict[str, str]]) -> None:
    """Render a ruled row of figures from label, value, and detail text."""

    markup = "".join(
        (
            "<div class='metric-card'>"
            f"<p class='metric-card__label'>{html.escape(card['label'])}</p>"
            f"<p class='metric-card__value'>{html.escape(card['value'])}</p>"
            f"<p class='metric-card__detail'>{html.escape(card['detail'])}</p>"
            "</div>"
        )
        for card in cards
    )
    st.markdown(f"<div class='metric-grid'>{markup}</div>", unsafe_allow_html=True)


def format_guardrails(policy: DecisionPolicyConfig) -> str:
    """Return the shared 'floor / cap / tolerance' clause for the caption and the brief.

    One formatter keeps the on-screen "Active guardrails" caption and the exported brief
    from ever drifting apart.
    """

    return (
        f"downside floor {format_eur(policy.minimum_p05_value_eur)}, "
        f"regret cap {format_eur(policy.maximum_p95_regret_eur)}, "
        f"EV tolerance {format_eur(policy.ev_tolerance_eur)}"
    )
