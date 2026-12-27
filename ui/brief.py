"""The one-page decision brief, as Markdown and HTML."""

from __future__ import annotations

import html
import re
from typing import Any

import pandas as pd

from simulator.app_state import AppOutputs
from simulator.assumption_switches import AssumptionSwitchRow
from simulator.config import DecisionPolicyConfig
from simulator.output_utils import labeled_option
from simulator.policy import RecommendationResult
from simulator.presentation import (
    HIGHEST_EV_ELIGIBLE_TEXT,
    assumption_switch_display_table,
    eligibility_display_table,
    frontier_display_table,
    summary_display_table,
)
from simulator.report_markdown import recommendation_lines
from simulator.serialization import markdown_table
from ui.common import format_guardrails


def _verdict_line(recommendation: RecommendationResult) -> str:
    """One-sentence plain-English verdict for the hero and the exported brief."""

    label = labeled_option(recommendation.selected_option)
    if recommendation.selected_reason_type == "guardrails_relaxed_highest_ev":
        return (
            f"We recommend {label}, which has the highest expected value. "
            "No option clears both guardrails."
        )
    if recommendation.selected_reason_type == "only_option_passing_guardrails":
        return f"We recommend {label}, the only option that clears both guardrails."
    if recommendation.selected_reason_type == "ev_tolerance_override":
        return f"We recommend {label}. It is inside the EV tolerance band and wins on lower regret."
    return f"We recommend {label}. It {HIGHEST_EV_ELIGIBLE_TEXT}."


def _md_inline_to_html(text: str) -> str:
    """Convert the small markdown subset used in brief bullets to safe HTML."""

    escaped = html.escape(text)
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"`(.+?)`", r"<code>\1</code>", escaped)
    return escaped


def build_decision_brief(
    outputs: AppOutputs,
    current_metadata: dict[str, Any],
    selected_policy: DecisionPolicyConfig,
    switches: list[AssumptionSwitchRow],
) -> tuple[str, str]:
    """Return a one-page board readout as (markdown, self-contained html).

    Reuses the same recommendation wording and display tables the app renders,
    so an exported brief never drifts from what the stakeholder saw on screen.
    """

    rec_lines = recommendation_lines(outputs.recommendation, outputs.summary, current_metadata)
    verdict = _verdict_line(outputs.recommendation)
    policy_line = f"Guardrails: {format_guardrails(selected_policy)}."
    title = f"Decision brief: {current_metadata.get('scenario_label', 'Published case')}"
    tables = {
        "Option payoffs": summary_display_table(outputs.summary),
        "Guardrail eligibility": eligibility_display_table(outputs.policy_eligibility),
        "Limits that would change the call": frontier_display_table(
            pd.DataFrame(outputs.policy_frontier["frontier_rows"])
        ),
    }
    if switches:
        tables["Assumptions that would change the call"] = assumption_switch_display_table(switches)
    disclaimer = (
        "Generated from the Product Decision Under Uncertainty app. The recommendation is an "
        "output of the configured risk preferences, not a substitute for them. Inputs come from "
        "the config this run used and were not checked against real outcomes. Payoffs count "
        "changes from today."
    )

    markdown_lines = [
        f"# {title}",
        "",
        f"**{verdict}**",
        "",
        "## Recommendation",
        *rec_lines,
        "",
        f"- {policy_line}",
    ]
    for heading, table in tables.items():
        markdown_lines.extend(["", f"## {heading}", "", markdown_table(table)])
    markdown_lines.extend(["", f"_{disclaimer}_"])
    markdown = "\n".join(markdown_lines)

    bullets = "".join(f"<li>{_md_inline_to_html(line.lstrip('- '))}</li>" for line in rec_lines)
    sections = "".join(
        f"<h2>{html.escape(heading)}</h2>{table.to_html(index=False, border=0, classes='t')}"
        for heading, table in tables.items()
    )
    brief_html = (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>{html.escape(title)}</title><style>"
        "body{font-family:'Hanken Grotesk','Helvetica Neue',Arial,sans-serif;"
        "max-width:900px;margin:2rem auto;padding:0 1.25rem;color:#15171a;line-height:1.45}"
        "h1{font-size:1.5rem;margin-bottom:.25rem}h2{font-size:1.05rem;margin-top:1.5rem}"
        "ul{padding-left:1.1rem}table.t{border-collapse:collapse;width:100%;font-size:.85rem;margin-top:.25rem}"
        "table.t th,table.t td{border-bottom:1px solid #c6c9cc;padding:6px 9px 6px 0;text-align:left}"
        "table.t th{border-bottom-color:#15171a}.muted{color:#5b6068;font-size:.8rem;margin-top:1.5rem}"
        "@media(max-width:640px){table.t{display:block;overflow-x:auto}}"
        "</style></head><body>"
        f"<h1>{html.escape(title)}</h1>"
        f"<p><strong>{html.escape(verdict)}</strong></p>"
        f"<h2>Recommendation</h2><ul>{bullets}</ul>"
        f"<p>{_md_inline_to_html(policy_line)}</p>{sections}"
        f"<p class='muted'>{html.escape(disclaimer)}</p></body></html>"
    )
    return markdown, brief_html
