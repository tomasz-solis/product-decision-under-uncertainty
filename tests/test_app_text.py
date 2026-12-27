"""Tests for truthful app wording around published results and reruns."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from simulator.app_state import PublishedGovernance
from simulator.output_utils import build_run_context
from ui.call import governance_warning_message, published_case_caption


def test_build_run_context_marks_exploratory_reruns() -> None:
    """Non-published settings should be labeled as exploratory reruns."""

    context = build_run_context(
        selected_settings={
            "scenario": "reliability_crisis",
            "scenario_label": "Reliability crisis",
            "seed": 7,
            "n_worlds": 5000,
        },
        published_settings={
            "scenario": "mid_range_pressure",
            "scenario_label": "Mid-range pressure",
            "seed": 42,
            "n_worlds": 20000,
        },
    )

    assert context["heading"] == "Run summary: Reliability crisis"
    assert context["matches_published"] is False
    assert "Exploratory rerun" in str(context["note"])
    assert "Mid-range pressure" in str(context["note"])


def test_build_run_context_names_changed_guardrails_and_inputs() -> None:
    """Moving a limit makes a run exploratory even with the published scenario and seed."""

    published: dict[str, int | str] = {
        "scenario": "mid_range_pressure",
        "scenario_label": "Mid-range pressure",
        "seed": 42,
        "n_worlds": 20000,
        "guardrails": "floor EUR -300,000",
        "inputs": "the built-in config",
    }
    context = build_run_context({**published, "guardrails": "floor EUR -400,000"}, published)
    assert context["matches_published"] is False
    assert "also changes the guardrails" in str(context["note"])
    assert build_run_context(published, published)["matches_published"] is True


def test_app_source_uses_selected_run_language() -> None:
    """The app should separate the published case from interactive reruns."""

    files = [Path("app.py"), *sorted(Path("ui").glob("*.py"))]
    source = "\n".join(path.read_text(encoding="utf-8") for path in files)

    assert "Base run summary" not in source
    assert "build_run_context" in source
    assert "published_case_caption()" in source
    assert "default scenario" in published_case_caption()
    assert "Guardrail eligibility" in source
    assert "Published-case stability" in source
    assert "Provenance and evidence" in source
    assert "Freshness status" in source
    assert "full-option switch frontier" in source
    assert "st.warning" in source
    assert "<h1 class='lab-call__headline'>" in source
    assert "What would change the call" in source
    assert "use_container_width" not in source


def test_governance_warning_message_flags_stale_artifacts() -> None:
    """The app should surface a warning message when published artifacts are stale."""

    governance = PublishedGovernance(
        metadata={},
        stability_runs=pd.DataFrame(),
        stability_summary={},
        evidence_summary={},
        manifest_counts={},
        freshness_status="stale",
        freshness_message="Published governance artifacts do not match the current code.",
        stale_fields=("code_sha256",),
        evidence_note_path="artifacts/evidence/public_data_profile.md",
        frontier_semantics="full-option switch frontier",
    )

    assert "do not match" in str(governance_warning_message(governance))
