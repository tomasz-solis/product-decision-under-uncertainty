"""Cached model runs, and the published results they are checked against."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from simulator.analytics import (
    decision_diagnostics,
    driver_analysis,
    summarize_results,
    value_of_information,
)
from simulator.app_state import AppOutputs, PublishedGovernance
from simulator.artifact_freshness import build_artifact_metadata, compare_artifact_metadata
from simulator.assumption_switches import (
    SWITCH_WORLDS,
    AssumptionPoint,
    assumption_grid,
)
from simulator.config import (
    DecisionPolicyConfig,
    apply_scenario,
    get_analysis_settings,
    get_decision_policy,
    get_declared_model_version,
    get_seed,
    get_simulation_settings,
    load_config,
)
from simulator.decision_rules import decision_rule_comparison
from simulator.policy import (
    build_policy_eligibility_table,
    payoff_delta_diagnostic,
    policy_frontier_analysis,
    policy_frontier_grid,
    select_recommendation,
)
from simulator.project_paths import (
    ASSUMPTION_REGISTRY_PATH,
    CASE_STUDY_ARTIFACTS_DIR,
    CONFIG_PATH,
    GENERATOR_SCRIPT_PATH,
    PARAMETER_REGISTRY_PATH,
)
from simulator.provenance import (
    build_assumption_manifest,
    load_assumption_registry,
    load_parameter_registry,
    validate_parameter_registry,
)
from simulator.reporting import build_case_study_artifacts
from simulator.simulation import (
    apply_policy_to_scenarios,
    run_all_scenarios,
    run_simulation,
    status_quo_failure_loss,
)


@st.cache_data(show_spinner=False, max_entries=16)
def _compute_simulation(
    config_path: str,
    n_worlds: int,
    seed: int,
    scenario: str,
) -> dict[str, Any]:
    """Run the threshold-independent Monte Carlo layer (cached, no guardrail args).

    The guardrail thresholds are a policy overlay that never change the simulated
    worlds, so the expensive sampling/analytics live here keyed only on the run
    settings. Moving a guardrail slider then hits this cache instead of re-simulating.
    """

    results = run_simulation(config_path, n_worlds=n_worlds, seed=seed, scenario=scenario)
    return {
        "results": results,
        "summary": summarize_results(results),
        "diagnostics": decision_diagnostics(results),
        "driver_analysis": driver_analysis(results),
        "value_of_information": value_of_information(results),
        "scenario_results": run_all_scenarios(config_path, n_worlds=n_worlds, seed=seed),
    }


@st.cache_data(show_spinner=False, max_entries=16)
def compute_assumption_grid(
    config_path: str, n_worlds: int, seed: int, scenario: str
) -> list[AssumptionPoint]:
    """Rerun the options with each input held at several values (cached, no guardrail args)."""

    return assumption_grid(
        config_path, scenario=scenario, seed=seed, n_worlds=min(n_worlds, SWITCH_WORLDS)
    )


@st.cache_data(show_spinner=False, max_entries=64)
def compute_outputs(
    config_path: str,
    n_worlds: int,
    seed: int,
    scenario: str,
    minimum_p05_value_eur: float,
    maximum_p95_regret_eur: float,
    ev_tolerance_eur: float,
) -> AppOutputs:
    """Assemble app outputs: the cached sim layer plus a cheap guardrail-dependent overlay.

    ``config_path`` is content-addressed for uploads, so it keys the cache on content
    without a separate hash. The three guardrail values feed only the fast policy layer,
    so dragging a threshold re-runs the recommendation/frontier but not the simulation.
    """

    cfg = load_config(config_path)
    analysis = get_analysis_settings(cfg)
    policy = DecisionPolicyConfig(
        name=get_decision_policy(cfg).name,
        minimum_p05_value_eur=float(minimum_p05_value_eur),
        maximum_p95_regret_eur=float(maximum_p95_regret_eur),
        ev_tolerance_eur=float(ev_tolerance_eur),
    )
    sim = _compute_simulation(config_path, int(n_worlds), int(seed), str(scenario))
    results = sim["results"]
    summary = sim["summary"]
    diagnostics = sim["diagnostics"]

    simulation_settings = get_simulation_settings(apply_scenario(cfg, scenario))
    simulation_settings["n_worlds"] = int(n_worlds)
    simulation_settings["scenario"] = str(scenario)

    recommendation = select_recommendation(summary, diagnostics, policy)
    policy_eligibility = build_policy_eligibility_table(summary, diagnostics, policy)
    payoff_delta = payoff_delta_diagnostic(results, recommendation, analysis)
    frontier = policy_frontier_analysis(summary, diagnostics, policy, recommendation)
    frontier_grid = policy_frontier_grid(summary, diagnostics, policy, recommendation)
    return AppOutputs(
        simulation_settings=simulation_settings,
        results=results,
        summary=summary,
        diagnostics=diagnostics,
        driver_analysis=sim["driver_analysis"],
        value_of_information=sim["value_of_information"],
        scenario_results=apply_policy_to_scenarios(sim["scenario_results"], policy),
        recommendation=recommendation,
        policy_eligibility=policy_eligibility,
        payoff_delta=payoff_delta,
        policy_frontier=frontier,
        policy_frontier_grid=frontier_grid,
        decision_rules=decision_rule_comparison(
            results, recommendation, status_quo_failure_loss(results, simulation_settings)
        ),
    )


def load_published_governance() -> PublishedGovernance:
    """Load the published governance summaries plus live manifest counts.

    Deliberately uncached: the freshness verdict compares the committed metadata
    against live fingerprints of the current code/config/lockfile. Caching it for
    the server's lifetime would pin a stale verdict, so regenerating artifacts in a
    side terminal would still show the "do not match" banner until a restart. The
    work here is light (YAML loads + hashing ~20 small files); the Monte Carlo run
    stays cached separately.
    """

    cfg = load_config(CONFIG_PATH)
    parameter_registry = validate_parameter_registry(
        load_parameter_registry(PARAMETER_REGISTRY_PATH),
        cfg["params"],
    )
    manifest = build_assumption_manifest(
        cfg,
        parameter_registry,
        load_assumption_registry(ASSUMPTION_REGISTRY_PATH),
    )
    manifest_counts = {
        "params": len(manifest["params"]),
        "simulation": len(manifest["simulation"]),
        "decision_policy": len(manifest["decision_policy"]),
        "analysis": len(manifest["analysis"]),
        "dependencies": len(manifest["dependencies"]),
        "scenarios": len(manifest["scenarios"]),
    }
    simulation = get_simulation_settings(cfg)
    live_metadata = build_artifact_metadata(
        cfg=cfg,
        config_path=Path(CONFIG_PATH),
        parameter_registry_path=Path(PARAMETER_REGISTRY_PATH),
        assumption_registry_path=Path(ASSUMPTION_REGISTRY_PATH),
        generator_script_path=GENERATOR_SCRIPT_PATH,
        n_worlds=int(simulation["n_worlds"]),
        seed=int(get_seed(cfg)),
        annual_volume=int(simulation["annual_volume"]),
        time_horizon_years=int(simulation["time_horizon_years"]),
        discount_rate_annual=float(simulation["discount_rate_annual"]),
        published_scenario=str(simulation["scenario"]),
    )

    metadata_path = CASE_STUDY_ARTIFACTS_DIR / "metadata.json"
    stability_runs_path = CASE_STUDY_ARTIFACTS_DIR / "stability_runs.json"
    stability_path = CASE_STUDY_ARTIFACTS_DIR / "stability_summary.json"
    evidence_path = CASE_STUDY_ARTIFACTS_DIR / "evidence_summary.json"
    if (
        metadata_path.exists()
        and stability_runs_path.exists()
        and stability_path.exists()
        and evidence_path.exists()
    ):
        metadata = _load_json(metadata_path)
        evidence_summary = _load_json(evidence_path)
        freshness = compare_artifact_metadata(metadata, live_metadata)
        return PublishedGovernance(
            metadata=metadata,
            stability_runs=pd.DataFrame(_load_json(stability_runs_path)),
            stability_summary=_load_json(stability_path),
            evidence_summary=evidence_summary,
            manifest_counts=manifest_counts,
            freshness_status=freshness.status,
            freshness_message=freshness.guidance,
            stale_fields=freshness.mismatched_fields,
            evidence_note_path=str(evidence_summary.get("note_artifact_path", "")),
            frontier_semantics="full-option switch frontier",
        )

    fallback = build_case_study_artifacts(CONFIG_PATH)
    return PublishedGovernance(
        metadata=fallback.metadata,
        stability_runs=fallback.stability_runs,
        stability_summary=fallback.stability_summary,
        evidence_summary=fallback.evidence_summary,
        manifest_counts=manifest_counts,
        freshness_status="unknown",
        freshness_message=(
            "Published governance artifacts were missing, so the app rebuilt them live."
        ),
        stale_fields=(),
        evidence_note_path=str(fallback.evidence_summary.get("note_artifact_path", "")),
        frontier_semantics="full-option switch frontier",
    )


def _load_json(path: Path) -> dict[str, Any]:
    """Read a JSON file and return the parsed dict."""

    return json.loads(path.read_text(encoding="utf-8"))


def build_current_metadata(
    cfg: dict[str, Any],
    *,
    n_worlds: int,
    seed: int,
    scenario: str,
    scenario_metadata: dict[str, dict[str, str]],
    outputs: AppOutputs,
) -> dict[str, Any]:
    """Build the metadata payload used in the recommendation summary and brief."""

    return {
        "seed": int(seed),
        "n_worlds": int(n_worlds),
        "scenario": str(scenario),
        "scenario_label": str(scenario_metadata.get(scenario, {}).get("label", scenario)),
        "annual_volume": int(outputs.simulation_settings["annual_volume"]),
        "time_horizon_years": int(outputs.simulation_settings["time_horizon_years"]),
        "discount_rate_annual": float(outputs.simulation_settings["discount_rate_annual"]),
        "declared_model_version": get_declared_model_version(cfg),
    }
