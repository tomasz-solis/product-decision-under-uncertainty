"""Pick the config for this run: built-in, uploaded, or built in the form."""

from __future__ import annotations

import atexit
import copy
import json
import math
import re
import shutil
import tempfile
from hashlib import sha256
from pathlib import Path
from typing import Any

import streamlit as st
import yaml

from simulator.config import (
    extract_scenario_parameter_overrides,
    extract_scenario_simulation_overrides,
    load_config,
    validate_config,
)
from simulator.output_utils import input_label
from simulator.project_paths import (
    CONFIG_PATH,
    EVIDENCE_ARTIFACTS_DIR,
)

# What a bad config raises. Anything else is a bug and should fail where it can be seen.
_CONFIG_ERRORS = (ValueError, TypeError, KeyError)


def _persist_uploaded_config(raw: bytes) -> Path:
    """Write an uploaded config to a per-session private dir under a content hash.

    The engine consumes a path (``load_config``/``run_simulation`` re-read it on every
    rerun), so the upload must live on disk. ``mkdtemp`` gives an owner-only random
    directory rather than a world-readable predictable path, and the full SHA-256
    filename keeps the path content-addressed so the cache key stays stable and
    identical content de-duplicates.
    """

    upload_dir = st.session_state.get("_pduu_upload_dir")
    if upload_dir is None or not Path(upload_dir).exists():
        upload_dir = tempfile.mkdtemp(prefix="pduu_")
        st.session_state["_pduu_upload_dir"] = upload_dir
        atexit.register(shutil.rmtree, upload_dir, ignore_errors=True)
    path = Path(upload_dir) / f"{sha256(raw).hexdigest()}.yaml"
    if not path.exists():
        path.write_bytes(raw)
    return path


def config_problem(exc: Exception, path: Path | None = None) -> str:
    """Return what is wrong with a config, escaped for Streamlit markdown.

    The validator's message can repeat names and values from the file, so it is user text.
    """

    if isinstance(exc, UnicodeDecodeError):
        text = "The file is not UTF-8 text."
    elif isinstance(exc.__cause__, yaml.YAMLError):
        mark = getattr(exc.__cause__, "problem_mark", None)
        where = f" Look near line {mark.line + 1}." if mark else ""
        text = f"The file is not valid YAML.{where}"
    else:
        # str() of a KeyError adds quotes, so read the message itself.
        text = str(exc.args[0]) if exc.args else type(exc).__name__
        text = text.replace(f"YAML file '{path}'", "The file")
    text = " ".join(text.split())
    if not text.endswith("."):
        text += "."
    return re.sub(r"([!-/:-@\[-`{-~])", r"\\\1", text)


def _scaled_triangular(base: dict[str, Any], mode: float, upper: float) -> dict[str, Any]:
    """Move a triangular input to a new typical value, keeping its relative spread."""

    scale = mode / float(base["mode"]) if float(base["mode"]) > 0.0 else 1.0
    return {
        **base,
        "low": round(min(mode, float(base["low"]) * scale), 6),
        "mode": mode,
        "high": round(min(upper, max(mode, float(base["high"]) * scale)), 6),
    }


def build_config_from_form(base_cfg: dict[str, Any], values: dict[str, float]) -> dict[str, Any]:
    """Overlay headline economic levers from the no-YAML form onto the built-in config.

    Returns a new config dict for the caller to validate via ``validate_config``. The
    triangular params keep the built-in case's relative spread around the chosen typical
    value, so an unchanged form reproduces the built-in case.
    """

    cfg = copy.deepcopy(base_cfg)
    simulation = cfg["simulation"]
    simulation["annual_volume"] = int(values["annual_volume"])
    simulation["time_horizon_years"] = int(values["time_horizon_years"])
    simulation["discount_rate_annual"] = float(values["discount_rate_annual"])

    params = cfg["params"]
    for key, upper in (("baseline_failure_rate", 1.0), ("do_nothing_drift_cost_eur", math.inf)):
        params[key] = _scaled_triangular(params[key], float(values[key]), upper)
    for key in (
        "stabilize_core_upfront_cost_eur",
        "feature_extension_upfront_cost_eur",
        "new_capability_upfront_cost_eur",
    ):
        params[key] = {"dist": "constant", "value": float(values[key])}
    return cfg


def _render_config_builder() -> tuple[Path, str, str | None] | None:
    """Render the no-YAML config form; return an active (path, key, error) or None.

    A built config is remembered in session state so it survives reruns (e.g. while the
    guardrail sliders move) until the user clears it or uploads a file.
    """

    base_cfg = load_config(CONFIG_PATH)
    simulation = base_cfg["simulation"]
    params = base_cfg["params"]
    with st.expander("Build a config (no YAML)"):
        st.caption("Set the headline economics; the four options and their structure stay fixed.")
        values: dict[str, float] = {
            "annual_volume": st.number_input(
                "Annual volume (units)",
                min_value=1_000,
                max_value=100_000_000,
                value=int(simulation["annual_volume"]),
                step=10_000,
            ),
            "time_horizon_years": st.number_input(
                "Time horizon (years)",
                min_value=1,
                max_value=10,
                value=int(simulation["time_horizon_years"]),
                step=1,
            ),
            "discount_rate_annual": st.number_input(
                "Discount rate (annual)",
                min_value=0.0,
                max_value=0.5,
                value=float(simulation["discount_rate_annual"]),
                step=0.01,
                format="%.2f",
            ),
            "baseline_failure_rate": st.number_input(
                "Baseline failure rate (typical)",
                min_value=0.0,
                max_value=1.0,
                value=float(params["baseline_failure_rate"]["mode"]),
                step=0.01,
                format="%.2f",
            ),
            "do_nothing_drift_cost_eur": st.number_input(
                "Do-nothing drift cost / yr (EUR)",
                min_value=0.0,
                max_value=10_000_000.0,
                value=float(params["do_nothing_drift_cost_eur"]["mode"]),
                step=10_000.0,
            ),
            "stabilize_core_upfront_cost_eur": st.number_input(
                "Stabilize Core upfront (EUR)",
                min_value=0.0,
                max_value=50_000_000.0,
                value=float(params["stabilize_core_upfront_cost_eur"]["value"]),
                step=50_000.0,
            ),
            "feature_extension_upfront_cost_eur": st.number_input(
                "Feature Extension upfront (EUR)",
                min_value=0.0,
                max_value=50_000_000.0,
                value=float(params["feature_extension_upfront_cost_eur"]["value"]),
                step=50_000.0,
            ),
            "new_capability_upfront_cost_eur": st.number_input(
                "New Capability upfront (EUR)",
                min_value=0.0,
                max_value=50_000_000.0,
                value=float(params["new_capability_upfront_cost_eur"]["value"]),
                step=50_000.0,
            ),
        }
        apply_clicked = st.button("Use these values")
        clear_clicked = st.button("Clear (back to built-in)")

    if clear_clicked:
        st.session_state.pop("_pduu_form_config", None)
        return None
    if apply_clicked:
        try:
            built = build_config_from_form(base_cfg, values)
            validate_config(built)
        except _CONFIG_ERRORS as exc:
            st.session_state.pop("_pduu_form_config", None)
            return (
                Path(CONFIG_PATH),
                "default",
                f"Those values didn't make a valid config. {config_problem(exc)} "
                "Showing the built-in case.",
            )
        raw = yaml.safe_dump(built, sort_keys=False).encode("utf-8")
        path = _persist_uploaded_config(raw)
        st.session_state["_pduu_form_config"] = str(path)
        return path, sha256(raw).hexdigest(), None

    stored = st.session_state.get("_pduu_form_config")
    if stored and Path(stored).exists():
        return Path(stored), sha256(Path(stored).read_bytes()).hexdigest(), None
    return None


def _evidence_candidate_value() -> float | None:
    """Return the ready evidence-backed baseline-failure-rate candidate, if available."""

    path = EVIDENCE_ARTIFACTS_DIR / "parameter_candidates.json"
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    for candidate in payload.get("candidates", []):
        if (
            candidate.get("target_name") == "baseline_failure_rate"
            and candidate.get("candidate_status") == "candidate_ready"
            and candidate.get("candidate_value") is not None
        ):
            return float(candidate["candidate_value"])
    return None


def _overlay_evidence(cfg: dict[str, Any], value: float) -> dict[str, Any]:
    """Return a config copy whose typical baseline failure rate is the proxy's value.

    The range stays as configured. One proxy from another domain can suggest a centre, but it
    is no reason to be more certain, and a narrower range would change the pick by itself.
    """

    overlaid = copy.deepcopy(cfg)
    spec = overlaid["params"]["baseline_failure_rate"]
    if spec.get("dist") != "tri":
        raise ValueError("The proxy value needs a triangular baseline_failure_rate.")
    spec["mode"] = round(min(max(float(value), float(spec["low"])), float(spec["high"])), 6)
    return overlaid


def _apply_evidence_overlay(base_path: Path) -> tuple[Path, str, str | None]:
    """Overlay the evidence-backed baseline failure rate onto a config and persist it.

    Guards: the value flows through ``validate_config`` before use, and the overlaid config
    is content-addressed so toggling it is part of the cache key (never served stale).
    """

    candidate = _evidence_candidate_value()
    if candidate is None:
        return Path(CONFIG_PATH), "default", None
    try:
        overlaid = _overlay_evidence(load_config(base_path), candidate)
        validate_config(overlaid)
    except _CONFIG_ERRORS as exc:
        return (
            Path(CONFIG_PATH),
            "default",
            f"Couldn't apply the proxy value to this config. {config_problem(exc, base_path)} "
            "Showing the built-in case.",
        )
    raw = yaml.safe_dump(overlaid, sort_keys=False).encode("utf-8")
    return _persist_uploaded_config(raw), sha256(raw).hexdigest(), None


def resolve_data_source() -> tuple[Path, str, str | None]:
    """Render the data-source controls and return (config_path, cache_key, error).

    Sources in precedence order: a freshly uploaded ``config.yaml``, a config built from the
    no-YAML form, or the built-in case, with an optional evidence-backed overlay on top.
    Anything that fails validation falls back to the built-in case with a readable reason.
    """

    with st.sidebar:
        st.header("Data source")
        st.caption(
            "Use the built-in checkout case, upload your own config.yaml, or build one below. "
            "Each runs the same four-option model with your own costs, volumes, rates, scenarios "
            "and guardrails."
        )
        uploaded = st.file_uploader(
            "Upload config.yaml",
            type=["yaml", "yml"],
            help="Start from the template below, edit the costs, rates, and guardrails, then upload.",
        )
        st.download_button(
            "Download config template",
            data=Path(CONFIG_PATH).read_text(encoding="utf-8"),
            file_name="config.template.yaml",
            mime="text/yaml",
        )
        form_result = _render_config_builder()
        candidate = _evidence_candidate_value()
        use_evidence = st.toggle(
            "Try the public proxy's failure rate",
            key="_pduu_use_evidence",
            disabled=candidate is None,
            help=(
                f"Moves the typical checkout failure rate to {candidate:.1%}, the 13-month average of a "
                "public HM Land Registry service. The range stays the same. It is an illustration: that "
                "service is not a checkout."
                if candidate is not None
                else "No proxy value is available."
            ),
        )

    if uploaded is not None:
        raw = uploaded.getvalue()
        base_path = _persist_uploaded_config(raw)
        try:
            validate_config(load_config(base_path))
        except _CONFIG_ERRORS as exc:
            return (
                Path(CONFIG_PATH),
                "default",
                f"We couldn't use that config file. {config_problem(exc, base_path)} "
                "Check it against the template and upload it again. "
                "Showing the built-in case for now.",
            )
        base = (base_path, sha256(raw).hexdigest())
    elif form_result is not None:
        if form_result[2] is not None:
            return form_result
        base = (form_result[0], form_result[1])
    else:
        base = (Path(CONFIG_PATH), "default")

    if use_evidence and candidate is not None:
        return _apply_evidence_overlay(base[0])
    return base[0], base[1], None


def overridden_input_labels(cfg: dict[str, Any], scenario: str) -> list[str]:
    """Return the inputs the user changed that this scenario replaces with its own values."""

    built_in = load_config(CONFIG_PATH)
    labels = [
        input_label(name)
        for name in extract_scenario_parameter_overrides(cfg, scenario)
        if cfg["params"].get(name) != built_in["params"].get(name)
    ]
    labels += [
        name.replace("_", " ").capitalize()
        for name in extract_scenario_simulation_overrides(cfg, scenario)
        if cfg["simulation"].get(name) != built_in["simulation"].get(name)
    ]
    return labels
