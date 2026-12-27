"""Tests that run the whole page, and the config errors a user can cause."""

from __future__ import annotations

import copy
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import streamlit
import yaml
from streamlit.testing.v1 import AppTest

from simulator.assumption_switches import assumption_grid
from simulator.config import load_config, validate_config
from simulator.project_paths import CONFIG_PATH
from simulator.simulation import run_simulation
from ui import data_source

_ZERO_WIDTH = ("do_nothing_drift_cost_eur", "baseline_failure_rate")


def _run_page() -> AppTest:
    """Run app.py once. The first run of a config takes a few seconds."""

    page = AppTest.from_file("../app.py", default_timeout=300).run()
    assert not page.exception
    return page


def _config_bytes(**changes: object) -> bytes:
    """Return the built-in config with some ``simulation`` values replaced."""

    cfg = copy.deepcopy(load_config(CONFIG_PATH))
    cfg["simulation"].update(changes)
    return yaml.safe_dump(cfg, sort_keys=False).encode("utf-8")


def _upload(monkeypatch: pytest.MonkeyPatch, raw: bytes) -> None:
    """Make the file uploader return ``raw``. AppTest cannot drive it."""

    monkeypatch.setattr(
        streamlit, "file_uploader", lambda *args, **kwargs: SimpleNamespace(getvalue=lambda: raw)
    )


def _plain(markdown: str) -> str:
    """Return escaped markdown as the reader sees it."""

    return re.sub(r"\\(.)", r"\1", markdown)


def _without(name: str) -> bytes:
    """Return the built-in config with one parameter removed."""

    cfg = copy.deepcopy(load_config(CONFIG_PATH))
    del cfg["params"][name]
    return yaml.safe_dump(cfg, sort_keys=False).encode("utf-8")


@pytest.mark.parametrize("parameter", _ZERO_WIDTH)
def test_zero_width_input_runs_and_is_not_searched(tmp_path: Path, parameter: str) -> None:
    """A zero drift cost or failure rate is a known value, not a crash."""

    cfg = copy.deepcopy(load_config(CONFIG_PATH))
    cfg["params"][parameter] = {"dist": "tri", "low": 0.0, "mode": 0.0, "high": 0.0}
    for scenario in cfg["scenarios"].values():
        scenario.get("parameter_overrides", {}).pop(parameter, None)
    validate_config(cfg)
    path = tmp_path / "zero.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    results = run_simulation(path, n_worlds=1_000)

    assert (results[parameter] == 0.0).all()
    searched = {point.parameter for point in assumption_grid(path, n_worlds=1_000)}
    assert searched and parameter not in searched


@pytest.mark.parametrize(
    "label", ["Do-nothing drift cost / yr (EUR)", "Baseline failure rate (typical)"]
)
def test_the_page_works_with_a_zero_typed_into_the_form(label: str) -> None:
    """The no-YAML form turns a zero into a zero-width input, and the page still renders."""

    page = _run_page()
    next(box for box in page.number_input if box.label == label).set_value(0.0)
    next(button for button in page.button if button.label == "Use these values").click()

    page.run()

    assert not page.exception
    assert any("Running your config" in note.value for note in page.info)


def test_the_built_in_page_keeps_what_matters_and_splits_the_rest_into_tabs() -> None:
    """The call, its brief and the limits stay up front. Repeated tables are gone."""

    page = _run_page()

    labels = [tab.label for tab in page.tabs]
    assert labels[:4] == ["Payoffs", "Limits and assumptions", "Drivers (descriptive)", "Reference"]
    captions = [caption.value for caption in page.caption]
    assert any("Inputs are synthetic" in text for text in captions)
    assert (
        "On expected value, knowing extension uptake exactly before deciding is worth at most "
        "about €72k in this model."
    ) in captions
    downloads = [element.proto.label for element in page.get("download_button")]
    assert downloads.count("Decision brief (HTML)") == 1
    assert downloads.count("Decision brief (Markdown)") == 1
    assert "Plain-language readout" not in [expander.label for expander in page.expander]

    cfg = load_config(CONFIG_PATH)
    selected = cfg["simulation"]["scenario"]
    described = [
        name for name, entry in cfg["scenarios"].items() if entry["description"] in captions
    ]
    assert described == [selected]
    bold = [item.value for item in page.markdown if item.value.startswith("**")]
    assert "**Diagnostics**" in bold
    assert "**Secondary comparison frontier**" in bold
    assert "**Scenario table**" in bold
    assert not {"**Summary**", "**Guardrail eligibility**", "**Policy frontier**"} & set(bold)
    subheaders = [item.value for item in page.subheader]
    for heading in (
        "What would change the call",
        "Guardrail eligibility",
        "Assumption switches",
        "Driver analysis",
        "Published-case stability",
        "Provenance and evidence",
    ):
        assert heading in subheaders


_BAD_FILES = {
    "text in a number": (
        _config_bytes(annual_volume="lots"),
        "'simulation.annual_volume' must be an integer",
    ),
    "negative volume": (
        _config_bytes(annual_volume=-5),
        "'simulation.annual_volume' must be positive",
    ),
    "misspelled key": (
        _config_bytes(anual_volume=5),
        "Unknown field(s) in 'simulation': anual_volume",
    ),
    "too many runs": (
        _config_bytes(n_worlds=100_001),
        "'simulation.n_worlds' must be at most 100,000",
    ),
    "missing parameter": (
        _without("cost_per_failure_eur"),
        "Config is missing required parameters: cost_per_failure_eur",
    ),
    "negative seed": (
        yaml.safe_dump({**load_config(CONFIG_PATH), "project": {"seed": -1}}).encode("utf-8"),
        "'project.seed' must be zero or more",
    ),
    "number too large": (
        _config_bytes(discount_rate_annual=10**400),
        "Field 'simulation.discount_rate_annual' must be a finite number",
    ),
    "volume too large": (
        _config_bytes(annual_volume=10**400),
        "Field 'simulation.annual_volume' must be a finite number",
    ),
    "horizon too long": (
        _config_bytes(time_horizon_years=51),
        "'simulation.time_horizon_years' must be at most 50",
    ),
    "broken YAML": (b"simulation: [1, 2\n", "The file is not valid YAML. Look near line 2."),
    "not text": (b"\xff\xfe\x00\x01", "The file is not UTF-8 text."),
    "a list": (b"- one\n- two\n", "The file must have a mapping at the root."),
}


@pytest.mark.parametrize("name", list(_BAD_FILES))
def test_a_bad_config_names_the_problem(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """Each bad file says what is wrong and falls back to the built-in case."""

    raw, problem = _BAD_FILES[name]
    _upload(monkeypatch, raw)

    path, key, error = data_source.resolve_data_source()

    assert (path, key) == (Path(CONFIG_PATH), "default")
    assert error is not None and problem in _plain(error)


def test_config_error_escapes_the_text_it_repeats(monkeypatch: pytest.MonkeyPatch) -> None:
    """A key from the file cannot become a link, an image or HTML."""

    hostile = "<img src=x> ![a](http://x) `b` $c$"
    _upload(monkeypatch, _config_bytes(**{hostile: 1}))

    error = data_source.resolve_data_source()[2]

    assert error is not None and hostile in _plain(error)
    assert r"\<img src\=x\> \!\[a\]\(http\:\/\/x\) \`b\` \$c\$" in error


def test_an_unexpected_error_is_not_reported_as_a_bad_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A bug has to fail where it can be seen."""

    _upload(monkeypatch, _config_bytes())

    def broken(cfg: object) -> None:
        raise RuntimeError("bug")

    monkeypatch.setattr(data_source, "validate_config", broken)
    with pytest.raises(RuntimeError, match="bug"):
        data_source.resolve_data_source()


def test_proxy_overlay_says_why_it_cannot_apply(tmp_path: Path) -> None:
    """The proxy needs a range to move inside, and the message says so."""

    cfg = copy.deepcopy(load_config(CONFIG_PATH))
    cfg["params"]["baseline_failure_rate"] = {"dist": "constant", "value": 0.1}
    path = tmp_path / "constant.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    error = data_source._apply_evidence_overlay(path)[2]

    assert error is not None and "triangular baseline_failure_rate" in _plain(error)


def test_the_page_shows_the_run_limit_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """A file over the limit keeps its message on screen."""

    _upload(monkeypatch, _config_bytes(n_worlds=200_000))

    page = _run_page()

    assert any("at most 100,000" in _plain(warning.value) for warning in page.warning)
