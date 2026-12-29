"""Fit data without a complete model: steps 1-2 work on the data alone.

Simulate and Series keep their gating; Fit data always draws its upload, waveform table,
blanks, working plot and peak diagnostics, and blocks steps 3-5 with the reason the form or
the text gave. Across the three model kinds, both input modes (Tables, Text) and valid,
empty and invalid models; transitions keep the uploads and never show a stale fit; old
sessions with the "Solution (Soft Potato)" label restore as "Solution".
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest
import yaml
from streamlit.testing.v1 import AppTest
from test_app import APP, APP_TIMEOUT

from app_parts import working_plot as wp
from app_parts.common import MIXED, OLD_KINDS, SOLUTION, SURFACE, note_problem

SERIES = Path(__file__).resolve().parents[1] / "examples" / "synthetic_scan_rate_series"
ECE = "A + e = B\nB = C [irreversible]\nC + e = D"


def _app() -> AppTest:
    return AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()


def _steps(at: AppTest) -> dict[int, str]:
    """{step number: header line} of the Fit tab's numbered steps."""
    out = {}
    for m in at.markdown:
        found = re.match(r"#### (\d) · (.*)", m.value, re.DOTALL)
        if found:
            out[int(found.group(1))] = found.group(2)
    return out


def _fit_tab(at: AppTest):
    return next(t for t in at.tabs if t.label == "Fit data")


def _upload(at: AppTest, names=("ferro_100mVs.txt", "ferro_200mVs.txt")) -> AppTest:
    """Two files of the shipped series through Fit data's own uploader (not the example)."""
    files = [(n, (SERIES / n).read_bytes(), "text/plain") for n in names]
    _fit_tab(at).file_uploader[0].set_value(files).run()
    return at


def _uploaded(at: AppTest) -> list[str]:
    return [f.name for f in _fit_tab(at).file_uploader[0].value or []]


def _assert_data_steps_without_fit(at: AppTest, reason: str) -> None:
    """Steps 1-2 drawn and working; 3-5 blocked with `reason`; no Fit button, no result."""
    assert not at.exception, at.exception
    steps = _steps(at)
    assert "✓" in steps[1], steps[1]  # data read
    assert "Diagnose" in steps[2]
    assert all("✗" in steps[k] for k in (3, 4, 5)), steps
    assert reason.lower() in steps[3].lower(), steps[3]
    tab = _fit_tab(at)
    assert any(i.value.startswith("Complete the model to fit: ")
               and reason.lower() in i.value.lower() for i in tab.info)  # fmt: skip
    # the peak table (no fit needed) and the working plot are there
    assert any("Peaks of the measured data" in m.value for m in tab.markdown)
    assert any("Working plot" in m.value for m in tab.markdown)
    assert not [b for b in at.button if b.label == "Fit"]
    # Use as fit start waits for a model
    assert at.button(key="fit_start_use").disabled
    estimates = [d.value for d in tab.dataframe if "estimate" in d.value.columns]
    assert estimates and estimates[0]["estimate"].iloc[0].startswith("E₁/₂")
    # no fit fingerprint without a model: an earlier fit can never pass for current
    assert at.session_state["fit_inputs"] is None


# ------------------------------------------------------------------ no app
def test_note_problem_keeps_the_first_item_and_counts_the_rest(monkeypatch):
    """The reason is the form's first problem, cut to one line, with how many follow."""
    from types import SimpleNamespace

    from app_parts import common

    fake = SimpleNamespace(session_state={})
    monkeypatch.setattr(common, "st", fake)
    note_problem(["", "D of species A is empty.", "k is empty"])
    assert fake.session_state["model_problem"] == (
        "D of species A is empty (and 1 more, listed above)"
    )
    note_problem(["x" * 400])
    assert len(fake.session_state["model_problem"]) == 160
    assert fake.session_state["model_problem"].endswith("…")
    fake.session_state.clear()
    note_problem([" "])  # nothing to say: nothing recorded
    assert fake.session_state == {}


def test_without_a_model_the_plot_offers_only_the_diagnose_fields():
    """Step 3 is not drawn without a model, so the plot does not fill its windows."""
    with_fit = wp.targets(2)
    without = wp.targets(2, fit_targets=False)
    assert any(t.startswith(("fit:", "bg:")) for t in with_fit)
    assert not any(t.startswith(("fit:", "bg:")) for t in without)
    assert set(without) <= set(with_fit) and without


def test_the_old_solution_label_maps_to_the_new_one():
    """The kind is named by the model, not the engine; old sessions map over."""
    assert SOLUTION == "Solution" and OLD_KINDS == {"Solution (Soft Potato)": SOLUTION}


# ------------------------------------------------------------------ app
def test_header_puts_the_title_alone_and_the_controls_below():
    """Title, then Model and Text | Tables on the next row; the label says Solution."""
    at = _app()
    assert not at.exception
    assert at.title[0].value == "echem-lab"
    kind = at.segmented_control(key="model_kind")
    assert kind.value == SOLUTION and list(kind.options) == [SOLUTION, SURFACE, MIXED]
    assert at.segmented_control(key="mech_mode").value == "Tables"
    # no Soft Potato pointer or footer; the native default run owes it nothing
    notices = " ".join(i.value for i in at.info)
    assert "Soft Potato" not in notices


def test_solution_tables_incomplete_then_valid_keeps_the_uploads(draft_templates):
    """Solution in Tables: valid → incomplete builder → valid. The uploads stay, the steps
    follow the model, and the fit fingerprint comes back the same for the same inputs."""
    at = _upload(_app())
    assert not at.exception
    steps = _steps(at)
    assert "✗" not in steps[3] and [b for b in at.button if b.label == "Fit"]
    at.run()  # the first draw of step 3 fills its fields: the fingerprint settles after it
    valid_inputs = at.session_state["fit_inputs"]
    assert valid_inputs
    at.sidebar.selectbox(key="sol_mechanism").set_value("Custom (builder)").run()
    assert _uploaded(at) == ["ferro_100mVs.txt", "ferro_200mVs.txt"]
    _assert_data_steps_without_fit(at, "still to fill in")
    # Simulate and Series keep their gating
    assert sum(i.value.startswith("Complete the mechanism to simulate") for i in at.info) == 2
    at.sidebar.selectbox(key="sol_mechanism").set_value("E").run()
    assert not at.exception
    assert _uploaded(at) == ["ferro_100mVs.txt", "ferro_200mVs.txt"]
    assert "✗" not in _steps(at)[3] and at.session_state["fit_inputs"] == valid_inputs


def _text_session(kind: str, text: str) -> str:
    """A session saved in Text mode with `text` and nothing valid before it."""
    return yaml.safe_dump({"schema": 1, "session": 1, "app": {
        "model_kind": kind, "text": {"mode": "Text", "text": text}}})  # fmt: skip


@pytest.mark.slow
def test_solution_text_incomplete_and_with_errors():
    """Solution in Text: a text with values still empty blocks the fit; an error keeps the
    last valid mechanism, so the reason stays; a text never valid says it has
    errors, and an empty one that it is empty."""
    from test_session import _load

    at = _app()
    at.segmented_control(key="mech_mode").set_value("Text").run()
    _upload(at)
    assert "✗" not in _steps(at)[3]  # the quick form's E, as text: complete
    at.text_area(key="mech_text").input(ECE).run()  # parses; its values are still empty
    _assert_data_steps_without_fit(at, "still to fill in")
    at.text_area(key="mech_text").input("A + e = ").run()
    _assert_data_steps_without_fit(at, "still to fill in")  # the last valid ECE runs
    assert _uploaded(at) == ["ferro_100mVs.txt", "ferro_200mVs.txt"]
    at = _load(at, "t.yaml", _text_session(SOLUTION, "A + e = "))
    assert not at.exception
    _assert_data_steps_without_fit(at, "the mechanism text has errors")
    at = _load(at, "e.yaml", _text_session(SOLUTION, ""))
    _assert_data_steps_without_fit(at, "the mechanism text is empty")


@pytest.mark.slow
def test_surface_invalid_in_tables_and_incomplete_in_text():
    """Surface: an unsupported combination (Frumkin + Marcus) blocks the fit with
    validate()'s reason; in Text a layer with values still empty does."""
    at = _app()
    at.segmented_control(key="model_kind").set_value(SURFACE).run()
    _upload(at)
    assert "✗" not in _steps(at)[3]
    at.sidebar.selectbox(key="s_regime").set_value("Frumkin interactions (one couple)").run()
    at.sidebar.radio(key="s_kinetics").set_value("marcus").run()
    assert any("Surface model not supported" in e.value for e in at.error)
    _assert_data_steps_without_fit(at, "surface model not supported: Marcus kinetics")
    assert any(i.value.startswith("Nothing to simulate") for i in at.info)
    at.sidebar.radio(key="s_kinetics").set_value("nernst").run()
    assert "✗" not in _steps(at)[3] and _uploaded(at)
    at.segmented_control(key="mech_mode").set_value("Text").run()
    at.text_area(key="mech_text").input("X(ads) = Y(ads) + e").run()
    assert at.segmented_control(key="model_kind").value == SURFACE
    _assert_data_steps_without_fit(at, "still to fill in")
    assert _uploaded(at) == ["ferro_100mVs.txt", "ferro_200mVs.txt"]


@pytest.mark.slow
def test_mixed_incomplete_in_tables_and_text(draft_templates):
    """Mixed: the default form (empty builder constants), its text, and an empty text."""
    from test_session import _load

    at = _app()
    at.segmented_control(key="model_kind").set_value(MIXED).run()
    _upload(at)
    labels = [t.label for t in at.tabs]  # nested tabs (peak settings) follow Fit data
    assert labels[:2] == ["Simulate", "Fit data"] and "Series" not in labels
    assert labels[-2:] == ["Manual", "About"]
    _assert_data_steps_without_fit(at, "still to fill in")
    assert any(i.value.startswith("Complete the mixed model to simulate") for i in at.info)
    at.segmented_control(key="mech_mode").set_value("Text").run()
    assert at.segmented_control(key="model_kind").value == MIXED
    _assert_data_steps_without_fit(at, "still to fill in")
    # a switch of kind keeps the uploads too
    at.segmented_control(key="mech_mode").set_value("Tables").run()
    at.segmented_control(key="model_kind").set_value(SOLUTION).run()
    assert not at.exception and _uploaded(at) == ["ferro_100mVs.txt", "ferro_200mVs.txt"]
    assert "✗" not in _steps(at)[3]
    at = _load(at, "m.yaml", _text_session(MIXED, ""))
    assert at.segmented_control(key="model_kind").value == MIXED
    _assert_data_steps_without_fit(at, "the mechanism text is empty")


def test_suggested_values_with_and_without_a_model(draft_templates):
    """Without a model only the median E₁/₂ is shown and nothing can be applied; with the
    quick-form E model the full table maps to its parameters."""
    at = _app()
    at.sidebar.selectbox(key="sol_mechanism").set_value("Custom (builder)").run()
    _upload(at, tuple(sorted(p.name for p in SERIES.glob("*.txt"))))
    tab = _fit_tab(at)
    est = next(d.value for d in tab.dataframe if "estimate" in d.value.columns)
    e_half = float(est["value"].iloc[0])
    assert np.isfinite(e_half) and 0.15 < e_half < 0.3  # the series' E⁰′ = 0.22 V
    assert np.isnan(est["value"].iloc[1])
    assert at.button(key="fit_start_use").disabled
    at.sidebar.selectbox(key="sol_mechanism").set_value("E").run()
    tab = _fit_tab(at)
    assert not [d for d in tab.dataframe if "estimate" in d.value.columns]
    assert not at.button(key="fit_start_use").disabled  # E⁰ has a value and is ticked


def test_chronoamperometry_waits_for_the_model(draft_templates):
    """CA: step 1 reads the transient, the Cottrell fit says what the model lacks."""
    t = np.linspace(0.01, 2.0, 200)
    i = 1e-6 / np.sqrt(t)
    csv = "Time (s),Current (A)\n" + "\n".join(f"{a:.6g},{b:.6g}" for a, b in zip(t, i))
    at = _app()
    at.sidebar.selectbox(key="sol_technique").set_value("CA").run()
    at.sidebar.selectbox(key="sol_mechanism").set_value("Custom (builder)").run()
    _fit_tab(at).file_uploader[0].set_value([("ca.csv", csv.encode(), "text/csv")]).run()
    assert not at.exception
    steps = _steps(at)
    assert "✓" in steps[1] and "✗" in steps[2] and "still to fill in" in steps[2]
    assert not [b for b in at.button if b.label == "Fit Cottrell"]


def test_an_old_session_restores_its_label_and_the_example_with_an_invalid_model(
    monkeypatch, draft_templates
):
    """An older session ("Solution (Soft Potato)") restores as Solution; one saved
    with an incomplete builder and the example brings the data and diagnostics back, with
    the fit blocked."""
    from test_app import capture_downloads
    from test_session import SAVE, _load

    at = _app()
    old = {"schema": 1, "session": 1, "app": {"model_kind": "Solution (Soft Potato)"}}
    at = _load(at, "old.yaml", yaml.safe_dump(old))
    assert not at.exception
    assert at.segmented_control(key="model_kind").value == SOLUTION
    assert not any("model kind not restored" in w.value for w in at.sidebar.warning)

    downloads = capture_downloads(monkeypatch)
    at = _app()
    at.sidebar.selectbox(key="sol_mechanism").set_value("Custom (builder)").run()
    at.button(key="fit_example_load").click().run()
    _assert_data_steps_without_fit(at, "still to fill in")
    text = downloads[SAVE]
    saved = yaml.safe_load(text)
    assert saved["app"]["model_kind"] == SOLUTION and saved["app"]["fit"]["example"] is True
    new = _load(_app(), "s.yaml", text)
    assert not new.exception
    _assert_data_steps_without_fit(new, "still to fill in")
