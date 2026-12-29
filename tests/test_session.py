"""Session file: format, versioning, 1.0 files, and save → load in the app.

The files in tests/fixtures/v1_0/ were written by echem-lab 1.0's own config.to_yaml,
mechanism_to_yaml and mixed_to_yaml (the code of tag echem-lab-v1.0.0), and must keep
loading: through config.from_yaml (fit_folder.py), the builder's and the mixed form's
loaders, and the app's session loader.
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from streamlit.testing.v1 import AppTest
from test_app import APP, APP_TIMEOUT, capture_downloads

from echemlab.config import (
    MIXED_CITE_LINE,
    MIXED_CITE_LINE_1_0,
    NATIVE_NOTE,
    NATIVE_NOTE_1_0,
    SESSION_VERSION,
    from_yaml,
    mechanism_from_yaml,
    mechanism_to_yaml,
    mixed_from_yaml,
    model_parts,
    read_session,
    session_to_yaml,
    to_yaml,
)
from echemlab.mechanism import MechanismSpec
from echemlab.mixed import MixedModel
from echemlab.params import Chemistry
from echemlab.surface import SurfaceModel

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "v1_0"
FIT_FIXTURES = sorted(FIXTURES.glob("fit_*.yaml"))
SERIES = Path(__file__).resolve().parents[1] / "examples" / "synthetic_scan_rate_series"
SAVE = "Save session (.yaml)"


def _app() -> AppTest:
    return AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()


def _load(at: AppTest, name: str, text: str | bytes) -> AppTest:
    """Load a session (or fit.yaml) through the sidebar's Session group."""
    raw = text.encode() if isinstance(text, str) else text
    at.sidebar.file_uploader(key="session_upload").set_value(
        [(name, raw, "application/x-yaml")]
    ).run()
    return at


# ------------------------------------------------------------------ format (no app)
def test_the_1_0_files_still_load():
    """Every fixture written by 1.0 reads with today's loaders, as what 1.0 wrote it from."""
    kinds = {
        "fit_simple_ec": Chemistry,
        "fit_builder_ece": MechanismSpec,
        "fit_surface_square": SurfaceModel,
        "fit_surface_film": SurfaceModel,
        "fit_mixed": MixedModel,
    }
    for path in FIT_FIXTURES:
        cfg = from_yaml(path.read_text(encoding="utf-8"))
        assert isinstance(cfg.chemistry, kinds[path.stem])
        got = read_session(path.read_text(encoding="utf-8"))
        assert got.kind == "fit" and got.model == cfg and got.app == {} and got.files == {}
    spec = mechanism_from_yaml((FIXTURES / "mechanism_ece.yaml").read_text(encoding="utf-8"))
    assert spec.name == "ECE" and len(spec.species) == 4
    assert (
        read_session((FIXTURES / "mechanism_ece.yaml").read_text(encoding="utf-8")).kind
        == "mechanism"
    )
    mixed = mixed_from_yaml((FIXTURES / "mixed_model.yaml").read_text(encoding="utf-8"))
    assert mixed.Ru_ohm == 30.0
    assert read_session((FIXTURES / "mixed_model.yaml").read_text(encoding="utf-8")).kind == "mixed"
    # the fit.yaml text of every model kind is unchanged since 1.0 but for its version
    # (every file 2.0 writes says schema: 2) and the native header's comment, which frames
    # Soft Potato as legacy, and the native and mixed headers' citation line; the fixtures
    # themselves stay as 1.0 wrote. The one 1.0 file on Soft Potato (fit_simple_ec) reads as
    # "auto" (retired engine) and is written back with the native header
    sp_header = ("# Units: V, cm²/s, mM, cm/s, mm², µm. Results are computed with Soft Potato:\n"
                 "# cite it as its author asks (see echem-lab/CITATION.md).\n")  # fmt: skip
    native = 0
    for path in FIT_FIXTURES:
        old = path.read_text(encoding="utf-8")
        assert old.count("\nschema: 1\n") == 1
        new = old.replace("\nschema: 1\n", "\nschema: 2\n")
        native += NATIVE_NOTE_1_0 in old
        if "  engine: softpotato\n" in old:
            assert sp_header in old
            new = new.replace(sp_header, NATIVE_NOTE).replace(
                "  engine: softpotato\n", "  engine: auto\n"
            )
        # a native or mixed header cites echem-lab, not Soft Potato
        want = new.replace(NATIVE_NOTE_1_0, NATIVE_NOTE).replace(MIXED_CITE_LINE_1_0,
                                                                 MIXED_CITE_LINE)  # fmt: skip
        written = to_yaml(from_yaml(old))
        legacy = next((k for k in ("mechanism", "surface", "mixed", "chemistry")
                       if f"\n{k}:\n" in old), None)  # fmt: skip
        if legacy is not None:
            # a mechanism, a surface or mixed model and simple mode are
            # written as a network; every other key, the header and the model it loads
            # to are the 1.0 file's
            assert written.split("\nschema:")[0] == want.split("\nschema:")[0]
            got, was = yaml.safe_load(written), yaml.safe_load(want)
            assert "network" in got and legacy not in got
            assert {k: v for k, v in got.items() if k != "network"} == {
                k: v for k, v in was.items() if k != legacy
            }
            assert from_yaml(written) == from_yaml(old)
        else:
            assert written == want
    assert native == 1  # fit_builder_ece: the one 1.0 fixture on the native engine


def test_a_session_file_is_a_fit_yaml_superset():
    """fit_folder (from_yaml) and the builder's loader read a session as the fit.yaml and
    the mechanism it holds; the session's own blocks come back as written."""
    cfg = from_yaml((FIXTURES / "fit_builder_ece.yaml").read_text(encoding="utf-8"))
    app = {"model_kind": "x", "widgets": {"sol_E0": 0.1}}
    files = {"data": [{"name": "a.txt", "sha256": "0" * 64, "size_bytes": 3}]}
    text = session_to_yaml(app, files, cfg)
    assert from_yaml(text) == cfg
    assert mechanism_from_yaml(text) == cfg.chemistry
    got = read_session(text)
    assert got.kind == "session" and got.app == app and got.files == files
    assert got.model is None and model_parts(got.config) == model_parts(
        yaml.safe_load(to_yaml(cfg))
    )
    assert "Soft Potato" in text  # the fit.yaml part keeps its citation note


def test_a_draft_session_is_not_a_fit_configuration():
    """A session saved with an incomplete model loads in the app, not in fit_folder."""
    text = session_to_yaml({"model_kind": "x"}, {}, None)
    assert read_session(text).config == {}
    with pytest.raises(ValueError, match="incomplete model"):
        from_yaml(text)


@pytest.mark.parametrize("version", [SESSION_VERSION + 1, 0, "1", True, None])
def test_a_session_this_echem_lab_cannot_read_is_refused(version):
    """A newer session (or a version that is not a number) is refused by name, by both
    readers, before anything else of it is used."""
    text = session_to_yaml({}, {}, None).replace(
        f"session: {SESSION_VERSION}", f"session: {yaml.safe_dump(version).split()[0]}"
    )
    match = "update echem-lab" if version == SESSION_VERSION + 1 else "version number"
    with pytest.raises(ValueError, match=match):
        read_session(text)
    with pytest.raises(ValueError, match=match):
        from_yaml(text)


def test_a_session_keeps_the_fit_yaml_strictness():
    """Only the session's own keys are skipped: a typo elsewhere still fails loudly."""
    cfg = from_yaml((FIXTURES / "fit_simple_ec.yaml").read_text(encoding="utf-8"))
    text = session_to_yaml({}, {}, cfg) + "max_iteration: 3\n"
    with pytest.raises(ValueError, match="unknown config keys"):
        from_yaml(text)


def test_model_parts_compare_files_with_defaults_filled_in():
    """A 1.0 file without numerics and the same model written today compare equal."""
    text = (FIXTURES / "fit_simple_ec.yaml").read_text(encoding="utf-8")
    data = yaml.safe_load(text)
    del data["numerics"]
    parts = model_parts(data)
    assert parts["numerics"] == {"rtol": 1e-8, "mesh_refine": 1.0, "engine": "auto"}
    assert parts["chemistry"] == model_parts(yaml.safe_load(text))["chemistry"]
    assert model_parts({"fit": ["x"]}) == {}


# ------------------------------------------------------------------ app helpers (no run)
def test_tables_keep_their_types_and_empty_cells():
    """A builder table through the file: dtypes, NaN in number columns, text, booleans."""
    from _drafts import blank

    from app_parts.session import frame_block, frame_from_block
    from echemlab.mechanism import TEMPLATES
    from echemlab.tables import spec_to_tables

    specs = [t() for t in TEMPLATES.values()]
    specs += [blank(s) for s in specs]  # the drafts: NaN in the number columns
    for tables in (spec_to_tables(s) for s in specs):
        for df in tables:
            block = yaml.safe_load(yaml.safe_dump(frame_block(df)))
            back = frame_from_block(block)
            pd.testing.assert_frame_equal(back, df)
    df = pd.DataFrame({"x": [1.0, np.nan], "n": pd.array([1, None], dtype="Int64")})
    assert frame_block(df)["rows"] == [[1.0, 1], [None, None]]
    pd.testing.assert_frame_equal(frame_from_block(frame_block(df)), df)


def test_values_are_checked_against_their_widget():
    """Choices must be among the widget's options, numbers finite and of its type."""
    from app_parts.session import checked, fit_key, sidebar_key

    assert checked("sol_mechanism", "ECE") == "ECE"
    with pytest.raises(ValueError, match="choices"):
        checked("sol_mechanism", "XYZ")
    assert checked("sol_n", 2.0) == 2 and isinstance(checked("sol_n", 2.0), int)
    assert isinstance(checked("sol_E0", 1), float)
    for bad in (math.nan, math.inf, "0.1", True, 10**400):
        with pytest.raises(ValueError):
            checked("sol_E0", bad)
    with pytest.raises(ValueError, match="whole number"):
        checked("sol_n", 1.5)
    for key, bad in (("sol_n", 7), ("s_T", 100.0), ("m_Ru", -1.0), ("fit_max_iter", 5),
                     ("sol_rate", 0.0), ("s_ncouples", 4)):  # fmt: skip
        with pytest.raises(ValueError, match="outside"):  # Streamlit would raise on draw
            checked(key, bad)
    with pytest.raises(ValueError, match="true or false"):
        checked("three_seg", 1)
    assert checked("fit_names_Chemistry", ["E0"]) == ["E0"]
    assert sidebar_key("s_ET2.E0") and sidebar_key("s_SQ.pKa_ox") and sidebar_key("sol_E0")
    for key in ("tpl", "sol_Ru_kept", "sol_mechanism_from_file", "m_couples3", "s_Gamma",
                "last_fit", "m_curve_csv"):  # fmt: skip
        assert not sidebar_key(key) and not fit_key(key)
    assert fit_key("lim_lo_ET1.E0") and fit_key("fit_names_SurfaceModel_film")


def test_hand_edited_tables_and_edits_are_refused_before_they_reach_a_widget():
    """A builder pH outside the 0–14 fields, or a waveform edit of a
    read-only or unknown column, is refused at load (Streamlit or the editor would crash)."""
    from app_parts.session import _wave_values, tables_block, tables_from_block
    from echemlab.mechanism import TEMPLATES
    from echemlab.tables import spec_to_tables

    block = tables_block({"tables": spec_to_tables(TEMPLATES["ECE"]()), "pH": (True, 7.0, 0)})
    assert tables_from_block(block)["pH"] == (True, 7.0, 0.0)
    for bad in ([True, 15, 7], [1, 7, 7], [True, 7, "x"], [False, 7, -1]):
        with pytest.raises(ValueError, match="pH"):
            tables_from_block({**block, "pH": bad})
    assert _wave_values({"use": False, "pH": 7.4, "E_vertex2 (V)": None}) == {
        "use": False, "pH": 7.4, "E_vertex2 (V)": None}  # fmt: skip
    for bad in ({"file": "other"}, {"from": "x"}, {"use": 1}, {"pH": "7"}, {"x": 1}, [1]):
        with pytest.raises(ValueError):
            _wave_values(bad)


def test_a_save_keeps_every_expected_file_until_it_is_back():
    """Files listed per file, not per list: a missing one, or other bytes under
    its name, keep the session's record; an extra attachment is added."""
    from app_parts.session import merged_files

    a, b = ({"name": n, "sha256": n * 64, "size_bytes": 1} for n in "ab")
    wrong_a = {**a, "sha256": "c" * 64}
    extra = {"name": "x", "sha256": "d" * 64, "size_bytes": 2}
    assert merged_files([a], [a, b]) == [a, b]
    assert merged_files([wrong_a, extra], [a, b]) == [a, b, extra]
    assert merged_files([wrong_a], None) == [wrong_a]
    assert merged_files(None, None) == []


def test_another_file_under_a_saved_name_keeps_the_saved_edit():
    """Re-attaching the wrong bytes under a session's file name first must not erase that
    file's saved waveform edit: it waits for its own bytes. An edit made on the other
    bytes replaces it."""
    from app_parts.fit_cv import apply_waveform_edits, record_waveform_edits

    row = {"use": True, "file": "a", "from": "name", "scan rate (V/s)": 0.1}
    edits = {"a": ("1", {"use": False})}
    record_waveform_edits(pd.DataFrame([row]), [row], {"a": "other"}, edits)
    assert edits == {"a": ("1", {"use": False})}
    assert apply_waveform_edits([row], {"a": "1"}, edits)[0]["use"] is False
    record_waveform_edits(pd.DataFrame([{**row, "use": False}]), [row], {"a": "other"}, edits)
    assert edits == {"a": ("other", {"use": False})}


# ------------------------------------------------------------------ the app
def _set_species_d(at: AppTest, value: float) -> None:
    """Change what the builder's species editor returned (AppTest cannot type into it)."""
    at.session_state["tables_held"]["tables"][0].loc[0, "D (cm²/s)"] = value


def _held(at: AppTest) -> dict:
    return dict(at.session_state["sidebar_held"])


@pytest.mark.slow
def test_save_then_load_reproduces_every_input(monkeypatch):
    """Every input set in every model kind, the builder's entries, Display
    and Fit data, saved, loaded into a fresh app, comes back; saving it again gives the
    same file byte for byte."""
    from app_parts.common import MIXED, SOLUTION, SURFACE
    from app_parts.fit_cv import WAVE_EDITS
    from app_parts.session import sidebar_key
    from echemlab import provenance

    downloads = capture_downloads(monkeypatch)
    at = _app()
    at.sidebar.radio(key="numerics_preset").set_value("Fast").run()
    at.sidebar.number_input(key="sol_E0").set_value(0.123).run()
    at.sidebar.radio(key="sol_kinetics").set_value("butler_volmer").run()
    at.sidebar.number_input(key="sol_k0").set_value(2.5e-3).run()
    at.sidebar.text_input(key="display_reference").input("Ag/AgCl (3 M KCl)").run()
    at.sidebar.radio(key="display_sign").set_value("us").run()
    at.sidebar.selectbox(key="figure_format").set_value("PNG").run()
    # Two builder entries: ECE edited, then EE; ECE's tables wait in tpl_kept.
    at.sidebar.selectbox(key="sol_mechanism").set_value("ECE").run()
    _set_species_d(at, 3.3e-5)  # kept by the switch below, before the editor redraws
    at.sidebar.selectbox(key="sol_mechanism").set_value("EE").run()
    at.segmented_control(key="model_kind").set_value(SURFACE).run()
    at.sidebar.selectbox(key="s_regime").set_value("Finite film (Aoki)").run()
    at.sidebar.number_input(key="s_ET1.E0").set_value(0.31).run()
    at.segmented_control(key="model_kind").set_value(MIXED).run()
    at.sidebar.number_input(key="m_rate").set_value(0.05).run()
    gamma = next(n for n in at.number_input if n.key.startswith("m_gamma"))
    gamma.set_value(3e-10).run()
    at.segmented_control(key="model_kind").set_value(SOLUTION).run()
    at.sidebar.selectbox(key="sol_mechanism").set_value("E").run()
    # Fit data on the shipped example: a waveform edit, a window, choices, a range, a unit.
    at.button(key="fit_example_load").click().run()
    sha = provenance.sha256((SERIES / "ferro_100mVs.txt").read_bytes())
    at.session_state[WAVE_EDITS] = {"ferro_100mVs.txt": (sha, {"use": False})}
    at.run()
    at.number_input(key="fit_seg_lo_1").set_value(0.0).run()
    at.number_input(key="fit_seg_hi_1").set_value(0.5).run()
    at.checkbox(key="fit_seg_use_2").uncheck().run()
    at.number_input(key="fit_max_iter").set_value(15).run()
    at.number_input(key="fit_time_limit").set_value(120).run()
    at.multiselect(key="fit_names_Chemistry").set_value(["k0_cm_s", "Cdl_uF"]).run()
    at.number_input(key="lim_lo_k0_cm_s").set_value(1e-4).run()
    next(s for s in at.selectbox if s.label.startswith("Current unit")).set_value("mA").run()
    # Diagnose's peak settings (kept when the data go and come back, too)
    at.selectbox(key="pk_base_r").set_value("two_point").run()
    at.number_input(key="pk_pr0").set_value(0.05).run()
    at.number_input(key="pk_pr1").set_value(0.45).run()
    at.selectbox(key="pk_pair").set_value(1).run()
    # Fit data's widgets are kept when the data go and come back
    at.button(key="fit_example_drop").click().run()
    at.run()  # Streamlit drops the hidden widgets' state on the next run
    dropped = yaml.safe_load(downloads[SAVE])
    assert dropped["app"]["fit"]["widgets"]["fit_max_iter"] == 15
    # without data, the fit.yaml part keeps the choices and the read
    assert dropped["fit"] == ["k0_cm_s", "Cdl_uF"] and dropped["read"]["current_unit"] == "mA"
    at.button(key="fit_example_load").click().run()
    assert at.number_input(key="fit_max_iter").value == 15
    assert not at.exception and not at.error
    held = _held(at)
    assert all(sidebar_key(k) for k in held), [k for k in held if not sidebar_key(k)]
    text = downloads[SAVE]
    saved = yaml.safe_load(text)
    # simple mode is saved as its network, marked `simple`
    assert saved["network"]["values"]["ET1.E0"] == 0.123 and "simple" in saved["network"]
    assert saved["fit"] == ["k0_cm_s", "Cdl_uF"]
    assert saved["max_iterations"] == 15 and saved["read"]["current_unit"] == "mA"
    assert saved["app"]["fit"]["example"] is True and saved["files"]["data"] == []

    at.session_state["fit_waveforms_stale"] = {"edited_rows": {0: {"use": True}}}
    downloads.clear()
    new = _load(at, "session.yaml", text)  # into the same app: nothing of it may stay
    assert "fit_waveforms_stale" not in new.session_state
    assert not new.exception and not new.error
    assert downloads[SAVE] == text  # save → load → save: nothing lost, nothing added
    assert _held(new) == held
    assert new.sidebar.number_input(key="sol_E0").value == 0.123
    assert new.sidebar.radio(key="sol_kinetics").value == "butler_volmer"
    assert new.sidebar.radio(key="numerics_preset").value == "Fast"
    assert new.sidebar.text_input(key="display_reference").value == "Ag/AgCl (3 M KCl)"
    assert new.sidebar.radio(key="display_sign").value == "us"
    assert new.sidebar.selectbox(key="figure_format").value == "PNG"
    assert new.number_input(key="fit_seg_lo_1").value == 0.0
    assert new.number_input(key="fit_seg_hi_1").value == 0.5
    assert new.number_input(key="fit_seg_lo_2").value is None
    assert not new.checkbox(key="fit_seg_use_2").value and new.checkbox(key="fit_seg_use_1").value
    assert saved["segments"] == [1] and saved["windows"] == {1: [0.0, 0.5]}
    assert new.number_input(key="fit_max_iter").value == 15
    assert new.number_input(key="fit_time_limit").value == 120
    assert new.number_input(key="lim_lo_k0_cm_s").value == 1e-4
    assert new.multiselect(key="fit_names_Chemistry").value == ["k0_cm_s", "Cdl_uF"]
    assert next(s for s in new.selectbox if s.label.startswith("Current unit")).value == "mA"
    assert saved["app"]["fit"]["widgets"]["pk_base_r"] == "two_point"
    assert new.selectbox(key="pk_base_r").value == "two_point"
    assert new.number_input(key="pk_pr0").value == 0.05
    assert new.number_input(key="pk_pr1").value == 0.45
    assert new.selectbox(key="pk_pair").value == 1
    table = new.get("data_editor")[0].value.set_index("file")
    assert not table.loc["ferro_100mVs.txt", "use"] and table["use"].sum() == 4
    # a column choice made after the load wins over the loaded one
    next(s for s in new.selectbox if s.label.startswith("Current unit")).set_value("A").run()
    new.button(key="fit_example_drop").click().run()
    new.run()
    new.button(key="fit_example_load").click().run()
    assert next(s for s in new.selectbox if s.label.startswith("Current unit")).value == "A"
    # the builder entries, the surface form and the mixed form, each where it was left
    assert new.session_state["tpl"].name.startswith("EE")
    kept_spec, kept_tables = new.session_state["tpl_kept"]["ECE"]
    assert kept_tables["tables"][0].loc[0, "D (cm²/s)"] == 3.3e-5
    new.sidebar.selectbox(key="sol_mechanism").set_value("ECE").run()
    assert new.session_state["tables_held"]["tables"][0].loc[0, "D (cm²/s)"] == 3.3e-5
    new.segmented_control(key="model_kind").set_value(SURFACE).run()
    assert new.sidebar.selectbox(key="s_regime").value == "Finite film (Aoki)"
    assert new.sidebar.number_input(key="s_ET1.E0").value == 0.31
    new.segmented_control(key="model_kind").set_value(MIXED).run()
    assert new.sidebar.number_input(key="m_rate").value == 0.05
    assert next(n for n in new.number_input if n.key.startswith("m_gamma")).value == 3e-10
    assert not new.exception and not new.error


def test_only_a_pulse_session_without_a_pulse_key_seeds_the_pulse_choice():
    """A session saved before the pulse choice had its own key seeds it
    from the shared one only for a model kind whose technique is a pulse, and without the
    names a pulse fit refuses (C_dl, a CPE's); a CV session, or one with a pulse key, is
    left as saved, so save -> load -> save adds nothing."""
    from app_parts import session as sess

    shared = {"fit_names_Chemistry": ["E0", "k0_cm_s", "Cdl_uF", "CPE.alpha"],
              "fit_names_SurfaceModel_film": ["E0", "Cdl_uF"],
              "fit_names_MixedModel": ["k0_cm_s", "CPE.alpha"]}  # fmt: skip
    for widgets in ({"sol_technique": "CV", "s_technique": "LSV"}, {}, None, ["DPV"],
                    {"sol_technique": ["DPV"]}):  # fmt: skip
        pending = {k: list(v) for k, v in shared.items()}
        sess._seed_pulse_choice(pending, widgets)
        assert pending == shared, widgets  # no pulse technique: no key added
    pending = {k: list(v) for k, v in shared.items()}
    sess._seed_pulse_choice(pending, {"sol_technique": "DPV", "s_technique": "Cyclic SWV",
                                      "m_technique": "CV"})  # fmt: skip
    assert pending == {**shared, "fit_names_Chemistry_pulse": ["E0", "k0_cm_s"],
                       "fit_names_SurfaceModel_film_pulse": ["E0"]}  # fmt: skip
    # a file that has a pulse key already chose it: nothing seeded, nothing changed
    pending = {**{k: list(v) for k, v in shared.items()}, "fit_names_MixedModel_pulse": []}
    sess._seed_pulse_choice(pending, {"sol_technique": "NPV", "m_technique": "SWV"})
    assert pending == {**shared, "fit_names_MixedModel_pulse": []}
    assert sess.pulse_refused("Cdl_uF") and sess.pulse_refused("CPE.alpha")
    assert not sess.pulse_refused("k0_cm_s")


@pytest.mark.slow
def test_a_cv_session_gains_no_pulse_choice_and_an_old_pulse_one_migrates(monkeypatch):
    """Save -> load -> save of a CV session with C_dl chosen adds no
    fit_names_Chemistry_pulse; the same file with a DPV technique (as saved before the
    pulse key existed: the pulse choice in the shared key) restores its pulse choice without Cdl_uF,
    keeps the CV choice whole, and saves again unchanged."""
    from app_parts import session as sess

    downloads = capture_downloads(monkeypatch)
    at = _app()
    at.button(key="fit_example_load").click().run()
    at.multiselect(key="fit_names_Chemistry").set_value(["E0", "Cdl_uF"]).run()
    text = downloads[SAVE]
    assert "fit_names_Chemistry_pulse" not in yaml.safe_load(text)["app"]["fit"]["widgets"]
    downloads.clear()
    new = _load(_app(), "session.yaml", text)
    assert not new.exception and not new.error, [e.value for e in new.error]
    assert downloads[SAVE] == text  # nothing added
    assert yaml.safe_load(text)["app"]["fit"][sess.PULSE_OWN_KEY] is True
    data = yaml.safe_load(text)
    data["app"]["widgets"]["sol_technique"] = "DPV"
    data["app"]["fit"]["example"] = False  # the example is a CV series
    # a session saved today with DPV before its pulse choice was drawn: no key to seed
    downloads.clear()
    _load(_app(), "dpv.yaml", yaml.safe_dump(data, allow_unicode=True))
    now = downloads[SAVE]
    assert "fit_names_Chemistry_pulse" not in yaml.safe_load(now)["app"]["fit"]["widgets"]
    downloads.clear()
    _load(_app(), "dpv_again.yaml", now)
    assert downloads[SAVE] == now
    del data["app"]["fit"][sess.PULSE_OWN_KEY]  # as saved before the pulse key existed
    old = yaml.safe_dump(data, allow_unicode=True)
    downloads.clear()
    back = _load(_app(), "old.yaml", old)
    assert not back.exception, back.exception
    widgets = yaml.safe_load(downloads[SAVE])["app"]["fit"]["widgets"]
    assert widgets["fit_names_Chemistry_pulse"] == ["E0"]  # Cdl_uF left out
    assert widgets["fit_names_Chemistry"] == ["E0", "Cdl_uF"]
    again = downloads[SAVE]
    downloads.clear()
    _load(_app(), "again.yaml", again)
    assert downloads[SAVE] == again  # the migrated file is stable


@pytest.mark.slow
def test_reattached_files_are_checked_by_hash(monkeypatch):
    """Data files are not in the session: the app lists them, takes them back when their
    bytes match, and names a file whose bytes differ (its edits are not applied)."""
    from app_parts.fit_cv import WAVE_EDITS
    from echemlab import provenance

    def up(name: str, extra: bytes = b""):
        return (name, (SERIES / name).read_bytes() + extra, "text/plain")

    downloads = capture_downloads(monkeypatch)
    at = _app()
    at.sidebar.radio(key="numerics_preset").set_value("Fast").run()
    at.file_uploader[0].set_value([up("ferro_100mVs.txt"), up("ferro_200mVs.txt")]).run()
    sha = provenance.sha256((SERIES / "ferro_200mVs.txt").read_bytes())
    at.session_state[WAVE_EDITS] = {"ferro_200mVs.txt": (sha, {"use": False})}
    at.run()
    text = downloads[SAVE]
    files = yaml.safe_load(text)["files"]["data"]
    assert [f["name"] for f in files] == ["ferro_100mVs.txt", "ferro_200mVs.txt"]
    assert files[1] == {"name": "ferro_200mVs.txt", "sha256": sha,
                        "size_bytes": len((SERIES / "ferro_200mVs.txt").read_bytes())}  # fmt: skip
    assert "ferro" not in text.split("files:")[0].split("fit:")[0]  # no data, only names

    new = _load(_app(), "session.yaml", text)
    assert any("ferro_100mVs.txt, ferro_200mVs.txt" in i.value for i in new.info)
    # a file with the saved name but other bytes: named, not counted, its edit not applied
    new.file_uploader[0].set_value([up("ferro_100mVs.txt"), up("ferro_200mVs.txt", b"\n")])
    new.run()
    errors = [e.value for e in new.error]
    assert any(e.startswith("ferro_200mVs.txt: not the data file") for e in errors), errors
    assert not any("ferro_100mVs.txt" in e for e in errors)
    table = new.get("data_editor")[0].value.set_index("file")
    assert table.loc["ferro_200mVs.txt", "use"]  # the edit was for the other bytes
    # still listed for the next save, until the right file is back
    assert [f["name"] for f in yaml.safe_load(downloads[SAVE])["files"]["data"]] == [
        "ferro_100mVs.txt", "ferro_200mVs.txt"]  # fmt: skip
    new.file_uploader[0].set_value([up("ferro_100mVs.txt")]).run()
    assert any("still to attach: ferro_200mVs.txt" in i.value for i in new.info)
    new.file_uploader[0].set_value([up("ferro_100mVs.txt"), up("ferro_200mVs.txt")]).run()
    assert not new.error
    assert any("attached again; hashes match" in c.value for c in new.caption)
    table = new.get("data_editor")[0].value.set_index("file")
    assert not table.loc["ferro_200mVs.txt", "use"]  # the right bytes: the edit applies
    new.run()
    assert not any("hashes match" in c.value for c in new.caption)  # said once, then done


@pytest.mark.slow
@pytest.mark.parametrize("path", FIT_FIXTURES, ids=lambda p: p.stem)
def test_a_1_0_fit_yaml_loads_into_the_app(monkeypatch, path):
    """A 1.0 fit.yaml in the session loader becomes the inputs that build its model: the
    session the app then saves holds the same model, electrode, technique and numerics,
    and nothing is reported as not carried over."""
    from app_parts.common import MIXED, SOLUTION, SURFACE
    from app_parts.restore import FIT_PENDING

    downloads = capture_downloads(monkeypatch)
    at = _load(_app(), path.name, path.read_bytes())
    assert not at.exception and not at.error
    assert not at.sidebar.warning, [w.value for w in at.sidebar.warning]
    cfg = from_yaml(path.read_text(encoding="utf-8"))
    kind = {Chemistry: SOLUTION, MechanismSpec: SOLUTION, SurfaceModel: SURFACE,
            MixedModel: MIXED}[type(cfg.chemistry)]  # fmt: skip
    assert at.segmented_control(key="model_kind").value == kind
    saved = yaml.safe_load(downloads[SAVE])
    want = model_parts(yaml.safe_load(path.read_text(encoding="utf-8")))
    if "  engine: softpotato\n" in path.read_text(encoding="utf-8"):
        # the retired engine reads as "auto" (no mismatch warning, asserted above);
        # the app saves the engine that runs, as for any "auto" file (test below)
        assert want["numerics"]["engine"] == "auto"
        want["numerics"]["engine"] = "native"
    # the same parts; a 1.0 `mechanism:` is saved as its `network:` now, and
    # model_parts writes both in the form the writer uses, under each file's own key
    got = model_parts(saved)
    assert sorted(got.values(), key=repr) == sorted(want.values(), key=repr)
    pending = at.session_state[FIT_PENDING]
    assert cfg.fit in pending.values() and pending["fit_max_iter"] == cfg.max_iterations
    # saved again at once, before any data: the same fit configuration (fit list, bounds,
    # iterations, columns by position) for fit_folder and for the next load
    # a CV file without `cycles` is cycle 1 in the app, written out as `cycles: 1`
    # (to fit_folder.py the missing key would mean `all`)
    no_key = "cycles" not in yaml.safe_load(path.read_text(encoding="utf-8"))
    want = replace(cfg, cycles=1) if no_key and cfg.waveform.technique == "CV" else cfg
    if "  engine: softpotato\n" in path.read_text(encoding="utf-8"):  # retired, saved as what runs
        want = replace(want, numerics=replace(cfg.numerics, engine="native"))
    assert from_yaml(downloads[SAVE]) == want
    assert saved["app"]["fit"]["columns"]["by"] == "position"
    assert any(f"Loaded {path.name} (fit.yaml)" in c.value for c in at.sidebar.caption)


@pytest.mark.slow
@pytest.mark.parametrize("line", ["  engine: auto\n", ""], ids=["auto", "no_key"])
def test_a_fit_yaml_on_auto_loads_without_a_numerics_mismatch(monkeypatch, line):
    """A fit.yaml whose numerics.engine is "auto", or absent, loads
    onto the Automatic radio with no "differ ... numerics" warning, although the inputs pin
    the engine auto resolves to (native for this ECE); a saved session writes that engine."""
    downloads = capture_downloads(monkeypatch)
    text = (FIXTURES / "fit_builder_ece.yaml").read_text(encoding="utf-8")
    assert "  engine: native\n" in text
    at = _load(_app(), "auto.yaml", text.replace("  engine: native\n", line))
    assert not at.exception and not at.error
    assert not at.sidebar.warning, [w.value for w in at.sidebar.warning]
    assert at.session_state["solver_engine"] == "auto"  # there is no radio
    assert yaml.safe_load(downloads[SAVE])["numerics"]["engine"] == "native"


@pytest.mark.slow
@pytest.mark.parametrize("old", ["native", "softpotato"])
def test_a_session_saved_on_the_old_native_choice_restores_as_automatic(old):
    """A session saved with the 1.x radio value "native" (or the 2.0-dev
    cross-check "softpotato") restores as Automatic, the only choice, not as a "not one of
    its choices" note. There is no radio now: the held key reads "auto"."""
    from app_parts.sidebar import ENGINE_KEY

    body = {"schema": 1, "session": SESSION_VERSION,
            "app": {"model_kind": "Solution", "widgets": {ENGINE_KEY: old}}}  # fmt: skip
    at = _load(_app(), "old.yaml", yaml.safe_dump(body))
    assert not at.exception and not at.error
    assert not any(ENGINE_KEY in w.value for w in at.sidebar.warning)
    assert at.session_state[ENGINE_KEY] == "auto"
    assert any(c.value == "Runs on echem-lab native." for c in at.sidebar.caption)


def test_a_mixed_file_with_one_declared_reference_matches_its_restored_model():
    """A mixed fit.yaml that declares its reference on one side only is restored with it
    on both (the working reference, _put_reference): `differences` names nothing then, where
    it named `mixed` (the file's model kept the legacy form, the app's the network form),
    and it still names a value that changed."""
    from app_parts.session import differences
    from echemlab.params import Electrode, Waveform

    ref = "Ag/AgCl (3 M KCl)"
    data = yaml.safe_load((FIXTURES / "mixed_model.yaml").read_text(encoding="utf-8"))
    data["mixed"]["surface"]["reference"] = ref
    model = mixed_from_yaml(yaml.safe_dump(data))
    restored = replace(model, solution=replace(model.solution, reference=ref),
                       surface=replace(model.surface, reference=ref))  # fmt: skip
    assert differences(data, restored, Electrode(), Waveform()) == []
    changed = replace(restored, Ru_ohm=restored.Ru_ohm + 1.0)
    assert differences(data, changed, Electrode(), Waveform()) == ["mixed"]


@pytest.mark.slow
def test_a_film_with_d_theta_names_what_the_restore_drops():
    """A fit.yaml of a film with D(θ) (tau_ratio ≠ 1) loads as the one-D_ct film the form
    can show, and the notes name D(θ) and its value, not only the `network` difference
    (the form has no field for D(θ) yet)."""
    from echemlab.config import FitConfig
    from echemlab.params import Electrode, Numerics, Waveform
    from echemlab.surface import SurfaceCouple

    film = SurfaceModel(couples=(SurfaceCouple(E0=0.2, n=1),), Gamma_mol_cm2=1e-9,
                        tau_film_s=10.0, tau_ratio=0.32)  # fmt: skip
    cfg = FitConfig(film, Electrode(), Waveform(), fit=["S.Gamma"], numerics=Numerics())
    at = _load(_app(), "m8.yaml", to_yaml(cfg))
    assert not at.exception
    notes = " | ".join(w.value for w in at.sidebar.warning)
    assert "D(θ) (tau_ratio = 0.32) is not restored" in notes, notes


@pytest.mark.slow
def test_model_files_load_and_a_mismatch_is_reported(monkeypatch):
    """A 1.0 mechanism file goes to the builder (Custom), a mixed-model file to the mixed
    form; a session whose fit.yaml part disagrees with its inputs is loaded from its inputs
    and the difference is named; a newer session is refused and changes nothing."""
    from app_parts.common import CUSTOM, MIXED

    downloads = capture_downloads(monkeypatch)
    at = _load(_app(), "m.yaml", (FIXTURES / "mechanism_ece.yaml").read_bytes())
    assert not at.exception
    assert at.sidebar.selectbox(key="sol_mechanism").value == CUSTOM
    assert at.session_state["tpl"] == mechanism_from_yaml(
        (FIXTURES / "mechanism_ece.yaml").read_text(encoding="utf-8")
    )
    assert any("Mechanism complete" in s.value for s in at.success)
    at = _load(_app(), "x.yaml", (FIXTURES / "mixed_model.yaml").read_bytes())
    assert at.segmented_control(key="model_kind").value == MIXED
    assert any("Mixed model complete" in s.value for s in at.success)
    assert not at.sidebar.warning

    at = _app()
    text = downloads[SAVE]
    data = yaml.safe_load(text)
    data["network"]["values"]["ET1.E0"] = 0.4  # hand-edited fit.yaml part, inputs left at 0
    tampered = yaml.safe_dump(data, allow_unicode=True)
    at = _load(at, "t.yaml", tampered)
    assert at.sidebar.number_input(key="sol_E0").value == 0.0
    assert any("differ from the file's fit configuration in: network" in w.value
               for w in at.sidebar.warning)  # fmt: skip
    at.run()
    assert sum("differ" in w.value for w in at.sidebar.warning) == 1  # compared once

    at.sidebar.number_input(key="sol_E0").set_value(0.05).run()
    newer = text.replace(f"session: {SESSION_VERSION}", f"session: {SESSION_VERSION + 1}")
    at = _load(at, "new.yaml", newer)
    assert any("update echem-lab" in e.value for e in at.sidebar.error)
    assert at.sidebar.number_input(key="sol_E0").value == 0.05
    # a hand-edited session: bad values and blocks are named, never crash the page
    bad = {"schema": 1, "session": 1, "app": {
        "model_kind": "Solution (Soft Potato)",
        "widgets": {"sol_E0": "high", "sol_mechanism": "XYZ", "last_fit": 1, "sol_n": 2},
        "builder": 3, "fit": {"widgets": {"fit_max_iter": 2.5, "tpl": 1}}}}  # fmt: skip
    at = _load(at, "bad.yaml", yaml.safe_dump(bad))
    assert not at.exception
    notes = " | ".join(w.value for w in at.sidebar.warning)
    for part in ("sol_E0 not restored", "sol_mechanism not restored", "last_fit: not an input",
                 "mechanism builder not restored", "fit_max_iter not restored"):  # fmt: skip
        assert part in notes, notes
    assert at.sidebar.number_input(key="sol_n").value == 2  # the good value still applies


@pytest.mark.slow
def test_the_mixed_form_is_kept_across_a_switch_of_model_kind():
    """The mixed form (layer, Γ, R_u) comes back as it was left."""
    from app_parts.common import MIXED, SOLUTION

    at = _app()
    at.segmented_control(key="model_kind").set_value(MIXED).run()
    ru = next(n for n in at.number_input if n.key.startswith("m_Ru"))
    ru.set_value(25.0).run()
    next(c for c in at.checkbox if c.key.startswith("m_gmax_on")).check().run()
    next(n for n in at.number_input if n.key.startswith("m_gmax")).set_value(7e-10).run()
    next(c for c in at.checkbox if c.key.startswith("m_gmax_on")).uncheck().run()
    at.segmented_control(key="model_kind").set_value(SOLUTION).run()
    at.segmented_control(key="model_kind").set_value(MIXED).run()
    assert next(n for n in at.number_input if n.key.startswith("m_Ru")).value == 25.0
    # Γ_max typed, then blocking switched off: kept for when it is on again
    assert at.session_state["mixed_held"]["gmax"] == 7e-10
    next(c for c in at.checkbox if c.key.startswith("m_gmax_on")).check().run()
    assert next(n for n in at.number_input if n.key.startswith("m_gmax")).value == 7e-10
    assert not at.exception


@pytest.mark.slow
def test_a_fit_yaml_saved_again_keeps_its_file_pattern(monkeypatch):
    """read.pattern survives load → save (fit_folder picks files by it)."""
    downloads = capture_downloads(monkeypatch)
    text = (
        (FIXTURES / "fit_builder_ece.yaml")
        .read_text(encoding="utf-8")
        .replace("'*.txt'", "'*.csv'")
    )
    at = _load(_app(), "csv_fit.yaml", text)
    assert not at.exception
    assert from_yaml(downloads[SAVE]) == from_yaml(text)
    assert from_yaml(downloads[SAVE]).read.pattern == "*.csv"


def test_an_old_single_fit_window_restores_on_every_segment():
    """An old session's single window (fit_window_on/lo/hi) becomes the same window
    on every segment, which fit.Sweep treats exactly as the old window; off, it is dropped.
    A fit.yaml's segments and windows become step 3's fields and come back."""
    from app_parts.session import old_window, segment_choice, segment_widgets

    on = {"fit_window_on": True, "fit_window_lo": -0.2, "fit_window_hi": 0.4, "x": 1}
    got = old_window(on)
    assert got == {"x": 1, **{f"fit_seg_lo_{k}": -0.2 for k in (1, 2, 3)},
                   **{f"fit_seg_hi_{k}": 0.4 for k in (1, 2, 3)}}  # fmt: skip
    assert old_window({**on, "fit_window_on": False}) == {"x": 1}
    assert segment_choice(got) == (None, {1: (-0.2, 0.4), 2: (-0.2, 0.4), 3: (-0.2, 0.4)})
    fields = segment_widgets([2], {2: (0.1, 0.5)})
    assert fields == {"fit_seg_use_1": False, "fit_seg_use_2": True, "fit_seg_use_3": False,
                      "fit_seg_lo_2": 0.1, "fit_seg_hi_2": 0.5}  # fmt: skip
    assert segment_choice(fields) == ([2], {2: (0.1, 0.5)})
    assert segment_widgets(None, {}) == {}


def test_a_loaded_explicit_segment_choice_is_kept_for_checking():
    """A fit.yaml's segments, and a session's partial choice, are remembered
    (working_plot.LOADED_KEY) so files lacking one of them are reported, not cut."""
    import streamlit as st

    from app_parts import session
    from app_parts.working_plot import LOADED_KEY

    st.session_state.clear()
    session._restore({"fit": {"widgets": {"fit_seg_use_1": False, "fit_seg_use_2": True,
                                          "fit_seg_use_3": True}}}, [])  # fmt: skip
    assert st.session_state[LOADED_KEY] == [2, 3]
    st.session_state.clear()
    session._restore({"fit": {"widgets": {"fit_seg_use_1": True, "fit_seg_use_2": True}}}, [])
    assert LOADED_KEY not in st.session_state


def test_peak_settings_are_session_inputs_checked_against_their_widgets():
    """Diagnose's peak settings (every wave's baselines, windows, points and range,
    the waves, the pair, smoothing, order, R_u, n, the analysis range) are saved and
    restored, each checked as its widget would; the comparison and inspection are not."""
    import streamlit as st

    from app_parts import restore as rs
    from app_parts import session
    from app_parts.session import checked, fit_key, peak_key

    for key in ("pk_base_f", "pk3_base_r", "pk_wf0", "pk2_pr1", "pk4_rng0", "pk_crop1",
                "pk_nwaves", "pk_pair", "pk_smooth", "pk_order", "pk_n", "pk_ru",
                "pk_crop_on", "pk_cycles", "pk_nic"):  # fmt: skip
        assert peak_key(key) and fit_key(key), key
    for key in ("pk_cmp_f", "pk_cmp_run", "pk_pick", "pk_pick_wave", "pk_dl_rows",
                "pk5_wf0", "pk_rng2", "pk_crop"):  # fmt: skip
        assert not peak_key(key) and not fit_key(key), key
    assert checked("pk2_base_r", "two_point") == "two_point"
    with pytest.raises(ValueError, match="choices"):
        checked("pk_base_f", "spline")
    assert checked("pk_wf0", None) is None and checked("pk_crop0", None) is None
    assert checked("pk2_pf1", 1) == 1.0 and isinstance(checked("pk2_pf1", 1), float)
    assert checked("pk_nwaves", 3.0) == 3 and isinstance(checked("pk_nwaves", 3.0), int)
    for key, bad in (("pk_nwaves", 5), ("pk_smooth", 60.0), ("pk_pair", -1), ("pk_n", 0)):
        with pytest.raises(ValueError, match="outside"):
            checked(key, bad)
    for key, bad in (("pk_wf0", math.nan), ("pk_rng1", "0.2"), ("pk_order", True)):
        with pytest.raises(ValueError):
            checked(key, bad)
    with pytest.raises(ValueError, match="whole number"):
        checked("pk_pair", 1.5)
    # the R_u, every-cycle and Nicholson toggles are booleans too
    for key in ("pk_ru", "pk_cycles", "pk_nic"):
        with pytest.raises(ValueError, match="true or false"):
            checked(key, 1)
    st.session_state.clear()
    notes = []
    session._restore({"fit": {"widgets": {"pk_nwaves": 2, "pk2_rng0": 0.4, "pk_pair": 2,
                                          "pk_base_r": "two_point", "pk_n": 9,
                                          "pk_cmp_f": ["linear"]}}}, notes)  # fmt: skip
    assert st.session_state[rs.FIT_PENDING] == {"pk_nwaves": 2, "pk2_rng0": 0.4, "pk_pair": 2,
                                                "pk_base_r": "two_point"}  # fmt: skip
    assert any(n.startswith("pk_n not restored") for n in notes)
    assert any(n.startswith("pk_cmp_f: not a Fit data input") for n in notes)


def test_background_fields_round_trip_through_fit_yaml_and_session_keys():
    """A fit.yaml's background becomes step 3's fields, and the fields (saved without
    data) rebuild it; extra windows past the fields are named; the keys are Fit keys."""
    from app_parts.session import background_choice, background_widgets, checked, fit_key
    from echemlab.background import Background

    bg = Background({1: ((0.45, 0.6),), 2: ((-0.2, -0.1), (0.4, 0.5))}, 2, 1)
    notes: list[str] = []
    fields = background_widgets(bg, notes)
    assert fields["fit_bg_on"] is True and fields["fit_bg_faradaic"] == "quadratic"
    assert fields["fit_bg_capacitive"] == "linear" and fields["fit_bg_lo_2_2"] == 0.4
    assert not notes and background_choice(fields) == bg
    assert all(fit_key(k) for k in fields)
    assert not fit_key("fit_bg_lo_1_3") and not fit_key("fit_bg_lo_0_1")
    assert checked("fit_bg_lo_1_1", None) is None
    with pytest.raises(ValueError):
        checked("fit_bg_faradaic", "cubic")
    three = Background({1: ((0.1, 0.2), (0.3, 0.4), (0.5, 0.6))}, 1, None)
    background_widgets(three, notes)
    assert notes and "the rest are left out" in notes[0]
    assert background_choice({**fields, "fit_bg_on": False}) is None


def test_a_loaded_after_blank_is_reported_not_silently_dropped():
    """after_blank is not an app field (the app sets it from the
    blanks it matches): a fit.yaml that says true is named in the load notes."""
    from app_parts.session import background_widgets
    from echemlab.background import Background

    notes: list[str] = []
    background_widgets(Background({1: ((0.45, 0.6),)}, 1, None, after_blank=True), notes)
    assert any("after_blank" in n for n in notes)


# ------------------------------------------------------------------ entries that left
DOPAMINE = "Dopamine (2e⁻/2H⁺, cyclization)"


def _body(name: str) -> dict:
    """A saved mechanism block named `name` (its content does not matter here)."""
    return {"mechanism": {"name": name, "species": [], "transfers": []}}


def test_old_entries_map_to_custom_and_say_so():
    """Dopamine becomes Custom with its own name, in the selector, the builder's entry,
    its pending entry and its kept tables; the old entry is named once."""
    from app_parts.session import _old_entries

    notes: list[str] = []
    app = {"widgets": {"sol_mechanism": DOPAMINE, "sol_E0": 0.1},
           "builder": {**_body(DOPAMINE), "entry": DOPAMINE, "kept": {"ECE": _body("ECE")},
                       "pending_entry": DOPAMINE}}  # fmt: skip
    got = _old_entries(app, notes)
    b = got["builder"]
    assert got["widgets"] == {"sol_mechanism": "Custom (builder)", "sol_E0": 0.1}
    assert (b["entry"], b["pending_entry"]) == ("Custom (builder)", "Custom (builder)")
    assert b["mechanism"]["name"] == DOPAMINE and set(b["kept"]) == {"ECE"}
    assert notes == [
        f"mechanism entry '{DOPAMINE}' is no longer in the selector: restored as "
        "'Custom (builder)', holding the same mechanism",
    ]
    assert app["builder"]["entry"] == DOPAMINE  # the loaded dict is not changed
    notes = []
    beside = _old_entries({"builder": {**_body("ECE"), "entry": "ECE",
                                       "kept": {DOPAMINE: _body(DOPAMINE)}}}, notes)  # fmt: skip
    assert set(beside["builder"]["kept"]) == {"Custom (builder)"}  # kept beside another entry
    assert beside["builder"]["kept"]["Custom (builder)"]["mechanism"]["name"] == DOPAMINE
    assert len(notes) == 1 and f"'{DOPAMINE}' is no longer in the selector" in notes[0]
    plain = {"widgets": {"sol_mechanism": "ECE"}, "builder": {"entry": "ECE", "kept": {
        "ECE": _body("ECE")}}}  # fmt: skip
    notes = []
    assert _old_entries(plain, notes) == plain and notes == []  # kept may hold the entry


def test_custom_has_one_slot_and_what_does_not_fit_is_named():
    """Dopamine as the entry replaces Custom's older copy; Dopamine kept beside a Custom
    entry, or beside a kept Custom, is not restored; both are named."""
    from app_parts.session import _old_entries

    notes: list[str] = []
    got = _old_entries({"builder": {**_body(DOPAMINE), "entry": DOPAMINE,
                                    "kept": {"Custom (builder)": _body("x")}}}, notes)  # fmt: skip
    assert got["builder"]["entry"] == "Custom (builder)" and got["builder"]["kept"] == {}
    assert got["builder"]["mechanism"]["name"] == DOPAMINE
    assert any("'Custom (builder)' held before were not restored" in n for n in notes)
    for entry, kept in (("Custom (builder)", {}), ("ECE", {"Custom (builder)": _body("x")})):
        notes = []
        saved = {**_body("y"), "entry": entry, "kept": {**kept, DOPAMINE: _body(DOPAMINE)}}
        got = _old_entries({"builder": saved}, notes)
        assert DOPAMINE not in got["builder"]["kept"]
        assert got["builder"]["kept"].get("Custom (builder)") == kept.get("Custom (builder)")
        assert any(f"kept under '{DOPAMINE}' were not restored" in n for n in notes), entry


def test_a_1_1_session_with_the_dopamine_entry_restores_on_custom(monkeypatch):
    """A session saved with Dopamine opens on Custom holding the dopamine mechanism; a
    note says so."""
    from app_parts.common import CUSTOM

    downloads = capture_downloads(monkeypatch)
    at = _app()
    at.sidebar.selectbox(key="sol_mechanism").set_value(CUSTOM).run()
    text = (FIXTURES / "mechanism_dopamine.yaml").read_bytes()
    at.file_uploader(key="mech_upload").set_value(
        [("dopamine_template.yaml", text, "application/x-yaml")]
    ).run()
    assert not at.exception
    data = yaml.safe_load(downloads[SAVE])
    data["app"]["widgets"]["sol_mechanism"] = data["app"]["builder"]["entry"] = DOPAMINE
    data["app"]["builder"]["mechanism"]["name"] = DOPAMINE  # as 1.1 saved the template
    fresh = _load(_app(), "old.yaml", yaml.safe_dump(data, allow_unicode=True, sort_keys=False))
    assert not fresh.exception
    assert fresh.sidebar.selectbox(key="sol_mechanism").value == CUSTOM
    assert any(f"'{DOPAMINE}' is no longer in the selector" in w.value
               for w in fresh.sidebar.warning)  # fmt: skip
    dop = mechanism_from_yaml((FIXTURES / "mechanism_dopamine.yaml").read_text(encoding="utf-8"))
    assert repr(fresh.session_state["tpl"]) == repr(dop)


def test_a_session_with_an_unknown_entry_opens_with_notes(monkeypatch):
    """A session naming a selector entry this version does not know (one a 1.1 build
    had, say) opens without error: the selector keeps its default, the builder keeps
    nothing of the session (not its mechanism either), and the loading notes say both."""
    downloads = capture_downloads(monkeypatch)
    at = _app()
    at.sidebar.selectbox(key="sol_mechanism").set_value("EE").run()
    assert not at.exception
    data = yaml.safe_load(downloads[SAVE])
    gone = "EE (an entry this version lacks)"
    data["app"]["widgets"]["sol_mechanism"] = data["app"]["builder"]["entry"] = gone
    fresh = _load(_app(), "old.yaml", yaml.safe_dump(data, allow_unicode=True, sort_keys=False))
    assert not fresh.exception
    assert fresh.sidebar.selectbox(key="sol_mechanism").value == "E"
    said = [w.value for w in fresh.sidebar.warning]
    assert any("sol_mechanism not restored" in w for w in said), said
    assert any("mechanism builder not restored" in w for w in said), said
    assert "tpl" not in fresh.session_state or fresh.session_state["tpl"].name != "EE"


@pytest.mark.parametrize("file", ["mechanism_ee_v1_0.yaml", "mechanism_dopamine.yaml"])
def test_the_1_0_ee_and_dopamine_template_files_still_load_into_custom(file):
    """The 1.0 template files of an EE and of dopamine load, as before, into Custom
    with their mechanism unchanged; no entry is renamed, so no note."""
    from app_parts.common import CUSTOM

    text = (FIXTURES / file).read_text(encoding="utf-8")
    at = _load(_app(), file, text)
    assert not at.exception
    assert at.sidebar.selectbox(key="sol_mechanism").value == CUSTOM
    assert repr(at.session_state["tpl"]) == repr(mechanism_from_yaml(text))
    assert not [w for w in at.sidebar.warning if "no longer in the selector" in w.value]


# ------------------------------------------------------------------ reference electrode
def _pcet_rhe():
    """1H⁺/1e⁻ couple declared vs RHE, E0 0.3 V at pH_ref 7 (test values)."""
    from echemlab.mechanism import ElectronTransfer, SpeciesSpec

    return MechanismSpec(
        "pcet", (SpeciesSpec("O", 1e-5, 1.0), SpeciesSpec("R", 1e-5)),
        (ElectronTransfer("O", "R", 0.3, protons=1),), pH=7.0, pH_ref=7.0, reference="RHE",
    )  # fmt: skip


def _transfer_e0(at: AppTest) -> float:
    """E⁰ of the builder's first transfer, as its table shows it."""
    editor = next(e for e in at.get("data_editor") if "kinetics" in e.value.columns)
    return float(editor.value["E⁰ (V)"].iloc[0])


def test_a_mechanism_file_declared_vs_rhe_loads_converted_and_relabelling_moves_nothing():
    """A file declared vs RHE (E⁰ at pH_ref 7) loads into an SHE session shifted by
    -59.16 mV × 7, with a note; switching the working reference afterwards relabels only."""
    from echemlab import reference as refel

    at = _app()
    at.sidebar.selectbox(key="display_reference_choice").set_value("SHE").run()
    at.sidebar.selectbox(key="sol_mechanism").set_value("Custom (builder)").run()
    at.file_uploader(key="mech_upload").set_value(
        [("pcet.yaml", mechanism_to_yaml(_pcet_rhe()).encode(), "application/x-yaml")]
    ).run()
    assert not at.exception
    shifted = 0.3 - 7 * refel.nernst_slope()
    assert _transfer_e0(at) == pytest.approx(shifted, abs=1e-9)
    assert any("converted from RHE to SHE" in i.value for i in at.info)
    at.sidebar.selectbox(key="display_reference_choice").set_value("Custom").run()
    at.sidebar.text_input(key="display_reference").input("SCE").run()
    assert _transfer_e0(at) == pytest.approx(shifted, abs=1e-9)
    assert not at.exception


def test_an_old_session_restores_its_free_text_reference_as_a_custom_label():
    """Sessions saved before the reference selector have only the free-text label: Custom, no
    offset, label kept, whatever the working reference was before loading."""
    at = _app()
    at.sidebar.selectbox(key="display_reference_choice").set_value("RHE").run()
    old = yaml.safe_dump(
        {
            "schema": 1,
            "session": 1,
            "app": {
                "model_kind": "Solution",
                "widgets": {"display_reference": "Ag/AgCl (3 M KCl)"},
            },
        }
    )
    new = _load(at, "old.yaml", old)
    assert not new.exception
    assert new.sidebar.selectbox(key="display_reference_choice").value == "Custom"
    assert new.sidebar.text_input(key="display_reference").value == "Ag/AgCl (3 M KCl)"
    assert new.sidebar.text_input(key="display_reference_offset").value in ("", None)


def test_a_mechanism_file_loaded_as_a_session_sets_its_declared_reference():
    """A model file opened in the Session group brings its declared reference along (no
    conversion: the file's potentials are against it)."""
    at = _load(_app(), "pcet.yaml", mechanism_to_yaml(_pcet_rhe()))
    assert not at.exception
    assert at.sidebar.selectbox(key="display_reference_choice").value == "RHE"


def test_a_mixed_file_whose_sides_declare_different_references_converts_the_surface():
    """The solution side's reference becomes the working one and
    the surface side is converted to it (SHE → RHE needs a pH: here loaded as written,
    said in the notes)."""
    from app_parts.session import NOTES
    from echemlab.config import mixed_to_yaml
    from echemlab.mechanism import ElectronTransfer, SpeciesSpec
    from echemlab.surface import SurfaceCouple

    sol = MechanismSpec("s", (SpeciesSpec("O", 1e-5, 1.0), SpeciesSpec("R", 1e-5)),
                        (ElectronTransfer("O", "R", 0.3),), reference="RHE")  # fmt: skip
    layer = SurfaceModel(couples=(SurfaceCouple(E0=0.25),), reference="SHE")
    at = _load(_app(), "mixed.yaml", mixed_to_yaml(MixedModel(sol, layer)))
    assert not at.exception
    assert at.sidebar.selectbox(key="display_reference_choice").value == "RHE"
    notes = " ".join(at.session_state[NOTES][2])
    assert "surface side" in notes and "Not converted" in notes
