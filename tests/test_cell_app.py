"""The cell's R_u law and R_p in the app (elements.CellResistance).

The sidebar's cell group builds the record the library takes; a refused record shows the
library's message and blocks Simulate and Fit; Simulate passes it through and records it;
Fit data offers its keys; a session or fit.yaml round-trips it as its `resistance:` block
(older files unchanged); a mixed run shows and records the g_eff it reached.
"""

from __future__ import annotations

import json
import math
from io import StringIO

import numpy as np
import pandas as pd
import pytest
import yaml
from streamlit.testing.v1 import AppTest
from test_app import APP, APP_TIMEOUT, capture_downloads, surface_app

from app_parts import cell_panel as cp
from app_parts import session as sess
from echemlab.elements import CellResistance

SAVE = "Save session (.yaml)"


# ------------------------------------------------------------------ the record
@pytest.mark.parametrize(
    "cell",
    [
        CellResistance(R_p_ohm=2e5),
        CellResistance("mixing", 300.0, 150.0, reads="mean.S1"),
        CellResistance("sigmoid", 100.0, 900.0, E_s_V=0.12, w_V=0.03),
        CellResistance("sigmoid", 100.0, 900.0, E_s_V=-0.1, w_V=0.02, R_p_ohm=1e6),
    ],
)
def test_the_group_values_of_a_record_build_it_back(cell):
    """widgets → build is the identity on every law, with and without R_p."""
    assert cp.build(cp.widgets(cell)) == cell


def test_the_default_group_builds_nothing_and_a_law_ignores_other_fields():
    """No law, no R_p: an inactive record (current() None); a law keeps only its fields."""
    assert not cp.build({}).active and cp.widgets(None) == {}
    cell = cp.build({cp.CELL_LAW: "mixing", cp.CELL_E_S: 0.3, cp.CELL_W: 0.1})
    assert math.isnan(cell.E_s_V) and math.isnan(cell.w_V)
    cell.validate()  # the generated record passes the library's own checks


def test_check_gives_the_library_messages():
    """A law beside a constant R_u, and a zero R, are refused with the library's words."""
    law = CellResistance("sigmoid", 100.0, 900.0, E_s_V=0.0, w_V=0.05)
    assert cp.check(law, 0.0) is None
    assert "replaces the model's Ru_ohm" in cp.check(law, 50.0)
    assert cp.check(CellResistance("mixing", 0.0, 150.0), 0.0)
    assert cp.check(CellResistance(R_p_ohm=1e4), 50.0) is None  # R_p behind R_u is fine


def test_the_group_keys_are_session_inputs():
    """Every field is saved and checked as a sidebar value."""
    assert all(sess.sidebar_key(k) for k in cp.KEYS)
    assert sess.checked(cp.CELL_LAW, "sigmoid") == "sigmoid"
    assert sess.checked(cp.CELL_READS, "mean.S1") == "mean.S1"
    assert sess.checked(cp.CELL_RP_ON, True) is True
    with pytest.raises(ValueError):
        sess.checked(cp.CELL_LAW, "linear")
    with pytest.raises(ValueError):
        sess.checked(cp.CELL_RP, -1.0)


def test_differences_read_an_inactive_block_as_none(monkeypatch):
    """`resistance: null`, `{}` or `{R_p_ohm: .inf}` is no record,
    as the group's current() None: no false "resistance differs"; an active block that the
    group does not hold is reported."""
    import streamlit as st

    monkeypatch.setattr(st, "session_state", {})
    for block in (None, {}, {"R_p_ohm": math.inf}):
        assert sess.differences({"resistance": block}, None, None, None) == []
    assert sess.differences({"resistance": {"R_p_ohm": 1e4}}, None, None, None) == ["resistance"]


# ------------------------------------------------------------------ Simulate
@pytest.mark.slow  # ~4.6 s alone: two layer runs behind the law on the native core
def test_a_sigmoid_law_simulates_and_a_refused_one_says_why(monkeypatch):
    """Surface layer behind a sigmoid law: at C_dl = 0 the library refuses it (its message
    shown); with a capacitor (the CPE at α = 1, simulated through the law) it runs and the
    manifest records the block; with a constant R_u as well, the panel's refusal shows and
    nothing is simulated."""
    from app_parts import sidebar as sbar

    downloads = capture_downloads(monkeypatch)
    at = surface_app()
    at.sidebar.selectbox(key=cp.CELL_LAW).set_value("sigmoid").run()
    assert any("give C_dl > 0" in e.value for e in at.error)
    at.radio(key=sbar.SIM_CAP_KIND).set_value(sbar.CAP_CPE).run()
    at.number_input(key=sbar.SIM_CPE_ALPHA).set_value(1.0).run()
    assert not at.exception and not at.error
    man = json.loads(downloads["Manifest (JSON)"])
    assert man["resistance"] == {"law": "sigmoid", "R_red_ohm": 100.0, "R_ox_ohm": 1000.0,
                                 "E_s_V": 0.0, "w_V": 0.05}  # fmt: skip
    at.sidebar.number_input(key="s_Ru").set_value(50.0).run()
    assert any("replaces the model's Ru_ohm" in e.value for e in at.sidebar.error)
    assert any("Nothing simulated" in e.value for e in at.error)


def test_rp_with_a_cpe_at_zero_ru_runs_in_the_library_and_skips_the_checks(monkeypatch):
    """R_p beside a CPE at R_u = 0 used to label the total with R_p's
    leak as `faradaic_A`. With the cell the CPE is the library's, no Faradaic column is
    claimed, and the closed-form checks stand aside."""
    from app_parts import sidebar as sbar

    downloads = capture_downloads(monkeypatch)
    at = surface_app()
    at.radio(key=sbar.SIM_CAP_KIND).set_value(sbar.CAP_CPE).run()
    alone = pd.read_csv(StringIO(downloads["Curve (CSV)"]))  # CPE added by the app
    at.sidebar.checkbox(key=cp.CELL_RP_ON).check().run()
    at.sidebar.number_input(key=cp.CELL_RP).set_value(1e4).run()
    assert not at.exception and not at.error
    curve = pd.read_csv(StringIO(downloads["Curve (CSV)"]))
    assert "faradaic_A" not in curve and "cpe_A" not in curve
    # the same CPE, now the library's, plus R_p's leak E/R_p (exact at R_u = 0)
    leak = curve["current_A"] - alone["current_A"]
    scale = float(np.max(np.abs(curve["potential_V"]))) / 1e4
    assert np.allclose(leak, curve["potential_V"] / 1e4, rtol=0, atol=0.02 * scale)
    assert "library" in json.loads(downloads["Manifest (JSON)"])["capacitance"]["added_to"]
    assert any("No closed-form check" in c.value for c in at.caption)
    assert not any(m.label.startswith("Peak current") for m in at.metric)


# ------------------------------------------------------------------ session round trip
def test_the_group_round_trips_through_a_session(monkeypatch):
    """Save → load → save: the block and the group's values come back as they were; a
    session without the block opens with no law and no R_p."""
    downloads = capture_downloads(monkeypatch)
    at = surface_app()
    at.sidebar.selectbox(key=cp.CELL_LAW).set_value("mixing").run()
    at.sidebar.number_input(key=cp.CELL_R_OX).set_value(2000.0).run()
    at.sidebar.checkbox(key=cp.CELL_RP_ON).check().run()
    at.sidebar.number_input(key=cp.CELL_RP).set_value(5e5).run()
    assert not at.exception
    text = downloads[SAVE]
    block = {"law": "mixing", "R_red_ohm": 100.0, "R_ox_ohm": 2000.0, "reads": "S1",
             "R_p_ohm": 5e5}  # fmt: skip
    assert yaml.safe_load(text)["resistance"] == block
    downloads.clear()
    new = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    new.sidebar.file_uploader(key="session_upload").set_value(
        [("s.yaml", text.encode(), "application/x-yaml")]
    ).run()  # fmt: skip
    new.run()
    assert not new.exception
    assert new.sidebar.selectbox(key=cp.CELL_LAW).value == "mixing"
    assert new.sidebar.number_input(key=cp.CELL_R_OX).value == 2000.0
    assert new.sidebar.number_input(key=cp.CELL_RP).value == 5e5
    assert not any("resistance" in w.value for w in new.warning)  # no "differs" report
    assert yaml.safe_load(downloads[SAVE])["resistance"] == block

    old = yaml.safe_load(text)
    del old["resistance"]
    for key in cp.KEYS:  # a session saved by an older version
        old["app"]["widgets"].pop(key, None)
    back = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    back.sidebar.file_uploader(key="session_upload").set_value(
        [("old.yaml", yaml.safe_dump(old).encode(), "application/x-yaml")]
    ).run()  # fmt: skip
    back.run()
    assert not back.exception
    assert back.sidebar.selectbox(key=cp.CELL_LAW).value == cp.LAW_NONE
    assert "resistance" not in yaml.safe_load(downloads[SAVE])


# ------------------------------------------------------------------ Fit data
def test_fit_data_offers_the_law_and_rp_keys_and_exports_the_block(monkeypatch):
    """A law in the cell group adds its keys to *Parameters to fit*, R_p adds R_p; a CPE
    behind the law is not refused by the app; fit.yaml carries the block and the
    chosen keys, and fit.yaml loads back (config's own checks)."""
    from test_film_cpe_app import _cpe_fit_app

    from echemlab.config import from_yaml

    downloads = capture_downloads(monkeypatch)
    at = _cpe_fit_app()
    pick = "fit_names_SurfaceModel"
    at.sidebar.selectbox(key=cp.CELL_LAW).set_value("sigmoid").run()
    at.sidebar.checkbox(key=cp.CELL_RP_ON).check().run()
    options = at.multiselect(key=pick).options
    for label in ("R_u law: R_red (Ω)", "R_u law: E_s (V)", "R_p, parallel resistance (Ω)"):
        assert label in options
    at.multiselect(key=pick).set_value(["S.Gamma", "Cdl_uF", "Ru.R_ox", "R_p"]).run()
    assert not at.exception
    # (Simulate, drawn too, shows the library's C_dl = 0 refusal of this layer: not Fit's)
    assert not next(b for b in at.button if b.label == "Fit").disabled
    text = downloads["Export config (fit.yaml)"]
    cfg = from_yaml(text)
    assert cfg.resistance == CellResistance("sigmoid", 100.0, 1000.0, E_s_V=0.0, w_V=0.05,
                                            R_p_ohm=1e6)  # fmt: skip
    assert {"Ru.R_ox", "R_p"} <= set(cfg.fit)
    # back to the constant R_u: the law's keys leave the options and the export
    at.sidebar.selectbox(key=cp.CELL_LAW).set_value(cp.LAW_NONE).run()
    at.sidebar.checkbox(key=cp.CELL_RP_ON).uncheck().run()
    assert "R_p, parallel resistance (Ω)" not in at.multiselect(key=pick).options
    assert from_yaml(downloads["Export config (fit.yaml)"]).resistance is None


# ------------------------------------------------------------------ mixed g_eff
def test_a_mixed_run_shows_and_records_the_reached_g_eff(monkeypatch):
    """metadata["g_eff"] of a mixed run is a caption under the currents and a
    manifest key. The run is the default mixed model's, its
    metadata given the note as mixed._law_notes writes it."""
    from test_app import mixed_app

    from app_parts import mixed_form

    real = mixed_form.simulate_mixed

    def with_note(*args, **kwargs):
        sim = real(*args, **kwargs)
        sim.metadata["g_eff"] = "g_eff = g·Σx reached 2.5 (entered νGθ_T = 2)"
        return sim

    monkeypatch.setattr(mixed_form, "simulate_mixed", with_note)
    downloads = capture_downloads(monkeypatch)
    at = mixed_app()
    assert not at.exception
    assert any("reached 2.5" in c.value for c in at.caption)
    assert "reached 2.5" in json.loads(downloads["Manifest (JSON)"])["g_eff"]


def test_a_session_with_no_fit_choice_still_restores_its_block():
    """Filtering the fit list can leave
    `fit: []`; read_session then hands no model (a draft-like file) but
    keeps the raw block, which the group restores."""
    from echemlab import config
    from echemlab.params import Electrode, Waveform
    from echemlab.surface import SurfaceCouple, SurfaceModel

    cell = CellResistance(R_p_ohm=1e5)
    cfg = config.FitConfig(chemistry=SurfaceModel(couples=(SurfaceCouple(E0=0.1),)),
                           electrode=Electrode(), waveform=Waveform("CV", -0.2, 0.4, 0.1),
                           fit=[], resistance=cell)  # fmt: skip
    sf = config.read_session(config.session_to_yaml({}, {}, cfg))
    assert sf.model is None
    assert cp.build(sess.resistance_widgets(sf.config, [])) == cell


def test_search_ranges_of_tau_ratio_behind_a_law_pass_the_fit_check():
    """Behind a law the fit narrows S.tau_ratio (fit._bounds with the
    cell); the untouched range the tab shows must be that one, not block the fit."""
    from dataclasses import replace

    from test_ru_law_surface import FILM

    from app_parts import fit_cv
    from echemlab.params import Electrode

    law = CellResistance("sigmoid", 100.0, 900.0, E_s_V=0.0, w_V=0.05)
    film = replace(FILM, tau_ratio=3.0)
    _, error = fit_cv.search_limits(film, ["S.tau_ratio"], True, Electrode(), law)
    assert error is None


def test_a_refused_cell_disables_the_export_and_fit(monkeypatch):
    """A refused cell is None to the tab, so fit.yaml would drop it;
    the export and Fit are disabled while it is refused."""
    from test_film_cpe_app import _cpe_fit_app

    at = _cpe_fit_app()
    at.multiselect(key="fit_names_SurfaceModel").set_value(["S.Gamma", "Cdl_uF"]).run()
    at.sidebar.number_input(key="s_Ru").set_value(50.0).run()
    no_cell = at.session_state["fit_inputs"]
    at.sidebar.selectbox(key=cp.CELL_LAW).set_value("sigmoid").run()
    # refused, the cell is None as without one: the fingerprint still tells them apart, so
    # a fit run without a cell is not shown as current for the refused setup
    assert at.session_state["fit_inputs"] != no_cell
    assert any("replaces the model's Ru_ohm" in e.value for e in at.sidebar.error)
    assert next(b for b in at.button if b.label == "Fit").disabled
    export = [d for d in at.get("download_button") if "fit.yaml" in str(d.proto.label)]
    assert export and all(d.proto.disabled for d in export)


def test_the_surface_manifest_copies_the_engine_note(monkeypatch):
    """A run the native core took whatever the engine choice (a law
    or R_p behind R_u) says so in its metadata; the manifest copies that note."""
    from app_parts import simulate_tab as simt

    real = simt.simulate_surface

    def with_note(*args, **kwargs):
        sim = real(*args, **kwargs)
        sim.metadata["engine_note"] = "ran on the native core (test note)"
        return sim

    monkeypatch.setattr(simt, "simulate_surface", with_note)
    downloads = capture_downloads(monkeypatch)
    at = surface_app()
    assert not at.exception
    assert json.loads(downloads["Manifest (JSON)"])["engine_note"].endswith("(test note)")
