"""Simulate's capacitance in the sidebar's Electrode group (none, C_dl or CPE).

A C_dl of x µF gives today's CPE current at α = 1, Q = x, at R_u = 0 and behind R_u (where
the library runs it as the ideal capacitor on the Kirchhoff row, without a Simulate button);
a technique without a ramp shows the choice disabled with its reason; a session keeps the
new keys, and one saved with the old CPE checkbox opens on the matching choice.
"""

from __future__ import annotations

import json
from io import StringIO

import numpy as np
import pandas as pd
import pytest
import yaml
from streamlit.testing.v1 import AppTest
from test_app import APP, APP_TIMEOUT, capture_downloads, mixed_app, surface_app

from app_parts import session as sess
from app_parts import sidebar as sbar
from app_parts import simulate_tab as simt

SAVE = "Save session (.yaml)"


def _load(at: AppTest, name: str, text: str) -> AppTest:
    """Load a session file into the running app, as the sidebar's uploader does."""
    at.sidebar.file_uploader(key="session_upload").set_value(
        [(name, text.encode(), "application/x-yaml")]
    ).run()  # fmt: skip
    return at.run()


def _curve(downloads: dict) -> pd.DataFrame:
    """The last Simulate run's curve CSV."""
    return pd.read_csv(StringIO(downloads["Curve (CSV)"]))


def _cdl_then_cpe(at: AppTest, downloads: dict, x: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(curve with C_dl = x µF, curve with the CPE at α = 1, Q = x) of the app as it is."""
    at.sidebar.radio(key=sbar.SIM_CAP_KIND).set_value(sbar.CAP_CDL).run()
    at.sidebar.number_input(key=sbar.SIM_CDL).set_value(x).run()
    assert not at.exception and not at.error
    cdl = _curve(downloads)
    at.sidebar.radio(key=sbar.SIM_CAP_KIND).set_value(sbar.CAP_CPE).run()
    at.sidebar.number_input(key=sbar.SIM_CPE_Q).set_value(x).run()
    at.sidebar.number_input(key=sbar.SIM_CPE_ALPHA).set_value(1.0).run()
    assert not at.exception and not at.error
    return cdl, _curve(downloads)


def test_cdl_equals_the_cpe_at_alpha_one_with_and_without_ru(monkeypatch):
    """Solution model: C_dl = 2 µF and the CPE at α = 1, Q = 2 give the same current at
    R_u = 0 (added by the app, cdl_A / cpe_A kept) and behind R_u = 100 Ω (the library's
    capacitor, run at once: no Simulate button). The manifest names a C_dl as such."""
    downloads = capture_downloads(monkeypatch)
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    cdl, cpe = _cdl_then_cpe(at, downloads, 2.0)
    assert np.array_equal(cdl["current_A"], cpe["current_A"])
    assert np.array_equal(cdl["cdl_A"], cpe["cpe_A"]) and (cdl["cdl_A"].abs() > 0).any()
    v = at.sidebar.number_input(key="sol_rate").value
    mid = len(cdl) // 4  # middle of the forward sweep (cathodic here): |C_dl·v|
    assert np.isclose(abs(cdl["cdl_A"].iloc[mid]), 2e-6 * v, rtol=1e-9, atol=0)

    at.sidebar.number_input(key="sol_Ru").set_value(100.0).run()  # the CPE (α = 1) first
    assert not any(b.label == "Simulate" for b in at.button)  # the capacitor's row: no root
    assert any("Kirchhoff row, inside current_A" in c.value for c in at.caption)
    cpe_behind = _curve(downloads)
    at.sidebar.radio(key=sbar.SIM_CAP_KIND).set_value(sbar.CAP_CDL).run()
    assert not at.exception and not at.error
    assert not any(b.label == "Simulate" for b in at.button)
    cdl_behind = _curve(downloads)
    assert "cdl_A" not in cdl_behind and "faradaic_A" not in cdl_behind
    assert np.array_equal(cdl_behind["current_A"], cpe_behind["current_A"])
    man = json.loads(downloads["Manifest (JSON)"])
    assert man["capacitance"]["kind"] == "cdl" and man["capacitance"]["C_dl_uF"] == 2.0
    assert "Kirchhoff row" in man["capacitance"]["notes"][1]

    # without a capacitance behind R_u the root path still waits for its Simulate button
    at.sidebar.radio(key=sbar.SIM_CAP_KIND).set_value(sbar.CAP_NONE).run()
    assert any(b.label == "Simulate" for b in at.button)


def test_surface_cdl_equals_the_cpe_at_alpha_one_behind_ru(monkeypatch):
    """Surface layer: C_dl and the CPE at α = 1 agree at R_u = 0 and behind R_u."""
    downloads = capture_downloads(monkeypatch)
    at = surface_app()
    cdl, cpe = _cdl_then_cpe(at, downloads, 3.0)
    assert np.array_equal(cdl["current_A"], cpe["current_A"])
    at.sidebar.number_input(key="s_Ru").set_value(50.0).run()
    cpe_behind = _curve(downloads)
    at.sidebar.radio(key=sbar.SIM_CAP_KIND).set_value(sbar.CAP_CDL).run()
    assert not at.exception and not at.error
    assert np.array_equal(_curve(downloads)["current_A"], cpe_behind["current_A"])


def test_mixed_model_takes_a_cdl_as_one_more_part(monkeypatch):
    """Mixed model: the C_dl is its own part of the total (cdl_A), named C_dl."""
    downloads = capture_downloads(monkeypatch)
    at = mixed_app()
    at.sidebar.radio(key=sbar.SIM_CAP_KIND).set_value(sbar.CAP_CDL).run()
    assert not at.exception and not at.error
    curve = _curve(downloads)
    parts = curve["current_layer_A"] + curve["current_solution_A"] + curve["cdl_A"]
    total = curve["current_A"].to_numpy()
    assert np.allclose(total, parts, rtol=0, atol=1e-9 * np.abs(total).max())
    assert json.loads(downloads["Manifest (JSON)"])["capacitance"]["kind"] == "cdl"


def test_a_technique_without_a_ramp_shows_the_choice_disabled_with_its_reason(monkeypatch):
    """CA and a staircase: the radio is disabled, the reason shown, nothing added; the
    choice is kept and comes back with a ramp."""
    downloads = capture_downloads(monkeypatch)
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.sidebar.radio(key=sbar.SIM_CAP_KIND).set_value(sbar.CAP_CDL).run()
    for technique in ("CA", "Staircase CV"):
        at.sidebar.selectbox(key="sol_technique").set_value(technique).run()
        assert not at.exception
        radio = at.sidebar.radio(key=sbar.SIM_CAP_KIND)
        assert radio.disabled and radio.value == sbar.CAP_CDL
        assert sbar.SIM_CAP_RAMP_ONLY in [c.value for c in at.sidebar.caption]
        assert not any(n.key == sbar.SIM_CDL for n in at.sidebar.number_input)
        assert "capacitance" not in json.loads(downloads["Manifest (JSON)"])
    at.sidebar.selectbox(key="sol_technique").set_value("CV").run()
    assert not at.sidebar.radio(key=sbar.SIM_CAP_KIND).disabled
    assert json.loads(downloads["Manifest (JSON)"])["capacitance"]["kind"] == "cdl"


def test_the_new_keys_round_trip_and_old_sessions_migrate(monkeypatch):
    """Save → load: kind and C_dl come back. A session saved with the earlier CPE checkbox opens on
    the CPE (on, its Q kept) or on none (off), and nothing is reported as left out."""
    downloads = capture_downloads(monkeypatch)
    at = surface_app()
    at.sidebar.radio(key=sbar.SIM_CAP_KIND).set_value(sbar.CAP_CDL).run()
    at.sidebar.number_input(key=sbar.SIM_CDL).set_value(4.5).run()
    saved = yaml.safe_load(downloads[SAVE])
    widgets = saved["app"]["widgets"]
    assert widgets[sbar.SIM_CAP_KIND] == "cdl" and widgets[sbar.SIM_CDL] == 4.5
    assert sbar.SIM_CPE_ON not in widgets
    new = _load(AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run(), "s.yaml",
                yaml.safe_dump(saved, allow_unicode=True))  # fmt: skip
    assert not new.exception and not new.error
    assert new.sidebar.radio(key=sbar.SIM_CAP_KIND).value == sbar.CAP_CDL
    assert new.sidebar.number_input(key=sbar.SIM_CDL).value == 4.5

    for on, kind in ((True, sbar.CAP_CPE), (False, sbar.CAP_NONE)):
        old = {k: v for k, v in widgets.items() if k not in (sbar.SIM_CAP_KIND, sbar.SIM_CDL)}
        old |= {sbar.SIM_CPE_ON: on, sbar.SIM_CPE_Q: 7.0, sbar.SIM_CPE_ALPHA: 0.9}
        text = yaml.safe_dump({**saved, "app": {**saved["app"], "widgets": old}},
                              allow_unicode=True)  # fmt: skip
        new = _load(AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run(), "old.yaml", text)
        assert not new.exception and not new.error
        assert new.sidebar.radio(key=sbar.SIM_CAP_KIND).value == kind
        assert not any(sbar.SIM_CPE_ON in str(w.value) for w in new.sidebar.warning)
        if on:
            assert new.sidebar.number_input(key=sbar.SIM_CPE_Q).value == 7.0
            assert new.sidebar.number_input(key=sbar.SIM_CPE_ALPHA).value == 0.9


def test_migrate_cpe_on_and_the_session_checks():
    """The old checkbox becomes the kind (a kind already there wins); the new keys are
    sidebar keys with their choices and limits."""
    assert sbar.migrate_cpe_on({"a": 1}) == {"a": 1}
    assert sbar.migrate_cpe_on({sbar.SIM_CPE_ON: True}) == {sbar.SIM_CAP_KIND: "cpe"}
    assert sbar.migrate_cpe_on({sbar.SIM_CPE_ON: False}) == {sbar.SIM_CAP_KIND: "none"}
    assert sbar.migrate_cpe_on({sbar.SIM_CPE_ON: "yes"}) == {sbar.SIM_CAP_KIND: "none"}
    kept = {sbar.SIM_CPE_ON: True, sbar.SIM_CAP_KIND: "cdl"}
    assert sbar.migrate_cpe_on(kept) == {sbar.SIM_CAP_KIND: "cdl"}
    for key in sbar.SIM_CAP_KEYS:
        assert sess.sidebar_key(key)
    assert not sess.sidebar_key(sbar.SIM_CPE_ON)
    assert sess.checked(sbar.SIM_CAP_KIND, "cdl") == "cdl"
    assert sess.checked(sbar.SIM_CDL, 3) == 3.0
    for key, bad in ((sbar.SIM_CAP_KIND, "warburg"), (sbar.SIM_CDL, -1.0)):
        try:
            sess.checked(key, bad)
        except ValueError:
            continue
        raise AssertionError(f"{key} = {bad!r} accepted")


def test_a_live_session_with_the_old_checkbox_opens_on_the_cpe():
    """A session state from before the capacitance choice (the app reloaded under it): its
    held checkbox becomes the kind on the next run, Q and α kept."""
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT)
    at.session_state[sbar.HELD] = {sbar.SIM_CPE_ON: True, sbar.SIM_CPE_Q: 6.0}
    at.run()
    assert not at.exception
    assert at.sidebar.radio(key=sbar.SIM_CAP_KIND).value == sbar.CAP_CPE
    assert at.sidebar.number_input(key=sbar.SIM_CPE_Q).value == 6.0
    assert sbar.SIM_CPE_ON not in at.session_state[sbar.HELD]


def test_records_and_columns_of_each_kind():
    """cpe_record: a CPE's record is the one the CPE option always wrote (its noise seed
    unchanged), a C_dl's names C_dl in µF; add_cpe puts the current under cdl_A or cpe_A."""
    from echemlab.params import Waveform

    wave = Waveform("CV", E_start=0.0, E_vertex=0.5, scan_rate_V_s=0.1)
    cpe = sbar.SimCapacitance(2e-6, 0.9, sbar.CAP_CPE)
    rec = simt.cpe_record(cpe)["capacitance"]
    assert rec["kind"] == "cpe" and rec["alpha"] == 0.9 and "Q_uF_s^(alpha-1)" in rec
    cdl = sbar.SimCapacitance(2e-6, 1.0, sbar.CAP_CDL)
    assert simt.cpe_record(cdl)["capacitance"]["C_dl_uF"] == 2.0
    assert simt.library_cpe(cdl, True) == (2e-6, 1.0) and simt.library_cpe(cdl, False) is None
    t = np.linspace(0.0, 10.0, 101)
    df = pd.DataFrame({"time_s": t, "current_A": np.zeros_like(t)})
    assert "cdl_A" in simt.add_cpe(df, wave, cdl) and "cpe_A" in simt.add_cpe(df, wave, cpe)
    assert cdl.ideal and not cpe.ideal and not sbar.SimCapacitance(0.0, 1.0, "cdl").ideal


@pytest.mark.slow  # ~6.5 s alone: the mixed model's runs, with and without R_p
def test_a_cdl_beside_rp_at_zero_ru_is_not_said_to_charge_through_ru(monkeypatch):
    """With R_p at R_u = 0 the C_dl goes to the library too, but there
    is no R_u: the mixed caption says *beside R_p*, the manifest names both cases."""
    from app_parts import cell_panel as cp

    downloads = capture_downloads(monkeypatch)
    at = mixed_app()
    at.sidebar.radio(key=sbar.SIM_CAP_KIND).set_value(sbar.CAP_CDL).run()
    at.sidebar.checkbox(key=cp.CELL_RP_ON).check().run()
    at.sidebar.number_input(key=cp.CELL_RP).set_value(1e6).run()
    assert not at.exception and not at.error
    captions = [c.value for c in at.caption]
    assert any("C_dl current is inside the total, beside R_p." in c for c in captions)
    assert not any("charged through R_u" in c for c in captions)
    notes = json.loads(downloads["Manifest (JSON)"])["capacitance"]["notes"]
    assert "beside R_p at R_u = 0" in notes[1]
