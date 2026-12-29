"""Multi-cycle fits in the app's Fit data tab: cycle 1 (default), cycle k, all, each.

The modes reuse the batch fitter's cycle counting and cutting. The default is what the
tab always fitted: on a multi-cycle file the numbers equal those of the file's first cycle
alone. A one-cycle file shows no selector. Sessions and fit.yaml keep the mode; a fit.yaml
without `cycles` is cycle 1 in the app.
"""

from __future__ import annotations

import json
from io import StringIO

import numpy as np
import pandas as pd
import pytest
import yaml
from streamlit.testing.v1 import AppTest
from test_app import APP, APP_TIMEOUT, capture_downloads, surface_app

from app_parts import cycles_panel as cyc
from app_parts import fit_cv
from app_parts import session as sess
from echemlab import batch, surface
from echemlab.config import FitConfig, from_yaml
from echemlab.params import Electrode, Waveform
from echemlab.surface import SurfaceCouple, SurfaceModel

TRUTH = SurfaceModel(couples=(SurfaceCouple(E0=0.15),), Gamma_mol_cm2=2e-10)
AREA_M2 = 7.07e-6  # the sidebar's 3 mm disc
CDL_F = 2e-6
RATE = 0.2
PICK = "fit_names_SurfaceModel"
EXPORT = "Export config (fit.yaml)"
SAVE = "Save session (.yaml)"


def _scale(cycle: int) -> float:
    """Cycle j's current is scaled by 1 + 0.1(j − 1), so each cycle fits to its own Γ and
    C_dl: a fit of the wrong cycle's points shows in the numbers, not only in the labels."""
    return 1 + 0.1 * (cycle - 1)


def _cv_bytes(cycles: int) -> bytes:
    """A reversible layer, −0.2 → 0.6 → −0.2 V at RATE, `cycles` times, with C_dl, cycle j
    scaled by _scale(j); in µA."""
    wave = Waveform("CV", E_start=-0.2, E_vertex=0.6, scan_rate_V_s=RATE, n_cycles=cycles)
    s = surface.simulate(TRUTH, AREA_M2, wave, points_per_volt=300)
    i = s.current + CDL_F * np.gradient(s.potential, s.time)
    # A shared end point sits at the lower vertex, where the current is ~0: its scale is moot.
    scale = np.ones_like(i)
    for j, (a, b) in enumerate(batch.count_cycles(s.potential)[0], start=1):
        scale[a : b + 1] = _scale(j)
    i = i * scale
    rows = "\n".join(f"{e:.6f}, {c * 1e6:.10g}" for e, c in zip(s.potential, i))
    return f"Scan Rate (V/s) = {RATE}\n\nPotential/V, Current/µA\n{rows}\n".encode()


def _app(files: dict[str, int]) -> AppTest:
    """Surface app at the true E0′, Γ started 25 % low, files {name: cycles} uploaded, Γ and
    C_dl to fit."""
    at = surface_app()
    at.sidebar.number_input(key="s_ET1.E0").set_value(0.15).run()
    at.sidebar.number_input(key="s_S.Gamma").set_value(1.5e-10).run()
    at.file_uploader[0].set_value(
        [(name, _cv_bytes(n), "text/plain") for name, n in files.items()]
    ).run()  # fmt: skip
    at.multiselect(key=PICK).set_value(["S.Gamma", "Cdl_uF"]).run()
    assert not at.exception and not at.error
    return at


def _fit(at: AppTest) -> AppTest:
    """Press Fit."""
    next(b for b in at.button if b.label == "Fit").click().run()
    assert not at.exception and not at.error
    return at


def _load(at: AppTest, name: str, text: str) -> AppTest:
    """Load a session or fit.yaml through the sidebar's uploader."""
    at.sidebar.file_uploader(key="session_upload").set_value(
        [(name, text.encode(), "application/x-yaml")]
    ).run()  # fmt: skip
    return at.run()


# ------------------------------------------------------------------ helpers, no app
def test_fit_yaml_cycles_map_to_the_selector_and_back():
    """No key and `cycles: 1` are the default; all, each and k ≥ 2 set the selector; the
    selector's values give the same `cycles` back; every value is a checked session key."""
    assert cyc.widgets(None) == {} and cyc.widgets(1) == {}
    for value in ("all", "each", 4):
        w = cyc.widgets(value)
        assert cyc.stored_value(w) == value
        for key, v in w.items():
            assert sess.fit_key(key) and sess.checked(key, v) == v
    assert cyc.stored_value({}) == 1
    with pytest.raises(ValueError):
        sess.checked(cyc.MODE_KEY, "some")
    with pytest.raises(ValueError):
        sess.checked(cyc.K_KEY, 1)  # cycle 1 is the default mode, not a k


def test_app_yaml_writes_all_out_and_reads_back():
    """to_yaml leaves `all` out (fit_folder's default); the app's export writes it, and both
    files read back to the same FitConfig."""
    base = FitConfig(TRUTH, Electrode(), Waveform("CV"), fit=["S.Gamma"])
    for value in ("all", "each", 1, 3):
        cfg = FitConfig(TRUTH, Electrode(), Waveform("CV"), fit=["S.Gamma"], cycles=value)
        text = cyc.app_yaml(cfg)
        assert yaml.safe_load(text)["cycles"] == value
        assert from_yaml(text).cycles == value
    lsv = FitConfig(TRUTH, Electrode(), Waveform("LSV"), fit=["S.Gamma"])
    assert "cycles" not in yaml.safe_load(cyc.app_yaml(lsv)) and base.cycles == "all"


def test_a_fitted_cycle_names_its_file_first():
    """label and file_of: the peak panel finds the file of a fitted cycle."""
    assert cyc.label("a.txt", None) == "a.txt"
    assert cyc.label("a.txt", {"in_file": 3, "fitted": 2}) == "a.txt › cycle 2"
    assert cyc.label("a.txt", {"in_file": 3}) == "a.txt › cycles 1–3"
    assert cyc.label("a.txt", {"in_file": 1}) == "a.txt › cycle 1"
    for name in ("a.txt › cycle 2", "a.txt › cycles 1–3", "a.txt"):
        assert cyc.file_of(name) == "a.txt"


def test_sweep_fits_the_points_of_the_cycle_it_names():
    """cyc.sweep on a current tagged by cycle (j on cycle j): cycle k and `each` carry cycle
    k's points alone, `all` every complete cycle, the default the uncut file (a Sweep
    built from the uncut file once passed every app test, so the points are checked here)."""
    lo, hi, v, n = -0.2, 0.6, 0.1, 3
    leg = np.linspace(lo, hi, 161)
    one = np.concatenate([leg, leg[::-1][1:]])
    E = np.concatenate([one] + [one[1:]] * (n - 1))
    bounds = batch.count_cycles(E)[0]
    assert len(bounds) == n
    i = np.zeros_like(E)
    for j, (a, b) in enumerate(bounds, start=1):
        i[a + 1 : b] = j  # the shared end points stay 0
    t = np.arange(len(E)) * (0.005 / v)
    wave = Waveform("CV", E_start=lo, E_vertex=hi, scan_rate_V_s=v)

    def tags(mode, k=2, cycle=None):
        """The cycle tags in the swept current, and the swept programme's cycles."""
        choice = cyc.Choice(mode, k, {"f": n}, {}, cyc.config_value(mode, k))
        sw, _ = cyc.sweep("f", E, i, t, wave, None, choice, cycle)
        return set(np.unique(sw.current_A)) - {0.0}, sw.wave.n_cycles

    assert tags("k", 2) == ({2.0}, 1)
    assert tags("k", 3) == ({3.0}, 1)
    for c in (1, 2, 3):
        assert tags("each", cycle=c) == ({float(c)}, 1)
    assert tags("all") == ({1.0, 2.0, 3.0}, 3)
    assert tags(cyc.DEFAULT) == ({1.0, 2.0, 3.0}, 1)  # fit._prepare drops past cycle 1


def test_a_hidden_selector_exports_a_cycle_every_file_holds(monkeypatch):
    """One-cycle files hide the selector: a cycle k kept from an earlier multi-cycle file is
    exported as `cycles: 1`, which fit_folder can cut from them (`cycles: 3`
    once made fit_folder refuse every file). `all` and `each` are kept: they fit any file."""
    import streamlit as st

    from app_parts import restore as rs

    lo, hi, v = -0.2, 0.6, 0.1
    leg = np.linspace(lo, hi, 161)
    E = np.concatenate([leg, leg[::-1][1:]])
    i, t = np.zeros_like(E), np.arange(len(E)) * (0.005 / v)
    wave = Waveform("CV", E_start=lo, E_vertex=hi, scan_rate_V_s=v)
    for kept, exported in (({cyc.MODE_KEY: "k", cyc.K_KEY: 3}, 1), ({cyc.MODE_KEY: "each"},
                           "each"), ({cyc.MODE_KEY: "all"}, "all")):  # fmt: skip
        monkeypatch.setitem(st.session_state, rs.FIT_KEPT, kept)
        choice, errors = cyc.controls({"one.txt": E}, "CV")
        assert not errors and choice.mode == cyc.DEFAULT
        cfg = from_yaml(
            cyc.app_yaml(FitConfig(TRUTH, Electrode(), wave, ["S.Gamma"], cycles=choice.stored))
        )
        assert cfg.cycles == exported
        for k in batch._job_cycles(None, cfg, None) if cfg.cycles != "each" else [1]:
            batch._cycle_cut(E, i, t, cfg, k)  # raised "no cycle 3" before the fix


# ------------------------------------------------------------------ the app
@pytest.mark.slow
def test_default_is_cycle_1_unchanged_on_a_multi_cycle_file(monkeypatch):
    """Three cycles: the selector shows, cycle 1 chosen; the fit gives the numbers of the
    first cycle alone, under the file's own name, nothing cut; the fit.yaml says `cycles: 1`.
    A one-cycle file shows no selector."""
    downloads = capture_downloads(monkeypatch)
    at = _app({"three.txt": 3})
    assert at.radio(key=cyc.MODE_KEY).value == cyc.DEFAULT
    assert from_yaml(downloads[EXPORT]).cycles == 1
    out, _, _, _, records, _ = _fit(at).session_state["last_fit"]
    (sf,) = out.sweeps
    assert sf.name == "three.txt" and "cycles" not in records[0]
    assert records[0]["waveform"]["n_cycles"] == 1
    assert fit_cv.EACH_FITS not in at.session_state

    one = _app({"one.txt": 1})
    assert not any(r.key == cyc.MODE_KEY for r in one.radio)
    alone = _fit(one).session_state["last_fit"][0]
    for k, v in alone.values.items():
        assert out.values[k] == pytest.approx(v, rel=1e-6), k
    assert out.values["S.Gamma"] == pytest.approx(2e-10, rel=2e-3)


@pytest.mark.slow
def test_cycle_k_and_all_cut_name_and_record_the_cycles(monkeypatch):
    """Cycle 2: cut, one-cycle programme, named › cycle 2, recorded as fit_folder records
    it; cycle 4 of a 3-cycle file blocks the fit. All: one fit, simulated over 3 cycles."""
    downloads = capture_downloads(monkeypatch)
    at = _app({"three.txt": 3})
    at.radio(key=cyc.MODE_KEY).set_value("k").run()
    at.number_input(key=cyc.K_KEY).set_value(3).run()
    assert from_yaml(downloads[EXPORT]).cycles == 3
    assert at.number_input(key=cyc.K_KEY).max == 3  # what the file holds
    out, _, _, _, records, _ = _fit(at).session_state["last_fit"]
    assert out.sweeps[0].name == "three.txt › cycle 3"
    assert records[0]["cycles"] == {"mode": 3, "in_file": 3, "fitted": 3}
    assert records[0]["waveform"]["n_cycles"] == 1
    # cycle 3's own points: Γ and C_dl scaled by 1.2 (the uncut file would give cycle 1's)
    assert out.values["S.Gamma"] == pytest.approx(2e-10 * _scale(3), rel=2e-3)
    assert out.sweeps[0].cdl_uF == pytest.approx(CDL_F * 1e6 * _scale(3), rel=1e-2)
    curves = pd.read_csv(StringIO(downloads["Measured + fitted curves (CSV)"]))
    assert set(curves["file"]) == {"three.txt › cycle 3"}
    man = json.loads(downloads["Fit manifest (JSON)"])
    assert man["data"][0]["cycles"]["fitted"] == 3

    two = _app({"three.txt": 3, "two.txt": 2})
    two.radio(key=cyc.MODE_KEY).set_value("k").run()
    two.number_input(key=cyc.K_KEY).set_value(3).run()
    assert any("two.txt holds 2 complete cycle(s): no cycle 3" in e.value for e in two.error)
    assert next(b for b in two.button if b.label == "Fit").disabled

    at.radio(key=cyc.MODE_KEY).set_value("all").run()
    assert yaml.safe_load(downloads[EXPORT])["cycles"] == "all"
    out, _, _, _, records, _ = _fit(at).session_state["last_fit"]
    assert out.sweeps[0].name == "three.txt › cycles 1–3"
    assert records[0]["waveform"]["n_cycles"] == 3 and "fitted" not in records[0]["cycles"]
    # every cycle, equal weights: the least-squares scale is the mean of 1, 1.1, 1.2
    assert out.values["S.Gamma"] == pytest.approx(2e-10 * 1.1, rel=2e-3)


@pytest.mark.slow
def test_each_cycle_fits_every_cycle_and_lists_them(monkeypatch):
    """Each: one fit per cycle (a 2-cycle file joins cycles 1 and 2 only), a row per cycle,
    a per-cycle CSV, and the cycle shown below switched by its selector."""
    downloads = capture_downloads(monkeypatch)
    at = _app({"three.txt": 3, "two.txt": 2})
    at.radio(key=cyc.MODE_KEY).set_value("each").run()
    each = _fit(at).session_state[fit_cv.EACH_FITS]
    assert sorted(each) == [1, 2, 3]
    assert [len(each[c][0].sweeps) for c in (1, 2, 3)] == [2, 2, 1]
    for c, (out, *_) in each.items():
        assert out.values["S.Gamma"] == pytest.approx(2e-10 * _scale(c), rel=2e-3), c
        assert all(sf.name.endswith(f"› cycle {c}") for sf in out.sweeps)
    assert at.session_state["last_fit"] is each[1]
    rows = next(t.value for t in at.table if "cycle" in t.value.columns)
    assert list(rows["cycle"]) == [1, 2, 3]
    table = pd.read_csv(StringIO(downloads["Fitted parameters per cycle (CSV)"]))
    assert sorted(set(table["cycle"])) == [1, 2, 3]
    at.selectbox(key=fit_cv.EACH_SHOWN).set_value(3).run()
    assert not at.exception and not at.error
    assert at.session_state["last_fit"] is at.session_state[fit_cv.EACH_FITS][3]
    man = json.loads(downloads["Fit manifest (JSON)"])
    assert [d["cycles"]["fitted"] for d in man["data"]] == [3]
    # back to one fit: the per-cycle results go
    at.radio(key=cyc.MODE_KEY).set_value("all").run()
    _fit(at)
    assert fit_cv.EACH_FITS not in at.session_state


@pytest.mark.slow
def test_the_mode_survives_session_and_fit_yaml_round_trips(monkeypatch):
    """Session: each and cycle k come back, also before data are attached again. fit.yaml:
    `all` written out comes back as all; a file without `cycles` loads as cycle 1."""
    downloads = capture_downloads(monkeypatch)
    at = _app({"three.txt": 3})
    at.radio(key=cyc.MODE_KEY).set_value("k").run()
    at.number_input(key=cyc.K_KEY).set_value(2).run()
    session = downloads[SAVE]
    assert yaml.safe_load(session)["cycles"] == 2
    downloads.clear()
    new = _load(AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run(), "s.yaml", session)
    assert not new.exception
    pending = new.session_state[sess.rs.FIT_PENDING]
    assert pending[cyc.MODE_KEY] == "k" and pending[cyc.K_KEY] == 2
    assert yaml.safe_load(downloads[SAVE])["cycles"] == 2  # saved again without the data
    new.file_uploader[0].set_value([("three.txt", _cv_bytes(3), "text/plain")]).run()
    assert new.radio(key=cyc.MODE_KEY).value == "k"
    assert new.number_input(key=cyc.K_KEY).value == 2

    at.radio(key=cyc.MODE_KEY).set_value("all").run()
    exported = downloads[EXPORT]
    back = _load(AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run(), "f.yaml", exported)
    assert back.session_state[sess.rs.FIT_PENDING][cyc.MODE_KEY] == "all"
    plain = yaml.safe_load(exported)
    del plain["cycles"]
    none = _load(AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run(), "g.yaml",
                 yaml.safe_dump(plain, allow_unicode=True))  # fmt: skip
    assert not none.exception
    assert cyc.MODE_KEY not in none.session_state[sess.rs.FIT_PENDING]
    none.file_uploader[0].set_value([("three.txt", _cv_bytes(3), "text/plain")]).run()
    assert none.radio(key=cyc.MODE_KEY).value == cyc.DEFAULT


@pytest.mark.slow
def test_an_lsv_fit_has_no_selector_and_fits_its_file(monkeypatch):
    """LSV (no cycles): no selector, the file fitted under its name, no `cycles` exported
    (config refuses it off a CV). Regression: one draft fitted no file at all here."""
    downloads = capture_downloads(monkeypatch)
    at = surface_app()
    at.sidebar.selectbox(key="s_technique").set_value("LSV").run()
    at.sidebar.number_input(key="s_ET1.E0").set_value(0.15).run()
    wave = Waveform("LSV", E_start=-0.2, E_vertex=0.6, scan_rate_V_s=RATE)
    s = surface.simulate(TRUTH, AREA_M2, wave, points_per_volt=300)
    rows = "\n".join(f"{e:.6f}, {c * 1e6:.10g}" for e, c in zip(s.potential, s.current))
    text = f"Scan Rate (V/s) = {RATE}\n\nPotential/V, Current/µA\n{rows}\n"
    at.file_uploader[0].set_value([("lsv.txt", text.encode(), "text/plain")]).run()
    at.multiselect(key=PICK).set_value(["S.Gamma"]).run()
    assert not at.exception and not at.error
    assert not any(r.key == cyc.MODE_KEY for r in at.radio)
    assert "cycles" not in yaml.safe_load(downloads[EXPORT])
    (sf,) = _fit(at).session_state["last_fit"][0].sweeps
    assert sf.name == "lsv.txt"
