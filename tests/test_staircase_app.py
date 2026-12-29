"""The staircase and chronocoulometry in the app, the per-file import default and the
refit offer for flagged PalmSens data.

Validation logic:

a. per-file default for a fit: with params.PALMSENS_FIT_DEFAULT_STAIRCASE off, a
   PalmSens session takes the sidebar's block like any file, 1.x's ramp with the
   interval-averaged bins by default, and the Fit tab says the staircase is selectable per
   file; the staircase chosen in a row is fitted as a staircase. The switch ships on: at
   R_u = 0 the staircase, behind R_u the ramp with a note. With the switch on, a PalmSens
   session (its method's E step in the table's meta) is a staircase sampled at the end
   of each step of that step; a text export keeps the sidebar's block (Autolab and
   BioLogic declare no instrument and have no default: the user picks per file); a
   Nernstian layer and a film keep the ramp (layers: test_staircase_layers.py);
b. the refit offer: a loaded session with the refit flag keeps its PalmSens files as a
   ramp (the flag stays: declining changes nothing, the Waveform is the old one to the
   bit), and the offer names the files and ΔE; choosing the staircase in the row gives the
   staircase Waveform, a new fit; never applied automatically; the CLI says the same;
c. the app (slow): the Technique selector offers Staircase CV and Chronocoulometry, which
   simulate (one datum per step; q against t), and a session's staircase block is fitted
   with the staircase observation.
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
import yaml

from app_parts.fit_cv import (
    ACQ_COLUMN,
    STEP_COLUMN,
    acquisition_cells,
    default_acquisition,
    refit_offer,
    row_waveform,
    staircase_note,
)
from echemlab import engine
from echemlab import params as prm
from echemlab.config import from_yaml, refit_note
from echemlab.mechanism import ChemicalStep, ElectronTransfer, MechanismSpec, SpeciesSpec
from echemlab.params import Acquisition, Chemistry, Electrode, Waveform
from echemlab.surface import SurfaceModel

ROOT = Path(__file__).resolve().parents[1]
CV = Waveform("CV", 0.4, -0.2, 0.05)
LSV = Waveform("LSV", 0.4, -0.2, 0.05)
FLAGGED = replace(CV, acquisition=Acquisition(end_of_step_sampling=True))
PALMSENS = {"E_step_V": 0.005, "scan_rate_V_s": 0.05}
STAIR = Acquisition("staircase", "sampled", step_V=0.005)


def _row(acq: Acquisition, name="cv.pssession › scan 1") -> pd.Series:
    """A waveform-table row with the acquisition cells."""
    return pd.Series({"file": name, "E_start (V)": 0.4, "E_vertex (V)": -0.2,
                      "scan rate (V/s)": 0.05, **acquisition_cells(acq)})  # fmt: skip


# ---------------------------------------------------------------------- a. defaults
def test_palmsens_fit_defaults_to_the_ramp_with_averaged_bins_with_the_switch_off(monkeypatch):
    """The switch off: a PalmSens session takes 1.x's
    ramp with the interval-averaged bins (Acquisition(), the sidebar's default); the Fit tab
    says the staircase is selectable, and says nothing when the refit offer speaks, for a text
    export, or for a film that cannot run one; a Nernstian layer is told why."""
    monkeypatch.setattr(prm, "PALMSENS_FIT_DEFAULT_STAIRCASE", False)
    assert default_acquisition(Chemistry(), CV, PALMSENS) == Acquisition()
    assert default_acquisition(Chemistry(), LSV, PALMSENS) == Acquisition()
    assert acquisition_cells(default_acquisition(Chemistry(), CV, PALMSENS))[ACQ_COLUMN] == ("ramp")
    assert row_waveform(_row(Acquisition()), CV) == CV  # the ramp Waveform, to the bit
    note = staircase_note(Chemistry(), CV, {"cv.pssession › scan 1": PALMSENS})
    assert "cv.pssession › scan 1" in note and "5 mV" in note
    assert staircase_note(Chemistry(), FLAGGED, {"a": PALMSENS}) is None
    assert staircase_note(Chemistry(), CV, {"a.txt": {}}) is None
    film = replace(SurfaceModel(), couples=(replace(SurfaceModel().couples[0], ks_s=1.0),),
                   tau_film_s=0.1)  # fmt: skip
    assert staircase_note(film, CV, {"a": PALMSENS}) is None  # cannot run one
    assert "Nernstian" in staircase_note(SurfaceModel(), CV, {"a": PALMSENS})
    # a staircase the user set in the sidebar is the user's choice, not an import default:
    # every file takes it, PalmSens included, and the note (about the ramp) stays silent
    sidebar = replace(CV, acquisition=Acquisition("staircase", "averaged", step_V=0.01))
    assert default_acquisition(Chemistry(), sidebar, PALMSENS) == sidebar.acquisition
    assert staircase_note(Chemistry(), sidebar, {"a": PALMSENS}) is None


def test_the_shipped_default_is_the_staircase_at_r_u_0_and_the_ramp_behind_r_u():
    """The switch ships on. At R_u = 0 a PalmSens
    session defaults to the staircase sampled at the end of each step, no note; behind
    R_u it keeps the ramp with the interval-averaged bins and the note names the k⁰ bias, the
    per-row choice and the cost; an explicit choice (a sidebar staircase, a row) wins either way."""
    assert prm.PALMSENS_FIT_DEFAULT_STAIRCASE is True
    files = {"cv.pssession › scan 1": PALMSENS}
    assert default_acquisition(Chemistry(), CV, PALMSENS) == STAIR
    assert staircase_note(Chemistry(), CV, files) is None
    ohmic = Chemistry(Ru_ohm=100.0)
    assert default_acquisition(ohmic, CV, PALMSENS) == Acquisition()
    note = staircase_note(ohmic, CV, files)
    assert "cv.pssession › scan 1" in note and "5 mV" in note
    assert "biases k⁰" in note and "31 ms" in note and "per file" in note
    sidebar = replace(CV, acquisition=Acquisition("staircase", "averaged", step_V=0.01))
    for chem in (Chemistry(), ohmic):
        assert default_acquisition(chem, sidebar, PALMSENS) == sidebar.acquisition
        assert staircase_note(chem, sidebar, files) is None
    # what the native core refuses keeps the ramp: nothing now. A planar electrode keeps the
    # staircase, a sphere too (the core runs radial electrodes), and a second-order step:
    # its holds run one by one (~22× a ramp, past the 20× cost limit set for a staircase),
    # a slower fit that is accepted
    sphere = Electrode(geometry="sphere", radius_um=10.0)
    assert default_acquisition(Chemistry(), CV, PALMSENS, sphere) == STAIR
    assert default_acquisition(Chemistry(), CV, PALMSENS, Electrode()) == STAIR
    dimer = MechanismSpec(
        "dimer",
        (SpeciesSpec("Ox", 1e-5, 1.0), SpeciesSpec("Red", 1e-5), SpeciesSpec("P", 1e-5)),
        (ElectronTransfer("Ox", "Red", 0.0, k0_cm_s=1e-2),),
        (ChemicalStep("dimerization", ("Red",), ("P",), 1e3),),
    )
    assert default_acquisition(dimer, CV, PALMSENS, Electrode()) == STAIR
    assert staircase_note(dimer, CV, files) is None
    row = _row(Acquisition())  # the row's choice wins over either default
    assert row_waveform(row, CV) == CV
    row[ACQ_COLUMN], row[STEP_COLUMN] = "staircase · end of step", 5.0
    assert row_waveform(row, CV).acquisition == STAIR


def test_a_staircase_chosen_in_a_palmsens_row_still_runs_as_a_staircase():
    """With the ramp default, the staircase is one row edit away and runs as a staircase:
    one datum per step on the native core (not a ramp substitute)."""
    row = _row(Acquisition())
    row[ACQ_COLUMN], row[STEP_COLUMN] = "staircase · end of step", 10.0
    wave = replace(row_waveform(row, CV), E_vertex=0.2)
    assert wave.acquisition == Acquisition("staircase", "sampled", step_V=0.01)
    r = engine.run(Chemistry(), Electrode(area_mm2=1.0), wave)
    assert len(r.current) == 40  # 0.4 → 0.2 → 0.4 V in 10 mV steps
    assert all(math.isfinite(x) for x in r.current)


def test_with_the_switch_on_a_palmsens_session_defaults_to_a_staircase(monkeypatch):
    """PalmSens = staircase sampled at γ = 1 with the method's
    E step; text exports keep the sidebar's block; a Nernstian layer and a film keep the
    ramp; the note is silent."""
    monkeypatch.setattr(prm, "PALMSENS_FIT_DEFAULT_STAIRCASE", True)
    assert staircase_note(Chemistry(), CV, {"a": PALMSENS}) is None
    assert default_acquisition(Chemistry(), CV, PALMSENS) == STAIR
    assert default_acquisition(Chemistry(), CV, {}) == Acquisition()
    sidebar = replace(CV, acquisition=Acquisition("staircase", "averaged", step_V=0.01))
    assert default_acquisition(Chemistry(), sidebar, {}) == sidebar.acquisition
    # a Nernstian layer without R_u and a film keep the ramp (the layers' own
    # defaults: test_staircase_layers.py)
    assert default_acquisition(SurfaceModel(), CV, PALMSENS) == Acquisition()
    assert default_acquisition(replace(SurfaceModel(), tau_film_s=0.1), CV,
                               PALMSENS) == Acquisition()  # fmt: skip
    row = _row(STAIR)
    assert row[ACQ_COLUMN] == "staircase · end of step" and row[STEP_COLUMN] == 5.0
    assert row_waveform(row, CV).acquisition == STAIR


def test_a_staircase_row_needs_its_step():
    """A staircase chosen without ΔE is refused by name, not read as a ramp."""
    row = _row(Acquisition())
    row[ACQ_COLUMN] = "staircase · averaged"
    with pytest.raises(ValueError, match=r"needs its ΔE"):
        row_waveform(row, CV)
    row[STEP_COLUMN] = 10.0
    assert row_waveform(row, CV).acquisition == Acquisition("staircase", "averaged", 0.01)


# ---------------------------------------------------------------------- b. refit offer
@pytest.mark.parametrize("switch", [False, True])
def test_a_flagged_session_is_offered_the_refit_and_declining_changes_nothing(switch, monkeypatch):
    """With the flag, a PalmSens file stays a ramp (the flag kept: the old Waveform
    to the bit, so the old fit's result) and the offer names it with its ΔE; choosing the
    staircase in its row is the refit (staircase sampled at the end of each step); the
    same whichever the fit default (`switch`), and the staircase note stays silent."""
    monkeypatch.setattr(prm, "PALMSENS_FIT_DEFAULT_STAIRCASE", switch)
    assert staircase_note(Chemistry(), FLAGGED, {"a": PALMSENS}) is None
    acq = default_acquisition(Chemistry(), FLAGGED, PALMSENS)
    assert acq == FLAGGED.acquisition  # not changed behind the user's back
    row = _row(acq)
    assert row[ACQ_COLUMN] == "ramp"
    old = Waveform("CV", 0.4, -0.2, 0.05, acquisition=FLAGGED.acquisition)
    assert row_waveform(row, FLAGGED) == old
    offer = refit_offer(Chemistry(), FLAGGED, {"cv.pssession › scan 1": PALMSENS})
    assert "cv.pssession › scan 1" in offer and "5 mV" in offer
    assert "Nothing changes unless you do" in offer
    row[ACQ_COLUMN], row[STEP_COLUMN] = "staircase · end of step", 5.0
    assert row_waveform(row, FLAGGED).acquisition == STAIR
    # no offer without the flag, without a PalmSens file, or for a Nernstian layer (its
    # end-of-step staircase reads no current; kinetic layers: test_staircase_layers.py)
    assert refit_offer(Chemistry(), CV, {"a": PALMSENS}) is None
    assert refit_offer(Chemistry(), FLAGGED, {"a.txt": {}}) is None
    assert refit_offer(SurfaceModel(), FLAGGED, {"a": PALMSENS}) is None


def test_the_cli_says_the_refit_offer_for_a_flagged_fit_yaml():
    """CLI/batch: a fit.yaml read from .pssession files (flagged by the translator) gets
    the offer printed; nothing in the config changes; an unflagged one gets none."""
    text = (ROOT / "tests/fixtures/v1_0/fit_simple_ec.yaml").read_text(encoding="utf-8")
    flagged = from_yaml(text.replace("pattern: '*.txt'", "pattern: '*.pssession'"))
    assert flagged.waveform.acquisition.end_of_step_sampling
    note = refit_note(flagged)
    assert "staircase" in note and "nothing is refitted automatically" in note
    assert refit_note(from_yaml(text)) is None


# ---------------------------------------------------------------------- c. the app
@pytest.mark.slow
@pytest.mark.parametrize("label", ["Staircase CV", "Chronocoulometry"])
def test_the_technique_selector_simulates_a_staircase_and_a_chronocoulometry(label):
    """Simulate: the selector's labels run (native core) and draw a curve; a staircase
    names its sampling, a chronocoulometry plots q against t."""
    from streamlit.testing.v1 import AppTest
    from test_app import APP, APP_TIMEOUT

    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    next(s for s in at.sidebar.selectbox if s.label == "Technique").set_value(label).run()
    if label == "Staircase CV":
        at.sidebar.number_input(key="sol_stepmV").set_value(20.0).run()
    assert not at.exception and not at.error, [e.value for e in at.error]
    charts = len(at.get("arrow_vega_lite_chart")) + len(at.get("vega_lite_chart"))
    assert charts > 0
    text = " ".join(c.value for c in at.caption)
    assert ("staircase: one datum per step" in text) == (label == "Staircase CV")
    assert ("chronocoulometry" in text) == (label == "Chronocoulometry")


def test_a_staircase_session_block_reads_back():
    """The session/fit.yaml block a staircase fit writes reads back as the same block."""
    body = yaml.safe_load(
        (ROOT / "tests/fixtures/v1_0/fit_simple_ec.yaml").read_text(encoding="utf-8")
    )
    body["waveform"]["acquisition"] = {"mode": "staircase", "sampling": "sampled",
                                       "step_V": 0.005}  # fmt: skip
    assert from_yaml(yaml.safe_dump(body)).waveform.acquisition == STAIR


# ---------------------------------------------------------------------- d. Regressions
def test_staircase_c_dl_column_is_its_charging_not_de_dt():
    """A staircase's C_dl column is the charging each datum holds: averaged, ΔE/Δt
    with the step's sign (the reversal step included), equal to the core's total − faradaic
    per farad; a point sample holds none (column 0, C_dl projects to 0, not NaN)."""
    import numpy as np

    from echemlab import engine, fit
    from echemlab.params import Electrode, Numerics

    acq = Acquisition("staircase", "averaged", step_V=0.05)
    wave = Waveform("CV", 0.3, -0.3, 0.1, acquisition=acq)
    cdl = 1e-7
    r = engine.run(Chemistry(), Electrode(area_mm2=1.0), wave, Cdl_F=cdl,
                   numerics=Numerics(engine="native"))  # fmt: skip
    col = engine.staircase_charging(wave, r.time)
    np.testing.assert_allclose(col * cdl, r.current - r.current_faradaic, rtol=1e-9)
    assert col[12] == pytest.approx(0.1, rel=1e-12)  # the first step after the vertex climbs
    E = np.concatenate([[0.3], r.potential])
    p = fit._prepare(fit.Sweep("avg", E, np.concatenate([[0.0], r.current]), wave))
    np.testing.assert_allclose(p.dEdt[1:], col, rtol=1e-12)
    assert p.dEdt[0] == 0.0  # the rest
    sampled = replace(wave, acquisition=Acquisition("staircase", "sampled", step_V=0.05))
    q = fit._prepare(fit.Sweep("end", E, np.concatenate([[0.0], r.current]), sampled))
    assert not q.dEdt.any()
    assert fit._project_cdl(q, np.zeros_like(q.cur), True) == 0.0
    # a CPE's column on a staircase: its τ^−α tail reaches the point samples
    col_cpe = fit._columns(q, 0.9)[0]
    np.testing.assert_array_equal(col_cpe, engine.cpe_programme_column(sampled, q.t, 0.9))
    assert col_cpe[1:].all() and col_cpe[0] == 0.0
    # the C_dl σ of an unobserved column is NaN, without a division by zero
    with np.errstate(divide="raise", invalid="raise"):
        out = fit.fit_sweeps([fit.Sweep("end", E, np.concatenate([[0.0], r.current]),
                                        sampled)], Chemistry(), Electrode(area_mm2=1.0),
                             ["Cdl_uF"], workers=1, numerics=Numerics(engine="native"),
                             max_evaluations=2)  # fmt: skip
    assert out.sweeps[0].cdl_uF == 0.0 and math.isnan(out.sweeps[0].cdl_err_uF)
    # and the fit says so, naming the file and the ways out (2026-12-23, real Pt SPE data)
    (w,) = [w for w in out.warnings if w.startswith("C_dl was not fitted")]
    assert "for end:" in w and "include R_u" in w and "use a CPE in C_dl's place" in w
    assert "only if the instrument's acquisition justifies it" in w
    # a window that starts after the jump misses it too (Codex 2026-12-23)
    late = replace(wave, acquisition=Acquisition("staircase", "sampled", step_V=0.05,
                                                  gamma=1.0, window_s=0.1))  # fmt: skip
    out_late = fit.fit_sweeps([fit.Sweep("late", E, np.concatenate([[0.0], r.current]), late)],
                              Chemistry(), Electrode(area_mm2=1.0), ["Cdl_uF"], workers=1,
                              numerics=Numerics(engine="native"), max_evaluations=2)  # fmt: skip
    assert [w for w in out_late.warnings if w.startswith("C_dl was not fitted for late:")]
    # C_dl not fitted at all: nothing to warn about
    off = fit.fit_sweeps([fit.Sweep("end", E, np.concatenate([[0.0], r.current]), sampled)],
                         Chemistry(), Electrode(area_mm2=1.0), ["E0"], workers=1,
                         numerics=Numerics(engine="native"), max_evaluations=2)  # fmt: skip
    assert not [w for w in off.warnings if "was not fitted" in w]
    # a shared CPE Q (α = 1: zero column on the point-sampled file) is observed through the
    # averaged file, so no warning; with only point-sampled files it is (Codex 2026-12-23)
    from echemlab import background as bgm

    i_all = np.concatenate([[0.0], r.current])
    q1 = bgm.CPE(1.0, share_Q=True)
    mixed = fit.fit_sweeps([fit.Sweep("end", E, i_all, sampled), fit.Sweep("avg", E, i_all, wave)],
                           Chemistry(), Electrode(area_mm2=1.0), ["Cdl_uF"], workers=1,
                           numerics=Numerics(engine="native"), max_evaluations=2,
                           capacitance=q1)  # fmt: skip
    assert not [w for w in mixed.warnings if "was not fitted" in w]
    alone = fit.fit_sweeps([fit.Sweep("end", E, i_all, sampled)], Chemistry(),
                           Electrode(area_mm2=1.0), ["Cdl_uF"], workers=1,
                           numerics=Numerics(engine="native"), max_evaluations=2,
                           capacitance=q1)  # fmt: skip
    assert [w for w in alone.warnings if w.startswith("CPE Q was not fitted for end:")]
    # an averaged staircase observes C_dl: no such warning
    avg = fit.fit_sweeps([fit.Sweep("avg", E, np.concatenate([[0.0], r.current]), wave)],
                         Chemistry(), Electrode(area_mm2=1.0), ["Cdl_uF"], workers=1,
                         numerics=Numerics(engine="native"), max_evaluations=2)  # fmt: skip
    assert not [w for w in avg.warnings if "was not fitted" in w]
    assert fit.cdl_unobserved_warnings([]) == []
    assert fit.cdl_unobserved_warnings(["a", "b"], cpe=True)[0].startswith(
        "CPE Q was not fitted for a, b:"
    )
    assert "use a CPE" not in fit.cdl_unobserved_warnings(["a"], cpe=True)[0]


def test_staircase_rest_rows_hold_the_bulk_profile():
    """A rest row (t = 0) of a staircase at data times holds the bulk as entered,
    not the first step's reacted profile."""
    import numpy as np

    from echemlab import engine
    from echemlab.params import Electrode, Numerics

    wave = Waveform("LSV", 0.3, -0.3, 0.1,
                    acquisition=Acquisition("staircase", "sampled", step_V=0.05))  # fmt: skip
    r = engine.run(Chemistry(), Electrode(area_mm2=1.0), wave, t_eval=np.arange(13) * 0.5,
                   numerics=Numerics(engine="native"))  # fmt: skip
    chem = Chemistry()
    assert np.all(r.profiles["Ox"][0] == chem.c_ox_mM)
    assert np.all(r.profiles["Red"][0] == chem.c_red_mM)
    assert r.profiles["Red"][1][0] > 0  # the first step has reacted


def test_session_keeps_acquisition_edits_and_restores_the_technique_labels():
    """A file's acquisition edit is a restorable column; a solution model's
    staircase and chronocoulometry load as their sidebar labels and fields."""
    from app_parts import session as sess

    edit = {"use": False, ACQ_COLUMN: "ramp", STEP_COLUMN: None, "E_start (V)": 0.4}
    assert sess._wave_values(edit) == edit
    with pytest.raises(ValueError, match="acquisition must be one of"):
        sess._wave_values({ACQ_COLUMN: "pulse"})
    out = {"sol_technique": "LSV"}
    sess._staircase_widgets(Acquisition("staircase", "sampled", step_V=0.005, gamma=0.3), out)
    assert out == {"sol_technique": "Staircase LSV", "sol_stepmV": 5.0,
                   "sol_sampling": "at γ of each step", "sol_gamma": 0.3}  # fmt: skip
    assert set(out) <= sess.SIDEBAR_KEYS
    assert "Staircase LSV" in sess._options()["sol_technique"]
    out = {"sol_technique": "CV"}
    sess._staircase_widgets(Acquisition("staircase", "sampled", 0.005, 1.0, 0.01), out)
    assert out == {"sol_technique": "CV"}  # a window: kept as loaded (ACQ_LOADED)
    sess._staircase_widgets(Acquisition("staircase", "sampled", 0.005, 0.005), out)
    assert out == {"sol_technique": "CV"}  # γ under the widget's 0.01: kept as loaded
