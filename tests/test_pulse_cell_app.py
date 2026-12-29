"""A pulse Simulate in the app with the cell's R_u law or R_p.

The pulse views of the three model families pass the sidebar's cell record
(cell_panel.current()) to the run; this module tests that path. Validation logic:

a. the law and R_p reach the run: a DPV (an SWV for one case) Simulate of a solution
   model, a Butler–Volmer layer and a mixed model with a finite-k_s layer, behind a
   sigmoid or a mixing R_u law or beside R_p, gives the CSV the library gives when called
   directly with the run's own model, electrode, wave and numerics and the CellResistance
   built here (not read from the app), to 1e-9 relative; the same call without the record
   is far off (the record changes the curve);
b. R_p at R_u = 0 against its closed form: the leak E/R_p adds ΔE_pulse/R_p to each DPV
   datum (δi = i(pulse) − i(base)) and 2·ΔE_sw/R_p to each SWV Δi (i_f − i_r, the forward
   half-cycle ΔE_sw beyond the tread and the reverse ΔE_sw before it), whatever the
   faradaic part;
c. the pulse manifest records the cell's block (`resistance:`), as the sweep views do;
d. a combination the library refuses (a Nernstian step behind an R_u law, not yet planned)
   shows the library's message, not a traceback, and plots nothing.

All app runs here are slow (a run behind a law is on the native core).
"""

from __future__ import annotations

import json
from io import StringIO

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest
from test_app import APP, APP_TIMEOUT, capture_downloads, mixed_app, surface_app

from app_parts import cell_panel as cp
from app_parts import mixed_form
from app_parts import simulate_tab as simt
from echemlab import engine, mixed, surface
from echemlab.elements import CellResistance

SIGMOID = CellResistance("sigmoid", 100.0, 1000.0, E_s_V=0.0, w_V=0.05)  # panel defaults
MIXING = CellResistance("mixing", 300.0, 3000.0, reads="S1")
R_P = 1e4  # Ω: a 50 mV pulse leaks 5 µA, the size of the faradaic data here
STEP_MV = 50.0  # a coarse staircase keeps the native runs behind a law short
REL = 1e-9  # the CSV against a direct library call: same arithmetic, CSV round-off only


# ------------------------------------------------------------------ helpers
def _spy(monkeypatch, module, name: str) -> list[tuple]:
    """Record the positional arguments of every call of module.name (the app's cached
    run wrapper) and pass them through."""
    calls: list[tuple] = []
    real = getattr(module, name)

    def spy(*args, **kwargs):
        calls.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(module, name, spy)
    return calls


def _simulate(at) -> None:
    """Press Simulate when the run waits for it (a Kirchhoff-root run)."""
    for b in at.button:
        if (b.label or "").startswith("Simulate"):
            b.click().run()
            return


def _set_cell(at, cell: CellResistance) -> None:
    """Fill the sidebar's cell group with `cell`'s values."""
    if cell.law is not None:
        at.sidebar.selectbox(key=cp.CELL_LAW).set_value(cell.law).run()
        at.sidebar.number_input(key=cp.CELL_R_RED).set_value(cell.R_red_ohm).run()
        at.sidebar.number_input(key=cp.CELL_R_OX).set_value(cell.R_ox_ohm).run()
    if cell.law == "mixing":
        at.sidebar.text_input(key=cp.CELL_READS).set_value(cell.reads).run()
    if cell.law == "sigmoid":
        at.sidebar.number_input(key=cp.CELL_E_S).set_value(cell.E_s_V).run()
        at.sidebar.number_input(key=cp.CELL_W).set_value(cell.w_V).run()
    if np.isfinite(cell.R_p_ohm):
        at.sidebar.checkbox(key=cp.CELL_RP_ON).check().run()
        at.sidebar.number_input(key=cp.CELL_RP).set_value(cell.R_p_ohm).run()


def _pulse(at, prefix: str, technique: str = "DPV") -> None:
    """Switch the sidebar's technique to a coarse pulse."""
    at.sidebar.selectbox(key=f"{prefix}technique").set_value(technique).run()
    at.sidebar.number_input(key=f"{prefix}pstepmV").set_value(STEP_MV).run()


def _sol_app() -> AppTest:
    """The app on its default solution model."""
    return AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()


def _bv_surface_app() -> AppTest:
    """The surface view on a Butler–Volmer layer (k_s 10 s⁻¹): a finite step, which the
    library runs behind a law."""
    at = surface_app()
    at.sidebar.radio(key="s_kinetics").set_value("butler_volmer").run()
    return at


def _finite_mixed_model():
    """test_app.mixed_model with a finite-k_s layer (k_s 10 s⁻¹, Butler–Volmer)."""
    from dataclasses import replace

    from test_app import mixed_model

    model = mixed_model()
    couple = replace(model.surface.couples[0], ks_s=10.0)
    return replace(model, surface=replace(model.surface, couples=(couple,)))


def _library(family: str, args: tuple, cell: CellResistance | None):
    """The library's own run of the app's recorded arguments, with `cell` (None: none)."""
    kw = {} if cell is None else cell.kwargs()
    model, electrode, wave = args[:3]
    if family == "solution":
        return engine.run(model, electrode, wave, numerics=args[3], **kw)
    if family == "surface":
        return surface.simulate(model, engine.electrode_area_m2(electrode), wave, **kw)
    return mixed.simulate(model, electrode, wave, numerics=args[3], **kw)


def _csv_current(downloads: dict) -> np.ndarray:
    """The datum column of the app's curve CSV (DPV δi, SWV Δi)."""
    df = pd.read_csv(StringIO(downloads["Curve (CSV)"]))
    return df["current_A"].to_numpy(float)


def _datum(sim, technique: str) -> np.ndarray:
    """The datum of a library run as the app's pulse view lays it out (simt.pulse_frame)."""
    i = np.asarray(sim.current, float)
    return i[0::2] - i[1::2] if technique == "SWV" else i


FAMILIES = {  # family: (app factory, sidebar prefix, wrapper module, wrapper name)
    "solution": (_sol_app, "sol_", simt, "simulate"),
    "surface": (_bv_surface_app, "s_", simt, "simulate_surface"),
    "mixed": (lambda: mixed_app(_finite_mixed_model()), "m_", mixed_form, "simulate_mixed"),
}


def _run(monkeypatch, family: str, cell: CellResistance, technique: str = "DPV"):
    """App on `family`, a coarse pulse, the cell group set to `cell`, Simulate: (app, CSV
    datum, the run's recorded arguments, downloads)."""
    make, prefix, module, name = FAMILIES[family]
    calls = _spy(monkeypatch, module, name)
    downloads = capture_downloads(monkeypatch)
    at = make()
    _pulse(at, prefix, technique)
    _set_cell(at, cell)
    _simulate(at)
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    args = calls[-1]
    assert args[-1] == cell  # the wrapper's last argument is the cell record
    return at, _csv_current(downloads), args, downloads


# ------------------------------------------------------------------ a, c. a law reaches the run
LAW_CASES = [("solution", SIGMOID), ("surface", MIXING), ("mixed", SIGMOID)]


@pytest.mark.slow
@pytest.mark.parametrize(("family", "cell"), LAW_CASES, ids=[f for f, _ in LAW_CASES])
def test_a_pulse_run_behind_an_r_u_law_is_the_librarys_with_that_law(family, cell, monkeypatch):
    """a, c: the DPV CSV is the library's run with the law, not the constant-R_u run; the
    manifest records the law."""
    _, got, args, downloads = _run(monkeypatch, family, cell)
    want = _datum(_library(family, args, cell), "DPV")
    scale = float(np.max(np.abs(want)))
    assert got.shape == want.shape
    assert np.allclose(got, want, rtol=0, atol=REL * scale)
    plain = _datum(_library(family, args, None), "DPV")
    assert np.max(np.abs(plain - want)) > 1e-3 * scale  # the law changes the curve
    man = json.loads(downloads["Manifest (JSON)"])
    assert man["resistance"] == cell.record()


# ------------------------------------------------------------------ a, b, c. R_p reaches the run
RP_CASES = [("solution", "DPV"), ("solution", "SWV"), ("surface", "DPV"), ("mixed", "DPV")]


@pytest.mark.slow
@pytest.mark.parametrize(("family", "technique"), RP_CASES, ids=[f"{f}-{t}" for f, t in RP_CASES])
def test_a_pulse_run_beside_r_p_adds_its_leak_to_each_datum(family, technique, monkeypatch):
    """a, b, c: with R_p at R_u = 0 the CSV is the library's run with R_p, and the datum
    exceeds the no-R_p run's by ΔE_pulse/R_p (DPV) or 2·ΔE_sw/R_p (SWV), signed as the
    pulse; the manifest records R_p."""
    cell = CellResistance(R_p_ohm=R_P)
    _, got, args, downloads = _run(monkeypatch, family, cell, technique)
    wave = args[2]
    want = _datum(_library(family, args, cell), technique)
    scale = float(np.max(np.abs(want)))
    assert np.allclose(got, want, rtol=0, atol=REL * scale)
    plain = _datum(_library(family, args, None), technique)
    if technique == "DPV":
        leak = wave.pulse.pulse_V / R_P
    else:  # the forward half-cycle steps along the scan (E_end − E_start)
        leak = 2.0 * np.sign(wave.pulse.E_end - wave.E_start) * wave.pulse.amplitude_V / R_P
    assert abs(leak) > 1e-6
    # exact for the leak; the mixed core couples it through its Newton tolerance (~1e-9)
    assert np.allclose(got - plain, leak, rtol=1e-6, atol=0)
    assert json.loads(downloads["Manifest (JSON)"])["resistance"] == cell.record()


# ------------------------------------------------------------------ d. a refusal is shown
REFUSED = {
    "surface": (surface_app, "s_"),  # the default layer is Nernstian
    "mixed": (lambda: mixed_app(), "m_"),  # test_app.mixed_model: a Nernstian layer
}


@pytest.mark.slow
@pytest.mark.parametrize("family", list(REFUSED))
def test_a_nernstian_pulse_behind_a_law_shows_the_librarys_refusal(family, monkeypatch):
    """d: the library refuses a Nernstian step behind R_u (not yet planned); the pulse view
    shows its message, raises nothing and plots no pulse curve."""
    make, prefix = REFUSED[family]
    downloads = capture_downloads(monkeypatch)
    at = make()
    _pulse(at, prefix)
    downloads.clear()  # the runs before the law (default sweep, the plain DPV) exported
    _set_cell(at, SIGMOID)
    _simulate(at)
    assert not at.exception, [e.value for e in at.exception]
    assert any("not yet planned" in e.value and "DPV" in e.value for e in at.error)
    assert "Curve (CSV)" not in downloads
