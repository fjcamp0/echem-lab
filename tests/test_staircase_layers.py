"""Staircase CV/LSV and chronocoulometry for surface-layer and mixed
models, through the entry points the app, fits and batch call (surface.simulate,
mixed.simulate, fit._simulate_plain/_simulate_coupled, fit.fit_sweeps).

Validation logic (the layer staircase without R_u, then with R_u and C_dl):

a. g2 through surface.simulate (no R_u): a Langmuir layer on Montella III's staircase,
   averaged (eq. 20) and sampled at γ = 0.25 and 1 (eq. 19), Λ = 0.01, 1, 100, within
   1e-6 of |ψ|max (Montella 2018, doi 10.1016/j.jelechem.2017.12.016; the closed forms of
   test_staircase_technique.py, read on the PDF), on the core with the absolute layer
   block (surface.py, PROGRAMME_HELD_RTOL's comment: exact holds).
b. g3 through surface.simulate behind R_u with C_dl (a class held back on ramps:
   the core is its only staircase path), averaged, against Montella eq. 30 integrated
   apart (1e-6).
c. the same through the fit's entry points (_simulate_plain, _simulate_coupled at the
   data times n·Δt), mixed.simulate (a layer beside a solution that carries nothing), and
   a fit of staircase data recovering k_s.
d. a Nernstian layer without R_u (closed form, no core): a jump passes FAΓ·Δθ at once,
   so the averaged datum is FAΓΔθ/Δt (+ C_dl·ΔE/Δt) and a point sample on the hold 0;
   it equals the core with k_s → ∞ (BV at 1e6 s⁻¹).
e. chronocoulometry of a kinetic Langmuir layer: q(t) = FAΓ·Δθ_eq·(1 − e^{−κt}),
   κ = k_s(e^{(1−α)fη} + e^{−αfη}) (one first-order relaxation at the step potential),
   through surface.simulate and mixed.simulate; a Nernstian layer's charge is FAΓ·Δθ_eq.
f. refusals by name, never a ramp read: a finite film, a CPE, a
   mixed film; a CA of currents of a Nernstian layer (a Dirac).
g. the app: the per-file default (staircase at R_u = 0 where the model runs one;
   ramp behind R_u, for a Nernstian layer, a film), the refit offer for flagged PalmSens
   data of a layer, the session's staircase fields for s_/m_, the sidebar's selector.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from test_staircase_technique import (
    ALPHA,
    AREA,
    CV,
    DXI,
    E0,
    EL,
    GAMMA,
    STEP_V,
    XI_INIT,
    V,
    _closed_form,
    _layer,
    _montella_eq30,
    _psi,
    f,
)

from echemlab import fit, mixed, surface
from echemlab.mechanism import ElectronTransfer, MechanismSpec, SpeciesSpec
from echemlab.params import Acquisition, Numerics, Waveform
from echemlab.surface import MOL_CM2_TO_MOL_M2, SurfaceCouple, SurfaceModel

F = surface.FARADAY
FAG = F * AREA * GAMMA * MOL_CM2_TO_MOL_M2  # C per unit fraction


def _stair(sampling="averaged", gamma=1.0, wave=CV, step=STEP_V) -> Waveform:
    """Montella's staircase (ΔT = Δξ) as a waveform with an acquisition block."""
    return replace(wave, acquisition=Acquisition("staircase", sampling, step_V=step,
                                                 gamma=gamma))  # fmt: skip


def _bystander() -> MechanismSpec:
    """A solution that carries no current: a couple at zero concentration (mixed.validate
    needs a species and a transfer)."""
    return MechanismSpec(
        "bystander", (SpeciesSpec("O", 1e-5, 0.0), SpeciesSpec("R", 1e-5, 0.0)),
        (ElectronTransfer("O", "R", 0.0, 1, 1e-2, 0.5),),
    )  # fmt: skip


# ---------------------------------------------------------------------- a. g2
@pytest.mark.parametrize("lam", [0.01, 1.0, 100.0])
def test_g2_layer_staircase_through_surface_simulate(lam):
    """g2 at the app/fit entry point: surface.simulate on a staircase block runs the
    routed layer on the core (the absolute block) and equals Montella III eqs. 19-20 within
    1e-6 of |ψ|max, averaged and sampled at γ = 0.25 and 1."""
    model = _layer(lam)
    samp, avg = _closed_form(lam, 0.25)
    samp1, _ = _closed_form(lam, 1.0)
    scale = np.max(np.abs(avg))
    got_avg = surface.simulate(model, AREA, _stair("averaged"))
    got_g = surface.simulate(model, AREA, _stair("sampled", 0.25))
    got_1 = surface.simulate(model, AREA, _stair("sampled", 1.0))
    assert np.max(np.abs(_psi(got_avg.current) - avg)) <= 1e-6 * scale
    assert np.max(np.abs(_psi(got_g.current) - samp)) <= 1e-6 * scale
    assert np.max(np.abs(_psi(got_1.current) - samp1)) <= 1e-6 * scale
    assert got_avg.metadata["surface_path"] == surface.CORE_PATH_NOTE
    assert got_avg.metadata["technique"] == "Staircase CV"
    assert "programme_path" not in got_avg.metadata  # routed, not a held class
    assert "layer_form" not in got_avg.metadata  # the absolute block on holds (surface.py)
    # one datum per step, at the step potentials, sampled times inside the steps
    n = round(2 * (XI_INIT * 2) / DXI)
    assert got_1.current.size == n
    np.testing.assert_allclose(got_1.potential[: n // 2],
                               E0 + (XI_INIT - DXI * np.arange(1, n // 2 + 1)) / f)  # fmt: skip


# ---------------------------------------------------------------------- b. g3
def _g3_model(rho):
    """Montella's layer behind R_u with C_dl at ρ, ρΛ = 0.05, K = 0.03 (his Fig. 4)."""
    K, lam = 0.03, 0.05 / rho
    gamma_m2 = GAMMA * MOL_CM2_TO_MOL_M2
    Ru = rho / (f**2 * F * AREA * gamma_m2 * V)  # eq. 28, z = 1
    Cdl = K * F * f * AREA * gamma_m2
    return replace(_layer(lam), Ru_ohm=Ru), Cdl, lam, K


@pytest.mark.parametrize("rho", [pytest.param(0.03, marks=pytest.mark.slow), 0.3, 3.0])
def test_g3_layer_staircase_behind_ru_and_cdl_through_surface_simulate(rho):
    """g3 at the entry point: a layer behind R_u with C_dl (held back on ramps, so it
    runs on the core at PROGRAMME_HELD_RTOL here) = Montella eq. 30 integrated apart,
    averaged over each step, within 1e-6 of |ψ|max."""
    model, Cdl, lam, K = _g3_model(rho)
    got = surface.simulate(model, AREA, _stair("averaged"), Cdl_F=Cdl)
    ref = _montella_eq30(lam, rho, K)
    avg = _psi(got.current)
    assert np.max(np.abs(avg - ref)) <= 1e-6 * np.max(np.abs(avg))
    assert "programme_path" in got.metadata  # the held class says where it ran


# ---------------------------------------------------------------------- c. fit entry points
def test_g2_g3_through_the_fit_entry_points_at_data_times():
    """fit._simulate_plain (no C_dl) and _simulate_coupled (behind R_u with C_dl) read a
    staircase at the data times n·Δt as surface.simulate's datum of each step; the rest
    point (t = 0) reads 0 A at E_start."""
    model = _layer(1.0)
    wave = _stair("sampled", 0.25)
    full = surface.simulate(model, AREA, wave)
    dt = STEP_V / V
    t = np.arange(full.current.size + 1) * dt  # the rest, then each step's nominal end
    plain = fit._simulate_plain((model, EL, wave, t, None, Numerics()))
    assert plain[0] == 0.0
    np.testing.assert_array_equal(plain[1:], full.current)
    ohmic, Cdl, _, _ = _g3_model(0.3)
    avg = _stair("averaged")
    full = surface.simulate(ohmic, AREA, avg, Cdl_F=Cdl)
    cur, guess, note = fit._simulate_coupled((ohmic, EL, avg, t, None, Cdl, None, Numerics()))
    assert guess is None and note is None
    np.testing.assert_array_equal(cur[1:], full.current)


def test_g2_through_mixed_simulate_with_a_solution_that_carries_nothing():
    """mixed.simulate runs a staircase on the core with LawLayerBlock: g2 averaged (Λ = 1)
    within 1e-6, the layer's own rows (current_surface) equal the total, and the solution's
    part is 0."""
    mm = mixed.MixedModel(_bystander(), _layer(1.0))
    sim = mixed.simulate(mm, EL, _stair("averaged"), numerics=Numerics(rtol=1e-10))
    _, avg = _closed_form(1.0, 0.25)
    assert np.max(np.abs(_psi(sim.current) - avg)) <= 1e-6 * np.max(np.abs(avg))
    np.testing.assert_allclose(sim.current_surface, sim.current, rtol=0, atol=1e-12 * FAG)
    assert np.max(np.abs(sim.current_solution)) <= 1e-12 * FAG
    assert sim.gamma.shape == (sim.time.size, 2)
    assert sim.metadata["technique"] == "Staircase CV"


def test_a_mixed_staircase_splits_layer_and_solution_rows():
    """A layer beside a diffusing couple: the total of each step = the layer's rows + the
    solution's (current_solution), and the layer's rows equal surface.simulate's of the same
    layer alone (no exchange, R_u = 0: parallel channels are additive)."""
    sol = MechanismSpec(
        "couple", (SpeciesSpec("O", 1e-5, 1.0), SpeciesSpec("R", 1e-5, 0.0)),
        (ElectronTransfer("O", "R", 0.0, 1, 1e-2, 0.5),),
    )  # fmt: skip
    lay = _layer(1.0)
    wave = _stair("sampled", 1.0, Waveform("LSV", 0.4, -0.3, 0.1), step=0.01)
    sim = mixed.simulate(mixed.MixedModel(sol, lay), EL, wave)
    alone = surface.simulate(lay, AREA, wave)
    np.testing.assert_allclose(sim.current, sim.current_surface + sim.current_solution,
                               rtol=1e-12, atol=1e-18)  # fmt: skip
    scale = np.max(np.abs(alone.current))
    assert np.max(np.abs(sim.current_surface - alone.current)) <= 1e-6 * scale


@pytest.mark.slow
def test_a_layer_staircase_file_is_fitted_with_the_staircase_observation():
    """Fit: staircase data of a layer (end-of-step sampling, the E_start rest point first)
    recover k_s from a wrong start (1 %); the ramp model on the same data misses it by more
    than 10 % (a sampled staircase reads a slower-looking wave)."""
    truth = replace(_layer(1.0), couples=(SurfaceCouple(E0=E0, ks_s=2.0, alpha=ALPHA),))
    wave = _stair("sampled", 1.0, Waveform("LSV", 0.3, -0.1, 0.1), step=0.02)
    data = surface.simulate(truth, AREA, wave)
    E = np.concatenate([[0.3], data.potential])
    i = np.concatenate([[0.0], data.current])
    guess = replace(truth, couples=(SurfaceCouple(E0=E0, ks_s=6.0, alpha=ALPHA),))
    out = fit.fit_sweeps([fit.Sweep("stair", E, i, wave)], guess, EL, ["ET1.ks"],
                         workers=1, max_evaluations=40)  # fmt: skip
    assert out.values["ET1.ks"] == pytest.approx(2.0, rel=1e-2)
    assert out.r2 > 0.9999
    ramp = Waveform("LSV", 0.3, -0.1, 0.1)
    as_ramp = fit.fit_sweeps([fit.Sweep("ramp", E, i, ramp)], guess, EL, ["ET1.ks"],
                             workers=1, max_evaluations=40)  # fmt: skip
    assert abs(as_ramp.values["ET1.ks"] / 2.0 - 1) > 0.1


# ---------------------------------------------------------------------- d. Nernstian layer
def test_a_nernstian_layer_staircase_is_its_closed_form_and_the_fast_core_limit():
    """No R_u, ks = inf: averaged datum = [FAΓ·Δθ + C_dl·ΔE]/Δt of each jump, a point
    sample on the hold reads 0 A, and both equal the core with BV at k_s = 1e6 s⁻¹."""
    rev = SurfaceModel(couples=(SurfaceCouple(E0=E0),), Gamma_mol_cm2=GAMMA)
    Cdl = 1e-7
    got = surface.simulate(rev, AREA, _stair("averaged"), Cdl_F=Cdl)
    E = got.potential
    prev = np.concatenate([[CV.E_start], E[:-1]])
    th = 1.0 / (1.0 + np.exp(f * (E - E0)))  # reduced fraction
    th_prev = 1.0 / (1.0 + np.exp(f * (prev - E0)))
    dt = STEP_V / V
    want = (FAG * (th_prev - th) + Cdl * (E - prev)) / dt  # oxidation of Red is anodic
    np.testing.assert_allclose(got.current, want, rtol=1e-12, atol=1e-12 * np.max(abs(want)))
    assert got.metadata["surface_path"] == surface.REVERSIBLE_PROGRAMME_NOTE
    assert not np.any(surface.simulate(rev, AREA, _stair("sampled", 0.25)).current)
    fast = replace(rev, couples=(SurfaceCouple(E0=E0, ks_s=1e6),))
    core = surface.simulate(fast, AREA, _stair("averaged"), Cdl_F=Cdl)
    assert np.max(np.abs(core.current - got.current)) <= 1e-6 * np.max(np.abs(got.current))


# ---------------------------------------------------------------------- e. chronocoulometry
def _relaxation(E_rest, E_step, ks):
    """q(t) of one Langmuir couple stepped from rest: first-order relaxation of θ."""
    eta = f * (E_step - E0)
    kappa = ks * (math.exp((1 - ALPHA) * eta) + math.exp(-ALPHA * eta))
    th0 = 1.0 / (1.0 + math.exp(f * (E_rest - E0)))
    th1 = 1.0 / (1.0 + math.exp(eta))
    return lambda t: FAG * (th0 - th1) * (1.0 - np.exp(-kappa * t))


def test_chronocoulometry_of_a_layer_is_its_first_order_relaxation():
    """surface.simulate and mixed.simulate of a CA observed as charge: q(t) − q(0⁻) of a
    kinetic Langmuir layer = FAΓ·Δθ_eq·(1 − e^{−κt}) within 1e-6 of the step's charge; a
    Nernstian layer's charge is FAΓ·Δθ_eq (+ C_dl·ΔE) at every t; a CA of currents of a
    kinetic layer is the derivative, κ·FAΓΔθ·e^{−κt}."""
    ks = 5.0
    cc = Waveform("CA", E_start=0.3, E_step=0.05, duration_s=1.0, observation="charge")
    lay = SurfaceModel(couples=(SurfaceCouple(E0=E0, ks_s=ks, alpha=ALPHA),),
                       Gamma_mol_cm2=GAMMA)  # fmt: skip
    q = _relaxation(cc.E_start, cc.E_step, ks)
    got = surface.simulate(lay, AREA, cc)
    scale = abs(q(np.inf))
    assert np.max(np.abs(got.charge - q(got.time))) <= 1e-6 * scale
    assert "chronocoulometry" in got.metadata["observation"]
    mm = mixed.MixedModel(_bystander(), lay)
    msim = mixed.simulate(mm, EL, cc)
    assert np.max(np.abs(msim.charge - q(msim.time))) <= 1e-6 * scale
    ca = replace(cc, observation="current")
    cur = surface.simulate(lay, AREA, ca, t_eval=np.linspace(0.01, 1.0, 50))
    assert cur.charge is None
    rate = -np.gradient(np.log(np.abs(cur.current)), cur.time)  # κ from the decay
    assert np.median(rate) == pytest.approx(
        ks * (math.exp((1 - ALPHA) * f * (0.05 - E0)) + math.exp(-ALPHA * f * (0.05 - E0))),
        rel=1e-4,
    )
    rev = replace(lay, couples=(SurfaceCouple(E0=E0),))
    Cdl = 2e-7
    qr = surface.simulate(rev, AREA, cc, Cdl_F=Cdl).charge
    want = q(np.inf) + Cdl * (cc.E_step - cc.E_start)
    np.testing.assert_allclose(qr, want, rtol=1e-12)


# ---------------------------------------------------------------------- f. refusals
def test_layers_a_staircase_cannot_run_are_refused_by_name():
    """Never a ramp read: a D(θ) film beyond the blocks' ratio range (other films, and D(θ)
    within 1e±6, run programmes), a mixed film, and a CA of currents of a Nernstian
    layer are refused with the reason; a CPE at α = 1 is the capacitor C_dl and runs;
    Frumkin past g = 2 runs (phase-constant flag: test_surface_phase.py)."""
    stair = _stair("sampled", 1.0)
    kin = _layer(1.0)
    film = replace(kin, tau_film_s=0.1)
    with pytest.raises(ValueError, match=r"Staircase CV of this film: a finite film runs ramps"):
        surface.simulate(replace(film, tau_ratio=1e7), AREA, stair)  # D(θ) past 1e6: the old path
    # a CPE (α < 1) runs staircases (tests/test_programme_cpe.py)
    assert surface.simulate(kin, AREA, stair, cpe=(1e-6, 1.0)).current.size > 0
    phase = replace(kin, lam=3.0)  # g = 3 > 2: runs, flagged
    assert surface._on_phase_path(phase)
    assert surface.programme_refusal(phase) is None
    # films on programmes run (surface.FILM_PROGRAMMES_ON_CORE on; gates in
    # tests/test_film_programmes.py); D(θ) films too, within 1e±6
    assert surface.programme_refusal(film) is None
    assert surface.programme_refusal(kin) is None
    assert surface.programme_refusal(replace(film, tau_ratio=2.0)) is None
    assert "range" in surface.programme_refusal(replace(film, tau_ratio=1e7))
    mm = mixed.MixedModel(_bystander(), film)
    with pytest.raises(ValueError, match=r"of this mixed model: a finite film"):
        mixed.simulate(mm, EL, stair)
    rev = SurfaceModel(couples=(SurfaceCouple(E0=E0),), Gamma_mol_cm2=GAMMA)
    with pytest.raises(ValueError, match=r"Dirac"):
        surface.simulate(rev, AREA, Waveform("CA", E_start=0.3, E_step=0.0))


def test_a_held_frumkin_layer_runs_its_staircase_on_the_core():
    """Frumkin (g ≤ 2), held back on ramps, runs a staircase on the core at
    PROGRAMME_HELD_RTOL and says so; with g → 0 it is the Langmuir layer's staircase."""
    kin = _layer(1.0)
    weak = replace(kin, beta=1e-9, lam=1e-9)
    assert weak.has_interactions and surface._programme_tight(weak)
    got = surface.simulate(weak, AREA, _stair("averaged"))
    ref = surface.simulate(kin, AREA, _stair("averaged"))
    assert "programme_path" in got.metadata
    assert np.max(np.abs(got.current - ref.current)) <= 1e-6 * np.max(np.abs(ref.current))


# ---------------------------------------------------------------------- g. the app
PALMSENS = {"E_step_V": 0.005, "scan_rate_V_s": 0.05}
APP_CV = Waveform("CV", 0.4, -0.2, 0.05)
STAIR = Acquisition("staircase", "sampled", step_V=0.005)


def test_layer_sessions_get_q15s_palmsens_default():
    """A PalmSens file of a kinetic layer or a mixed model at R_u = 0
    defaults to the staircase sampled at the end of each step; behind R_u, for a
    Nernstian layer without R_u and for a film, the ramp, with a note saying why where the
    staircase could run; a model that cannot run one gets no acquisition column."""
    from app_parts import fit_cv

    kin = _layer(1.0)
    mm = mixed.MixedModel(_bystander(), kin)
    for chem in (kin, mm):
        assert fit_cv.default_acquisition(chem, APP_CV, PALMSENS) == STAIR
        assert fit_cv.staircase_note(chem, APP_CV, {"a": PALMSENS}) is None
    ohmic = replace(kin, Ru_ohm=50.0)
    assert fit_cv.default_acquisition(ohmic, APP_CV, PALMSENS) == Acquisition()
    assert "biases k⁰" in fit_cv.staircase_note(ohmic, APP_CV, {"a": PALMSENS})
    rev = SurfaceModel()
    assert fit_cv.default_acquisition(rev, APP_CV, PALMSENS) == Acquisition()
    assert "Nernstian" in fit_cv.staircase_note(rev, APP_CV, {"a": PALMSENS})
    film = replace(kin, tau_film_s=0.1)
    assert fit_cv.default_acquisition(film, APP_CV, PALMSENS) == Acquisition()
    assert fit_cv.staircase_note(film, APP_CV, {"a": PALMSENS}) is None
    assert fit_cv.layer_refusal(film) and fit_cv.layer_refusal(kin) is None
    assert fit_cv.default_acquisition(kin, APP_CV, {}) == Acquisition()  # a text export


def test_a_flagged_layer_session_is_offered_the_refit_and_declining_changes_nothing():
    """Flagged PalmSens data of a surface layer keep the ramp with the flag
    (the old Waveform to the bit), the offer names the file and ΔE, the staircase chosen in
    the row is the refit; a film is not offered what it cannot run."""
    from app_parts import fit_cv

    flagged = replace(APP_CV, acquisition=Acquisition(end_of_step_sampling=True))
    kin = _layer(1.0)
    acq = fit_cv.default_acquisition(kin, flagged, PALMSENS)
    assert acq == flagged.acquisition
    import pandas as pd

    row = pd.Series({"file": "cv.pssession › scan 1", "E_start (V)": 0.4,
                     "E_vertex (V)": -0.2, "scan rate (V/s)": 0.05,
                     **fit_cv.acquisition_cells(acq)})  # fmt: skip
    assert fit_cv.row_waveform(row, flagged) == flagged
    offer = fit_cv.refit_offer(kin, flagged, {"cv.pssession › scan 1": PALMSENS})
    assert "cv.pssession › scan 1" in offer and "5 mV" in offer
    row[fit_cv.ACQ_COLUMN], row[fit_cv.STEP_COLUMN] = "staircase · end of step", 5.0
    assert fit_cv.row_waveform(row, flagged).acquisition == STAIR
    film = replace(kin, tau_film_s=0.1)
    assert fit_cv.refit_offer(film, flagged, {"a": PALMSENS}) is None


def test_layer_session_fields_restore_the_staircase():
    """A surface or mixed session's staircase loads into its sidebar's fields (s_, m_; γ
    under <prefix>stairgamma, apart from the layer's Γ), all allowed session keys and
    options."""
    from app_parts import session as sess

    for prefix in ("s_", "m_"):
        out = {f"{prefix}technique": "CV"}
        sess._staircase_widgets(Acquisition("staircase", "sampled", 0.005, 0.3), out, prefix)
        assert out == {f"{prefix}technique": "Staircase CV", f"{prefix}stepmV": 5.0,
                       f"{prefix}sampling": "at γ of each step",
                       f"{prefix}stairgamma": 0.3}  # fmt: skip
        assert set(out) <= sess.SIDEBAR_KEYS
        assert "Staircase CV" in sess._options()[f"{prefix}technique"]
        assert sess.checked(f"{prefix}stairgamma", 0.3) == 0.3
        out = {f"{prefix}technique": "LSV"}
        sess._staircase_widgets(Acquisition("staircase", "averaged", 0.01), out, prefix)
        assert out[f"{prefix}sampling"] == "averaged over the step"


@pytest.mark.slow
def test_a_surface_staircase_session_saves_and_reloads(monkeypatch):
    """The app: Staircase CV for a surface layer simulates (one datum per step), the session
    saved writes its acquisition block, and loading it back restores the selector and
    fields, whose waveform equals the saved one."""
    from streamlit.testing.v1 import AppTest
    from test_app import APP, APP_TIMEOUT, capture_downloads

    from echemlab.config import read_session

    downloads = capture_downloads(monkeypatch)
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.segmented_control(key="model_kind").set_value("Surface-confined").run()
    at.sidebar.selectbox(key="s_technique").set_value("Staircase CV").run()
    at.sidebar.number_input(key="s_stepmV").set_value(20.0).run()
    at.sidebar.selectbox(key="s_sampling").set_value("averaged over the step").run()
    assert not at.exception and not at.error, [e.value for e in at.error]
    text = downloads["Save session (.yaml)"]  # the fresh app below saves its own
    saved = read_session(text)
    block = saved.config["waveform"]["acquisition"]
    assert Waveform(acquisition=block).acquisition == Acquisition("staircase", "averaged",
                                                                  step_V=0.02)  # fmt: skip
    again = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    again.sidebar.file_uploader(key="session_upload").set_value(
        [("s.yaml", text.encode(), "application/x-yaml")]
    ).run()
    assert not again.exception
    assert again.sidebar.selectbox(key="s_technique").value == "Staircase CV"
    assert again.sidebar.number_input(key="s_stepmV").value == 20.0
    assert again.sidebar.selectbox(key="s_sampling").value == "averaged over the step"


# ---------------------------------------------------------------------- h. Regressions
def test_staircase_times_are_checked_and_the_held_note_names_its_tolerances():
    """NaN, negative or late output times of a staircase are refused (they read the rest
    or the last step), in surface.simulate (core and closed form) and mixed.simulate.
    Behind R_u the held note names the layer rows' own OHMIC_LAYER_RTOL."""
    rev = SurfaceModel(couples=(SurfaceCouple(E0=E0),), Gamma_mol_cm2=GAMMA)
    wave = _stair("sampled", 1.0, Waveform("LSV", 0.3, -0.1, 0.1), step=0.02)
    mm = mixed.MixedModel(_bystander(), _layer(1.0))
    for bad in ([-1.0, 1.0], [0.5, np.nan], [0.5, 20.0], [[0.5]], []):
        for run in (lambda t: surface.simulate(rev, AREA, wave, t_eval=t),
                    lambda t: surface.simulate(_layer(1.0), AREA, wave, t_eval=t),
                    lambda t: mixed.simulate(mm, EL, wave, t_eval=t)):  # fmt: skip
            with pytest.raises(ValueError, match="t_eval must be"):
                run(np.asarray(bad, float))
    ohmic = replace(_layer(1.0), Ru_ohm=10.0)
    note = surface.simulate(ohmic, AREA, wave, Cdl_F=1e-8).metadata["programme_path"]
    assert f"OHMIC_LAYER_RTOL = {surface.OHMIC_LAYER_RTOL:g}" in note


# ---------------------------------------------------------------------- i. refusals
SHORT = _stair("sampled", 1.0, Waveform("LSV", 0.3, -0.1, 0.1), step=0.02)  # 20 steps
CC = Waveform("CA", E_start=0.3, E_step=0.0, observation="charge")
KMAX = surface.STAIRCASE_MAX_K_CDL0  # 1e4 on programmes


def _ru_for_K(model, K):
    """R_u at which layers.feedback_K of `model` is K (K ∝ R_u)."""
    from echemlab import layers
    from echemlab import programme as pg

    prog = pg.compile_waveform(SHORT)[0]
    unit = layers.feedback_K(layers.SurfaceLayerBlock(replace(model, Ru_ohm=1.0), AREA, prog))
    return K / unit


def test_programme_classes_are_refused_on_every_programme_and_say_not_yet_planned():
    """A repulsive Frumkin layer (any R_u), a reversible couple behind
    R_u, and C_dl = 0 behind R_u at K > STAIRCASE_MAX_K_CDL0 are refused on a staircase, a
    CA and chronocoulometry, with the measurement and "not yet planned" named; never run, never a
    ramp."""
    kin = _layer(100.0)
    rev = SurfaceModel(couples=(SurfaceCouple(E0=E0),), Gamma_mol_cm2=GAMMA, Ru_ohm=10.0)
    rep = replace(kin, lam=-1e-9)
    assert rep.g < 0
    big = replace(kin, Ru_ohm=_ru_for_K(kin, KMAX * (1 + 1e-6)))
    cases = [(rep, 0.0, "repulsive Frumkin"), (replace(rep, Ru_ohm=10.0), 1e-8, "repulsive"),
             (rev, 1e-8, "Nernstian \\(reversible\\) step behind R_u"),
             (big, 0.0, "K = R_u·k_s·C_ads = 1e\\+04 > 10000: past the measured")]  # fmt: skip
    for model, cdl, why in cases:
        for wave in (SHORT, CC, replace(CC, observation="current")):
            with pytest.raises(ValueError, match=why) as err:
                surface.simulate(model, AREA, wave, Cdl_F=cdl)
            assert "not yet planned" in str(err.value)
    assert surface.programme_refusal(rep) and surface.programme_refusal(rev)
    assert surface.programme_refusal(big) is None  # K needs area and C_dl (the app's call)
    assert surface.programme_refusal(big, None, AREA, 0.0)


def test_programme_refusal_boundaries_both_sides():
    """The other side of each boundary runs: g = 0⁺ (attractive, existing test), a Nernstian
    layer at R_u = 0 (closed form), a finite k_s behind R_u, K just at the threshold, and
    the same K with C_dl > 0 (no elimination of E_eff)."""
    kin = _layer(100.0)
    assert surface.programme_refusal(replace(kin, lam=1e-9)) is None
    rev = SurfaceModel(couples=(SurfaceCouple(E0=E0),), Gamma_mol_cm2=GAMMA)
    assert surface.programme_refusal(rev) is None
    assert surface.programme_refusal(replace(rev, Ru_ohm=10.0)) is not None
    at = replace(kin, Ru_ohm=_ru_for_K(kin, KMAX))
    above = replace(kin, Ru_ohm=_ru_for_K(kin, KMAX * (1 + 1e-6)))
    assert surface.programme_refusal(at, None, AREA, 0.0) is None
    assert surface.programme_refusal(above, None, AREA, 0.0) is not None
    assert surface.programme_refusal(above, None, AREA, 1e-12) is None
    # K is the programme's: the same at any step length or scan rate (t_scale cancels)
    from echemlab import layers

    for w in (SHORT, CC, Waveform("CV", 0.3, -0.1, 10.0)):
        prog = w if w.technique == "CV" else None
        block = layers.SurfaceLayerBlock(above, AREA, prog or _prog(w))
        assert layers.feedback_K(block) == pytest.approx(KMAX * (1 + 1e-6), rel=1e-12)


def test_cdl0_feedback_k_5e3_runs_its_staircase_against_a_converged_reference(monkeypatch):
    """At C_dl 0 behind R_u a staircase runs up to K = STAIRCASE_MAX_K_CDL0
    (1e3 and 1e4 measured within 4.5e-7). K = 5e3 (k_s 1e4 s⁻¹, Montella's
    160-step CV sampled at γ 0.25, the worst sampling measured) is within 5e-7 of i_rev of
    the absolute block at rtol 1e-12, layer rows 1e-12 (measured 1.2e-7)."""
    from echemlab import engine, layers, params, solution
    from echemlab import programme as pg

    kin = SurfaceModel(couples=(SurfaceCouple(E0=E0, ks_s=1e4, alpha=ALPHA),),
                       Gamma_mol_cm2=GAMMA)  # fmt: skip
    kin = replace(kin, Ru_ohm=_ru_for_K(kin, 5e3))
    wave = _stair("sampled", 0.25)
    assert 300.0 < 5e3 < KMAX and surface.programme_refusal(kin, None, AREA, 0.0) is None
    got = np.asarray(surface.simulate(kin, AREA, wave, Cdl_F=0.0).current, float)
    # converged reference: past the production floor (RTOL_FLOOR 1e-10) on purpose
    monkeypatch.setattr(params, "RTOL_FLOOR", 1e-13)
    monkeypatch.setattr(solution, "RTOL_FLOOR", 1e-13)
    monkeypatch.setattr(surface, "OHMIC_LAYER_RTOL", 1e-12)
    block = layers.SurfaceLayerBlock(kin, AREA, pg.compile_waveform(wave)[0])
    assert layers.feedback_K(block) == pytest.approx(5e3, rel=1e-9)
    spec = MechanismSpec("surface layer", (), (), Ru_ohm=float(kin.Ru_ohm))
    ref = engine._run_programme(spec, EL, wave, None, 0.0, Numerics(rtol=1e-12), boundary=block)
    ref = np.asarray(ref.current, float)
    i_rev = surface.FARADAY**2 * AREA * GAMMA * MOL_CM2_TO_MOL_M2 * V / (
        4 * surface.GAS_CONSTANT * 298.15)  # fmt: skip
    assert got.shape == ref.shape == (160,)
    assert np.max(np.abs(got - ref)) / max(np.abs(ref).max(), i_rev) < 5e-7


def _prog(wave):
    """The core programme of a staircase or a CA."""
    from echemlab import programme as pg

    return pg.from_waveform(wave) if wave.technique == "CA" else pg.compile_waveform(wave)[0]


def test_a_layer_held_on_ramps_only_for_speed_runs_its_staircase():
    """A layer behind R_u with k_s·t_scale < 1 is held on ramps for speed only: on a
    staircase it runs on the core (programme_path says at which rtol), at C_dl 0 and > 0."""
    slow = replace(_layer(0.01), Ru_ohm=50.0)  # k_s 0.039 s⁻¹
    ramp = Waveform("LSV", 0.3, -0.1, 0.1)
    assert surface._held_back(slow, AREA, ramp, 0.0)
    for cdl in (0.0, 1e-8):
        got = surface.simulate(slow, AREA, SHORT, Cdl_F=cdl)
        assert got.current.size == 20 and np.all(np.isfinite(got.current))
        assert "programme_path" in got.metadata


def test_mixed_programme_classes_are_refused_like_the_layer():
    """mixed.simulate refuses the same classes on a programme (the same block runs them): a
    reversible couple behind R_u, and C_dl = 0 past the feedback K; C_dl > 0 is not."""
    kin = _layer(100.0)
    nernst = SurfaceModel(couples=(SurfaceCouple(E0=E0),), Gamma_mol_cm2=GAMMA)
    rev = mixed.MixedModel(_bystander(), nernst, Ru_ohm=10.0)
    with pytest.raises(ValueError, match="of this mixed model: a Nernstian"):
        mixed.simulate(rev, EL, SHORT, Cdl_F=1e-8)
    assert mixed.programme_refusal(replace(rev, Ru_ohm=0.0)) is None
    ru = _ru_for_K(kin, 2e4)
    big = mixed.MixedModel(_bystander(), kin, Ru_ohm=ru)
    with pytest.raises(ValueError, match="K = R_u·k_s·C_ads = 2e\\+04 > 10000"):
        mixed.simulate(big, EL, SHORT)
    assert mixed.programme_refusal(big, AREA, 1e-9) is None
    assert mixed.programme_refusal(big) is None


def test_fit_and_app_say_why_a_refused_layer_cannot_run_a_staircase():
    """fit_sweeps refuses a staircase of a refused class before the fit (inside it, a
    trial's ValueError only steers the optimiser back, which would hide it); the app's
    layer_refusal hides the acquisition column and keeps the ramp default."""
    from app_parts import fit_cv

    rev = SurfaceModel(couples=(SurfaceCouple(E0=E0),), Gamma_mol_cm2=GAMMA, Ru_ohm=10.0)
    E = np.linspace(0.3, -0.1, 21)
    sw = fit.Sweep("stair", E, np.zeros(21), SHORT)
    with pytest.raises(ValueError, match="cannot be fitted: a Nernstian.*not yet planned"):
        fit.fit_sweeps([sw], rev, EL, ["S.Gamma"], workers=1, max_evaluations=2)
    assert "not yet planned" in fit_cv.layer_refusal(rev)
    assert fit_cv.default_acquisition(rev, APP_CV, PALMSENS) == Acquisition()
    assert fit_cv.staircase_note(rev, APP_CV, {"a": PALMSENS}) is None


@pytest.mark.slow
def test_the_simulate_tab_shows_the_programme_refusal():
    """The app: a Nernstian layer behind R_u on Staircase CV shows the refusal in the
    Simulate tab instead of a curve."""
    from streamlit.testing.v1 import AppTest
    from test_app import APP, APP_TIMEOUT

    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.segmented_control(key="model_kind").set_value("Surface-confined").run()
    at.sidebar.number_input(key="s_Ru").set_value(50.0).run()
    at.sidebar.selectbox(key="s_technique").set_value("Staircase CV").run()
    assert not at.exception
    assert any("not yet planned" in e.value for e in at.error), [e.value for e in at.error]


# ---------------------------------------------------------------------- j. Regressions
def test_k_at_the_threshold_square_mixed_ca_and_fit_entry_points():
    """A staircase whose feedback K is 300.0 is not refused for the hold's round-off (k_s 100,
    R_u 3 195 417.818269772 Ω). A reversible square scheme
    behind R_u is refused; mixed models refuse on a CA and chronocoulometry too, and judge
    K at Γ_max; fit._simulate_plain/_simulate_coupled carry the refusal; refit_offer is
    not made to a refused layer. (A repulsive mixed layer is refused by
    MixedModel.validate before any technique.)"""
    from app_parts import fit_cv
    from echemlab import layers
    from echemlab import programme as pg

    kin = replace(_layer(1.0), couples=(SurfaceCouple(E0=E0, ks_s=100.0, alpha=ALPHA),),
                  Ru_ohm=3195417.818269772)  # fmt: skip
    block = layers.SurfaceLayerBlock(kin, AREA, pg.compile_waveform(SHORT)[0])
    assert layers.feedback_K(block) == pytest.approx(300.0, rel=1e-14)
    assert surface.programme_refusal(kin, None, AREA, 0.0) is None
    sq = SurfaceModel(couples=(SurfaceCouple(E0=E0, ks_s=10.0, alpha=ALPHA),),
                      Gamma_mol_cm2=GAMMA, square=surface.SurfaceSquare(ks_s=10.0),
                      Ru_ohm=10.0)  # fmt: skip
    assert any(r == math.inf for r in sq.square.rates)
    assert "Nernstian" in surface.programme_refusal(sq)
    assert surface.programme_refusal(replace(sq, Ru_ohm=0.0)) is None
    nernst = SurfaceModel(couples=(SurfaceCouple(E0=E0),), Gamma_mol_cm2=GAMMA)
    rev = mixed.MixedModel(_bystander(), nernst, Ru_ohm=10.0)
    for wave in (CC, replace(CC, observation="current")):
        with pytest.raises(ValueError, match="mixed model: a Nernstian.*not yet planned"):
            mixed.simulate(rev, EL, wave, Cdl_F=1e-8)
    lay = _layer(100.0)
    ru = _ru_for_K(lay, 0.6 * KMAX)  # K 6e3 at Γ_T, 1.2e4 at Γ_max = 2 Γ_T
    assert mixed.programme_refusal(mixed.MixedModel(_bystander(), lay, Ru_ohm=ru), AREA, 0.0) \
        is None  # fmt: skip
    capped = mixed.MixedModel(_bystander(), lay, Ru_ohm=ru, Gamma_max_mol_cm2=2 * GAMMA)
    assert "K = R_u·k_s·C_ads = 1.2e+04" in mixed.programme_refusal(capped, AREA, 0.0)
    ohmic_rev = replace(nernst, Ru_ohm=10.0)
    t = np.arange(21) * 0.2
    with pytest.raises(ValueError, match="not yet planned"):
        fit._simulate_plain((ohmic_rev, EL, SHORT, t, None, Numerics()))
    with pytest.raises(ValueError, match="not yet planned"):
        fit._simulate_coupled((ohmic_rev, EL, SHORT, t, None, 1e-8, None, Numerics()))
    flagged = replace(APP_CV, acquisition=Acquisition(end_of_step_sampling=True))
    assert fit_cv.refit_offer(ohmic_rev, flagged, {"a": PALMSENS}) is None
    assert fit_cv.refit_offer(replace(_layer(1.0), lam=-0.1), flagged, {"a": PALMSENS}) is None


# ---------------------------------------------------------------------- k. block choice
@pytest.mark.slow  # 13-20 s: the deviation block's run
@pytest.mark.parametrize("cdl", [0.0, 1e-7])
def test_fast_couples_behind_ru_run_the_absolute_block_within_j3(cdl):
    """Measurement: on a staircase the absolute block is within 1e-5 of the reversible peak
    of a converged reference for k_s 1e4-1e6 behind R_u (K 1-300, C_dl 0 and 1e-7 F) and
    1.4-89x faster than the deviation form, so _simulate_programme keeps it everywhere.
    Pinned here: a fast couple (k_s 1e5 s⁻¹, K 30) behind R_u runs the absolute block and
    agrees with the deviation block's run, a different formulation, within 1e-5 of the
    reversible peak, averaged and sampled at γ = 0.25. The block is read where
    _run_programme receives it (metadata cannot see it)."""
    from echemlab import engine, layers
    from echemlab import programme as pg
    from echemlab.mechanism import MechanismSpec as Spec

    seen, run = [], engine._run_programme

    def spy(*args, boundary=None, **kw):
        seen.append(type(boundary))
        return run(*args, boundary=boundary, **kw)

    lay = SurfaceModel(couples=(SurfaceCouple(E0=0.1, ks_s=1e5, alpha=ALPHA),),
                       Gamma_mol_cm2=GAMMA)  # fmt: skip
    lay = replace(lay, Ru_ohm=_ru_for_K(lay, 30.0))
    i_rev = FAG * f * 0.1 / 4  # n²F²AΓv/4RT of the equivalent ramp (A)
    for samp, gam in (("averaged", 1.0), ("sampled", 0.25)):
        wave = replace(SHORT, acquisition=Acquisition("staircase", samp, step_V=0.02, gamma=gam))
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(engine, "_run_programme", spy)
            got = surface.simulate(lay, AREA, wave, Cdl_F=cdl)
        assert seen.pop() is layers.SurfaceLayerBlock
        dev = layers.DeviationLayerBlock(lay, AREA, pg.compile_waveform(wave)[0])
        ref = engine._run_programme(Spec("s", (), (), Ru_ohm=lay.Ru_ohm), EL, wave, None, cdl,
                                    Numerics(rtol=1e-10), boundary=dev)  # fmt: skip
        assert np.max(np.abs(got.current - ref.current)) <= 1e-5 * i_rev
