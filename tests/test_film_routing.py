"""echem-lab 2.0: finite films routed to the core (the only route), the film rows at the
core's rtol, and films on programmes, which were first held and then lifted on their own
grid (surface.FILM_PROGRAMMES_ON_CORE; its gates: test_film_programmes.py); the fixture
`programmes` keeps the switch on here.

Validation logic:
a. Dispatch per class (the table as built), through surface.simulate's metadata: every
   row names the film block (the classes once held are un-held; a CPE behind R_u is
   routed; the old paths are retired). D(θ) films are routed: their rows are in
   test_transport_film_routing.py.
b. Film rows take the core's rtol behind R_u: FilmLawBlock.rtol() is None.
c. Programmes, closed forms. A potential step on a Nernstian film without R_u from far
   below to far above E⁰ is diffusion in a slab with c(0) fixed and no flux at ξ = 1
   (Aoki 1983's film; Crank, *Mathematics of Diffusion*, eq. 4.17's slab): with
   Δx = x(E_step) − x(E_start), the current is i(t) = FAΓ·Δx·(2/τ)·Σ_k exp(−(2k+1)²π²t/4τ)
   and the charge q(t) = FAΓ·Δx·[1 − Σ_k 8/((2k+1)²π²)·exp(−(2k+1)²π²t/4τ)].
   A film much thinner than a step (τ ≪ ΔT) equilibrates within each step: its averaged
   staircase is the Nernstian layer's closed form (whole-step FAΓ·Δz_eq/ΔT; a film of
   one cell is a layer, an identity).
d. Refusals by name: a D(θ) film with its routing off, a film in a mixed model (the film
   block is built for sweeps), and a staircase fit of a film (the cost gate).
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from echemlab import films, fit, mixed, surface
from echemlab.mechanism import ElectronTransfer, MechanismSpec, SpeciesSpec
from echemlab.params import Acquisition, Electrode, Waveform
from echemlab.surface import FARADAY, GAS_CONSTANT, SurfaceCouple, SurfaceModel

AREA = 1e-6  # m², 1 mm²
GAMMA = 1e-9  # mol cm⁻²
V = 0.1
f = FARADAY / (GAS_CONSTANT * 298.15)
FG = FARADAY * AREA * GAMMA * 1e4  # C per unit fraction
CV = Waveform("CV", -0.3, 0.3, V)


def _film(kts, w, Ru=0.0, **kw):
    """One-couple film at w = f·v·τ, k_s·t_scale = kts ('nernst': reversible face)."""
    ks = math.inf if kts == "nernst" else kts * f * V
    return SurfaceModel(couples=(SurfaceCouple(ks_s=ks),), Gamma_mol_cm2=GAMMA,
                        tau_film_s=w / (f * V), Ru_ohm=Ru, **kw)  # fmt: skip


def _stair(sampling="averaged", lo=-0.25, hi=0.25, step=0.005, gamma=1.0):
    """A staircase CV at 0.1 V/s (step time step/V)."""
    acq = Acquisition("staircase", sampling, step_V=step, gamma=gamma)
    return replace(Waveform("CV", lo, hi, V), acquisition=acq)


# ------------------------------------------------------------------ a. dispatch per class
ROWS = [
    # (kts, w, R_u, C_dl, cpe, extra, routed, form)
    (1e2, 1.0, 0.0, 0.0, None, {}, True, "kdev"),  # kinetic, R_u 0
    ("nernst", 1e-2, 0.0, 0.0, None, {}, True, "kdev"),  # thin Nernst, R_u 0
    (1e2, 1e-2, 200.0, 0.0, None, {}, True, "kdev"),  # kinetic behind R_u
    ("nernst", 1.0, 200.0, 1e-9, None, {}, True, "kdev"),  # Nernst behind R_u, C_dl > 0
    ("nernst", 1.0, 200.0, 0.0, None, {}, True, "kabs"),  # C_dl 0, K_film ≤ 300
    ("nernst", 1e-2, 200.0, 1e-9, None, {}, True, "kdev"),  # thin: un-held
    ("nernst", 1.0, 2e4, 0.0, None, {}, True, "kabs"),  # C_dl 0, K_film > 300: un-held
    (1e2, 1.0, 200.0, 0.0, (1e-7, 0.8), {}, True, "kdev"),  # CPE behind R_u, C_∞
]


@pytest.mark.parametrize("kts, w, Ru, Cdl, cpe, extra, routed, form", ROWS)
def test_dispatch_per_class(kts, w, Ru, Cdl, cpe, extra, routed, form):
    """Each row of the table as built runs where the table says: on the core (the old
    integrators of these films were retired)."""
    model = _film(kts, w, Ru, **extra)
    assert surface._film_on_core(model, cpe, AREA, CV, Cdl) is routed
    res = surface.simulate(model, AREA, CV, Cdl_F=0.0 if cpe else Cdl, cpe=cpe)
    assert np.all(np.isfinite(res.current))
    if routed:
        assert res.metadata["surface_path"] == surface.FILM_CORE_PATH_NOTE
        assert res.metadata["film_form"] == films.FORM_NOTE[form]
    else:
        assert "surface_path" not in res.metadata


# ------------------------------------------------------------------ b. rtol
@pytest.mark.parametrize("kts", ["nernst", 1e2])
def test_film_rows_take_the_core_rtol_behind_ru(kts):
    """No block rtol behind R_u (was OHMIC_LAYER_RTOL 1e-9), in both forms."""
    model = _film(kts, 1.0, 200.0)
    for cls in (films.FilmLawBlock, films.DeviationFilmBlock):
        assert cls(model, AREA, CV).rtol() is None


@pytest.mark.slow
def test_routed_film_behind_ru_stays_bounded_at_typical_film_values():
    """The cost rule (test_film_kinetics, now pinned to the old paths) on the shipped
    core: Γ 1e-8 mol/cm² on 10 mm², w 25 at 0.1 V/s, R_u 0.2-1 kΩ, C_dl 1 µF, 0.01-1 V/s:
    the kinetic film (k_s 0.1, 1 s⁻¹) costs < 3× the Nernstian one's RHS evaluations and
    < 20 000 per cycle (measured: Nernst 5 800-8 500, kinetic 6 300-10 400)."""
    tau = 25 / (f * 0.1)
    for v in (0.01, 1.0):
        wave = Waveform("CV", -0.4, 0.6, v)
        for ru in (200.0, 1000.0):
            nfev = {}
            for ks in (math.inf, 0.1, 1.0):
                model = SurfaceModel(couples=(SurfaceCouple(ks_s=ks),), Gamma_mol_cm2=1e-8,
                                     tau_film_s=tau, Ru_ohm=ru)  # fmt: skip
                assert surface._film_on_core(model, None, 1e-5, wave, 1e-6)
                res = films.simulate(model, 1e-5, wave, Cdl_F=1e-6)
                nfev[ks] = res.metadata["integrator"]["nfev"]
            for ks in (0.1, 1.0):
                assert nfev[ks] < 3 * nfev[math.inf] and nfev[ks] < 20_000, (v, ru, nfev)


# ------------------------------------------------------------------ c. programmes
@pytest.fixture
def programmes(monkeypatch):
    """Films on programmes switched on (shipped on; kept explicit here)."""
    monkeypatch.setattr(surface, "FILM_PROGRAMMES_ON_CORE", True)


def test_film_programmes_switched_off_are_held(monkeypatch):
    """With the switch off (shipped on; test_film_programmes.py) every film programme is
    refused with the measured reason."""
    monkeypatch.setattr(surface, "FILM_PROGRAMMES_ON_CORE", False)
    ca = Waveform("CA", E_start=-0.3, E_step=0.3, duration_s=1.0)
    msg = r"CA of this film: .*miss the accuracy target.*not yet planned"
    with pytest.raises(ValueError, match=msg):
        surface.simulate(_film(1e2, 1.0), AREA, ca)
    assert "not yet planned" in surface.programme_refusal(_film("nernst", 1.0))


def _slab(t, tau, dx, charge):
    """The slab series of the module docstring (c), per FΓ."""
    k = np.arange(4000)[:, None]
    e = np.exp(-((2 * k + 1) ** 2) * np.pi**2 * np.asarray(t)[None, :] / (4 * tau))
    if charge:
        return dx * (1 - np.sum(8 / ((2 * k + 1) ** 2 * np.pi**2) * e, axis=0))
    return dx * (2 / tau) * np.sum(e, axis=0)


@pytest.mark.parametrize("observation", ["current", "charge"])
def test_ca_of_a_nernstian_film_is_the_slab_series(observation, programmes):
    """CA and chronocoulometry of a Nernstian film without R_u (τ 0.2 s) from −0.4 to +0.4 V
    against the slab series, on [10 ms, 1 s]: the current to CA_TOL_I of its largest value
    there, the charge to CA_TOL_Q relative (measured below)."""
    tau = 0.2
    model = SurfaceModel(couples=(SurfaceCouple(),), Gamma_mol_cm2=GAMMA, tau_film_s=tau)
    wave = Waveform("CA", E_start=-0.4, E_step=0.4, duration_s=1.0, observation=observation)
    t = np.geomspace(1e-2, 1.0, 25)
    res = surface.simulate(model, AREA, wave, t_eval=t)
    assert res.metadata["surface_path"] == surface.FILM_CORE_PATH_NOTE
    dx = 1 / (1 + math.exp(-0.4 * f)) - 1 / (1 + math.exp(0.4 * f))
    ref = _slab(t, tau, dx, observation == "charge")
    if observation == "charge":
        assert np.max(np.abs(res.charge / FG / ref - 1)) < CA_TOL_Q
    else:
        assert np.max(np.abs(res.current / FG - ref)) < CA_TOL_I * np.max(ref)


# Measured on [10 ms, 1 s] at τ 0.2 s on the one grid (δ from the 1 s leg): 5.4e-5
# of the largest current, 9.7e-5 relative in the charge at 10 ms. Kept as first set,
# though δ now comes from the first output (see test_film_programmes.py).
CA_TOL_I = 1e-4
CA_TOL_Q = 2e-4


def test_thin_film_staircase_is_the_nernstian_layer(programmes):
    """τ = 1e-4 s ≪ the 0.05 s step: each step's whole charge passes within the step, so
    the averaged staircase of the film equals the Nernstian layer's closed form
    (surface._reversible_programme) to 1e-6 of its largest current."""
    layer = SurfaceModel(couples=(SurfaceCouple(),), Gamma_mol_cm2=GAMMA)
    film = replace(layer, tau_film_s=1e-4)
    wave = _stair("averaged", -0.1, 0.1, 0.01)
    ref = surface.simulate(layer, AREA, wave)
    got = surface.simulate(film, AREA, wave)
    assert got.metadata["surface_path"] == surface.FILM_CORE_PATH_NOTE
    assert ref.metadata["surface_path"] == surface.REVERSIBLE_PROGRAMME_NOTE
    np.testing.assert_array_equal(got.time, ref.time)
    big = np.max(np.abs(ref.current))
    assert np.max(np.abs(got.current - ref.current)) < 1e-6 * big


def test_film_staircase_behind_ru_runs_at_the_programme_rtol(programmes, monkeypatch):
    """Behind R_u a film's programme of holds runs at PROGRAMME_HELD_RTOL, as a layer's
    (measured: 1e-8 vs 1e-10 within 6.8e-7 of max|i| on 200-step staircases): the
    numerics the engine receives, and the block adds no rtol of its own."""
    from echemlab import engine

    seen = []
    real = engine._run_programme

    def spy(spec, el, wave, t_eval, cdl, numerics, boundary=None, cpe=None, **cell):
        seen.append((numerics.rtol, boundary.rtol(), type(boundary)))
        return real(spec, el, wave, t_eval, cdl, numerics, boundary=boundary, cpe=cpe, **cell)

    monkeypatch.setattr(engine, "_run_programme", spy)
    model = _film(1e2, 1.0, 200.0)
    res = surface.simulate(model, AREA, _stair("sampled", -0.05, 0.05, 0.01), Cdl_F=1e-9)
    assert seen == [(surface.PROGRAMME_HELD_RTOL, None, films.KFilmLawBlock)]
    assert res.metadata["surface_path"] == surface.FILM_CORE_PATH_NOTE
    assert res.metadata["film_form"] == films.FORM_NOTE["kabs"]
    assert f"{surface.PROGRAMME_HELD_RTOL:g}" in res.metadata["programme_path"]
    assert np.all(np.isfinite(res.current))


# ------------------------------------------------------------------ d. refusals
def test_programme_refusals_name_their_task(monkeypatch, programmes):
    """D(θ) film with its routing off → the old paths read ramps only (routed,
    it runs: test_transport_film_routing.py); the feedback class (C_dl 0, K_film > 300)
    runs (un-held; its hold switch is gone); a film in a mixed model → ramps only (the
    film block is built for sweeps)."""
    ca = Waveform("CA", E_start=-0.3, E_step=0.3, duration_s=1.0)
    with monkeypatch.context() as mp:
        mp.setattr(surface, "ROUTE_TRANSPORT_FILMS_TO_CORE", False)
        with pytest.raises(ValueError, match=r"CA of this film: .*D\(θ\) film routing off"):
            surface.simulate(_film(1e2, 1.0, tau_ratio=2.0), AREA, ca)
    fb = _film("nernst", 1.0, 2e4)
    assert surface.programme_refusal(fb) is None
    assert surface.programme_refusal(fb, None, AREA, 0.0, ca) is None  # un-held
    bystander = MechanismSpec(
        "bystander", (SpeciesSpec("O", 1e-5, 0.0), SpeciesSpec("R", 1e-5, 0.0)),
        (ElectronTransfer("O", "R", 0.0, 1, 1e-2, 0.5),),
    )  # fmt: skip
    mm = mixed.MixedModel(bystander, _film(1e2, 1.0))
    assert "built for sweeps" in mixed.programme_refusal(mm)


def test_staircase_fit_of_a_film_is_refused_before_the_fit(programmes):
    """The cost gate: a film's staircase costs 17-50× a ramp per simulation, so it
    is not fitted; the refusal comes before any simulation of the fit."""
    model = _film(1e2, 1.0)
    wave = _stair("sampled", -0.05, 0.05, 0.01)
    data = surface.simulate(model, AREA, wave)
    sweep = fit.Sweep("a", data.potential, data.current, wave, data.time)
    el = Electrode(geometry="planar", area_mm2=AREA * 1e6)
    with pytest.raises(ValueError, match=r"staircase fit of a finite film is held"):
        fit.fit_sweeps([sweep], model, el, ["S.Gamma"], workers=1, max_evaluations=3)
    assert surface.staircase_fit_refusal(model, CV) is None
    ca = Waveform("CA", E_start=-0.3, E_step=0.3, duration_s=1.0)
    assert surface.staircase_fit_refusal(model, ca) is None
