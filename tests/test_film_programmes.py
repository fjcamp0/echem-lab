"""echem-lab 2.0: the film grid on programmes, and films on staircases, CA and
chronocoulometry, once refused, now run.

Validation logic:
a. The rule (films.programme_grid): a ramp keeps the one grid (refine 1, δ from t_scale);
   a staircase takes the one grid refined ×PROGRAMME_STAIRCASE_REFINE; a step (CA,
   chronocoulometry) sizes δ from its first output time after the step, as
   solution._mesh's ℓ_min (step_first_time). The thin class reads w_max of t_scale, not
   the grid's; the feedback class reads K_film on the grid that runs (its g0).
b. Chronocoulometry, closed form: a potential step on a Nernstian film without R_u from far
   below to far above E⁰ is diffusion in a slab with c(0) fixed and no flux at ξ = 1
   (Aoki 1983; Crank, *Mathematics of Diffusion*, eq. 4.17's slab): with
   Δx = x(E_step) − x(E_start),
   q(t) = FAΓ·Δx·[1 − Σ_k 8/((2k+1)²π²)·exp(−(2k+1)²π²t/4τ)] and
   i(t) = FAΓ·Δx·(2/τ)·Σ_k exp(−(2k+1)²π²t/4τ). Chronocoulometry over [1 ms, 1 s] to
   G8_TOL, 5e-5 relative, at τ 0.02, 0.2 and 5 s.
c. The film on one grid and chronocoulometry, by refinement (slow): the shipped run against
   a Richardson reference of the same programme on grids refined ×2 and ×4 beyond it
   (r, 2r, 4r: ref = y_4r + (y_4r − y_2r)/3, second order), for Nernstian and kinetic films,
   at R_u 0 and behind R_u (routed classes), w 1 and 25: sampled staircases (γ 1 and 0.25) within
   1e-5 of i_p, averaged ones too; chronocoulometry within 5e-5 relative on [1 ms, 1 s].
d. Refusals for what stays held (a D(θ) film with its routing off, a film in a mixed
   model, a staircase fit of a film) are tested in test_film_routing.py.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from echemlab import films, solution, surface
from echemlab import programme as pg
from echemlab.params import Acquisition, Waveform
from echemlab.surface import FARADAY, GAS_CONSTANT, SurfaceCouple, SurfaceModel

AREA = 1e-6  # m², 1 mm²
GAMMA = 1e-9  # mol cm⁻²
f = FARADAY / (GAS_CONSTANT * 298.15)
FG = FARADAY * AREA * GAMMA * 1e4  # C per unit fraction
G8_TOL = 5e-5  # chronocoulometry, relative
E10_TOL = 1e-5  # film on one grid, of i_p
T_CC = np.geomspace(1e-3, 1.0, 13)  # chronocoulometry samples, [1 ms, 1 s]


def _stair(sampling="sampled", gamma=1.0):
    """Staircase CV −0.1…0.1 V, 10 mV per 0.1 s (0.1 V/s; the programme the grid was
    measured on)."""
    acq = Acquisition("staircase", sampling, step_V=0.01, gamma=gamma)
    return replace(Waveform("CV", -0.1, 0.1, 0.1), acquisition=acq)


def _ca(observation="charge"):
    """A step from −0.4 to +0.4 V around E⁰ = 0, held 1 s."""
    return Waveform("CA", E_start=-0.4, E_step=0.4, duration_s=1.0, observation=observation)


def _model(ks=None, tau=0.2, Ru=0.0):
    """One-couple film, Nernstian (ks None) or Butler–Volmer at k_s (s⁻¹)."""
    cp = SurfaceCouple() if ks is None else SurfaceCouple(ks_s=ks)
    return SurfaceModel(couples=(cp,), Gamma_mol_cm2=GAMMA, tau_film_s=tau, Ru_ohm=Ru)


# ------------------------------------------------------------------ a. the rule
def test_programme_grid_rule():
    """Ramp (1, None); staircase (refine 2, None); a step: t_grid = the first output time
    after the step (an output at the step itself is the step, not an interval)."""
    ramp = pg.as_programme(Waveform("CV", -0.1, 0.1, 0.1))
    assert films.programme_grid(ramp, np.linspace(0, 4, 9)) == (1.0, None)
    stair = pg.compile_waveform(_stair())[0]
    assert films.programme_grid(stair, np.zeros(0)) == (films.PROGRAMME_STAIRCASE_REFINE, None)
    assert films.PROGRAMME_STAIRCASE_REFINE == 2.0
    step = pg.from_waveform(_ca())
    assert films.is_step(step) and not films.is_step(stair)
    assert films.programme_grid(step, np.concatenate([[0.0], T_CC])) == (1.0, 1e-3)
    # the default CA output times: CA_POINTS evenly from 0
    t_def = solution._output_times(_ca(), solution._programme(_ca()), None)
    assert films.programme_grid(step, t_def)[1] == pytest.approx(t_def[1])


def test_step_grid_from_first_output_keeps_the_class():
    """δ from the first output (1 ms, τ 0.2 s): the first cell FILM_H0·√(t₁/(n·τ)), finer
    than the one grid's (δ = 1 from the 1 s leg); w_max (the held classes' w) unchanged."""
    model = _model()
    step = pg.from_waveform(_ca())
    one = films.FilmLawBlock(model, AREA, step)
    cc = films.FilmLawBlock(model, AREA, step, t_grid=1e-3)
    assert cc.w_max == one.w_max
    assert cc.h[0] == pytest.approx(films.film_grid(0.2 / 1e-3)[0][0])
    # δ = √(t₁/τ) = 0.071 against 1: ~14× finer at the face (the half-scaling aside)
    assert 10 < one.h[0] / cc.h[0] < 20
    # a t_grid longer than t_scale changes nothing; a bad one is an error
    assert np.array_equal(films.FilmLawBlock(model, AREA, step, t_grid=10.0).h, one.h)
    with pytest.raises(ValueError, match="time scale"):
        films.FilmLawBlock(model, AREA, step, t_grid=0.0)


def test_simulate_passes_the_rule_to_the_block(monkeypatch):
    """surface.simulate builds the film block with programme_grid's (refine, t_grid)."""
    seen = []
    real = films.make_film_block

    def spy(*a, **k):
        seen.append((k.get("refine"), k.get("t_grid")))
        return real(*a, **k)

    monkeypatch.setattr(films, "make_film_block", spy)
    surface.simulate(_model(), AREA, _ca(), t_eval=T_CC)
    surface.simulate(_model(tau=1e-3), AREA, _stair("averaged"))
    assert seen == [(1.0, 1e-3), (films.PROGRAMME_STAIRCASE_REFINE, None)]


def test_film_programmes_ship_on():
    """A film's CA, once refused, runs on the core; the switch's off message stays."""
    assert surface.FILM_PROGRAMMES_ON_CORE is True
    res = surface.simulate(_model(ks=10.0), AREA, _ca("current"), t_eval=T_CC)
    assert res.metadata["surface_path"] == surface.FILM_CORE_PATH_NOTE
    assert surface.programme_refusal(_model()) is None


# ------------------------------------------------------ b. chronocoulometry, closed form
def _slab(t, tau, charge):
    """The slab series of the module docstring (b), per FΓ, for the step of _ca()."""
    dx = 1 / (1 + math.exp(-0.4 * f)) - 1 / (1 + math.exp(0.4 * f))
    k = np.arange(4000)[:, None]
    e = np.exp(-((2 * k + 1) ** 2) * np.pi**2 * np.asarray(t)[None, :] / (4 * tau))
    if charge:
        return dx * (1 - np.sum(8 / ((2 * k + 1) ** 2 * np.pi**2) * e, axis=0))
    return dx * (2 / tau) * np.sum(e, axis=0)


@pytest.mark.parametrize("tau", [0.02, 0.2, 5.0])
def test_chronocoulometry_of_a_nernstian_film_meets_g8(tau):
    """Chronocoulometry on [1 ms, 1 s] against the slab series (b), each sample relative to
    itself."""
    res = surface.simulate(_model(tau=tau), AREA, _ca(), t_eval=T_CC)
    ref = _slab(T_CC, tau, True)
    assert np.max(np.abs(res.charge / FG / ref - 1)) < G8_TOL


def test_ca_current_of_a_nernstian_film_is_the_slab_series():
    """The CA current at the same samples, to CA_TOL_I of the largest current there."""
    res = surface.simulate(_model(), AREA, _ca("current"), t_eval=T_CC)
    ref = _slab(T_CC, 0.2, False)
    assert np.max(np.abs(res.current / FG - ref)) < CA_TOL_I * np.max(ref)


# Measured on [1 ms, 1 s]: current 1.2e-6 (τ 0.02 s) to 3.1e-6 (τ 0.2, 5 s) of its
# largest value; the charge 8.4e-6 relative at every τ (on the ramp's one grid: 4.3e-4 at
# 1 ms).
CA_TOL_I = 1e-5


# ------------------------------------------- c. one grid and chronocoulometry, refined
def _refined(model, wave, Cdl, t_eval, scale, monkeypatch):
    """(surface.simulate with programme_grid's refine multiplied by `scale`, t_grid kept;
    the cell count of the block it ran)."""
    real, make = films.programme_grid, films.make_film_block
    cells = []

    def spy(*a, **k):
        block = make(*a, **k)
        cells.append(block.cells)
        return block

    with monkeypatch.context() as mp:
        mp.setattr(films, "programme_grid", lambda p, t, s=None: (real(p, t, s)[0] * scale,
                                                                   real(p, t, s)[1]))  # fmt: skip
        mp.setattr(films, "make_film_block", spy)
        res = surface.simulate(model, AREA, wave, t_eval=t_eval, Cdl_F=Cdl)
    return res, cells[-1]


def _richardson_error(model, wave, Cdl, monkeypatch, t_eval=None, charge=False):
    """(shipped run, its error against Richardson of the ×2 and ×4 grids) — second order
    (refinement ratios 3.8–4.0)."""
    out = [_refined(model, wave, Cdl, t_eval, s, monkeypatch) for s in (1, 2, 4)]
    # the refinement reached the grid (else the error reads 0)
    cells = [c for _, c in out]
    assert cells[0] < cells[1] < cells[2], cells
    y1, y2, y4 = (np.asarray(r.charge if charge else r.current) for r, _ in out)
    ref = y4 + (y4 - y2) / 3
    return out[0][0], y1, ref


# (label, k_s s⁻¹ or None, τ s, R_u Ω, C_dl F, sampling, γ): w = f·v·τ ≈ 1 (τ 0.257 s)
# and 25 (6.4 s) at 0.1 V/s; behind R_u routed classes only. A subset of a wider probe
# (every row passes), chosen for the worst rows per class and a bounded cost (the ×4
# reference behind R_u at C_dl 0 took 7 min, so behind R_u C_dl > 0).
STAIR_CASES = [
    ("nernst w1 γ1", None, 0.257, 0.0, 0.0, "sampled", 1.0),
    ("nernst w1 γ0.25", None, 0.257, 0.0, 0.0, "sampled", 0.25),
    ("nernst w1 averaged", None, 0.257, 0.0, 0.0, "averaged", 1.0),
    ("nernst w25 γ0.25", None, 6.4, 0.0, 0.0, "sampled", 0.25),
    ("nernst w25 averaged", None, 6.4, 0.0, 0.0, "averaged", 1.0),
    ("kinetic w1 γ0.25", 10.0, 0.257, 0.0, 0.0, "sampled", 0.25),
    ("kinetic w25 γ1", 10.0, 6.4, 0.0, 0.0, "sampled", 1.0),
    ("nernst w1 R_u γ0.25", None, 0.257, 200.0, 1e-7, "sampled", 0.25),
    ("kinetic w25 R_u γ1", 10.0, 6.4, 200.0, 1e-7, "sampled", 1.0),
]


@pytest.mark.slow
@pytest.mark.parametrize(
    "label, ks, tau, Ru, Cdl, sampling, gamma", STAIR_CASES, ids=[c[0] for c in STAIR_CASES]
)
def test_film_staircase_meets_e10(label, ks, tau, Ru, Cdl, sampling, gamma, monkeypatch):
    """The film on one grid, on a staircase: the shipped run (one grid ×2) within 1e-5 of i_p of the
    Richardson reference (c)."""
    model = _model(ks, tau, Ru)
    res, y, ref = _richardson_error(model, _stair(sampling, gamma), Cdl, monkeypatch)
    assert res.metadata["surface_path"] == surface.FILM_CORE_PATH_NOTE
    assert np.max(np.abs(y - ref)) < E10_TOL * np.max(np.abs(ref))


# Behind R_u at C_dl 0 the ×4 reference of a CA took 49 min (the shipped grid: 5 s): that
# row was measured once, not tested (7.3e-6 relative in the charge).
CC_CASES = [
    ("nernst", None, 0.2, 0.0, 0.0),
    ("kinetic k_s 10", 10.0, 0.2, 0.0, 0.0),
    ("kinetic k_s 1e3", 1e3, 0.2, 0.0, 0.0),
    ("nernst R_u", None, 0.2, 200.0, 1e-7),
    ("kinetic R_u", 10.0, 5.0, 200.0, 1e-7),
]


@pytest.mark.slow
@pytest.mark.parametrize("label, ks, tau, Ru, Cdl", CC_CASES, ids=[c[0] for c in CC_CASES])
def test_film_chronocoulometry_meets_g8(label, ks, tau, Ru, Cdl, monkeypatch):
    """Chronocoulometry by refinement on [1 ms, 1 s]: each charge sample within 5e-5 of the
    reference's, and the CA current within 1e-5 of its largest value (the double layer's
    charge included behind R_u: the observed total)."""
    model = _model(ks, tau, Ru)
    _, q, ref = _richardson_error(model, _ca(), Cdl, monkeypatch, T_CC, charge=True)
    assert np.max(np.abs(q / ref - 1)) < G8_TOL
    _, i, iref = _richardson_error(model, _ca("current"), Cdl, monkeypatch, T_CC)
    assert np.max(np.abs(i - iref)) < CA_TOL_I * np.max(np.abs(iref))


# ------------------------------------------------------------------ regressions
def test_feedback_k_is_judged_on_the_grid_that_runs():
    """K_film reads g0, which the first-output grid raises: a Nernstian film behind 1 kΩ
    at C_dl 0 (τ 0.2 s, first output 1 ms) is K 23 on the one grid but 333 on the grid
    that runs (a hold once refused it there; un-held, with the hold switch gone, it runs:
    test_film_kfield.py)."""
    model = _model(tau=0.2, Ru=1000.0)
    step = pg.from_waveform(_ca())
    assert films.feedback_K(films.FilmLawBlock(model, AREA, step)) < 300.0
    run = films.FilmLawBlock(model, AREA, step, t_grid=1e-3)
    assert films.feedback_K(run) > 300.0
    assert surface.programme_refusal(model, None, AREA, 0.0, _ca(), T_CC) is None


def test_one_step_staircase_is_a_staircase():
    """An LSV of one 0.2 V step is holds with one jump, like a CA, but takes the
    staircase rule (×2), whatever its output times."""
    lsv = replace(Waveform("LSV", -0.1, 0.1, 0.1),
                  acquisition=Acquisition("staircase", "sampled", step_V=0.2))  # fmt: skip
    prog = pg.compile_waveform(lsv)[0]
    assert films.is_step(prog)
    assert films.grid_for(lsv) == (films.PROGRAMME_STAIRCASE_REFINE, None)
    assert films.grid_for(_ca(), T_CC) == (1.0, 1e-3)
    assert films.grid_for(prog, np.array([0.0, 0.5, 2.0])) == (1.0, 0.5)  # bare: structure


def test_a_first_output_too_short_for_the_grid_is_an_error():
    """An output 1e-310 s after the step overflowed τ/t to inf and film_grid never
    ended; now a clear error."""
    with pytest.raises(ValueError, match="too short"):
        surface.simulate(_model(), AREA, _ca(), t_eval=np.array([0.0, 1e-310, 1e-3]))
    with pytest.raises(ValueError, match="no film grid"):
        films.film_grid(1.0, refine=0.0)
    with pytest.raises(ValueError, match="no film grid"):  # h0 underflows to 0
        films.film_grid(1e308, refine=1e308)


def test_films_simulate_takes_the_rule_on_a_programme(monkeypatch):
    """films.simulate on a CA programme builds the first-output grid (it once built the
    one grid); a ramp keeps (1, None)."""
    seen = []
    real = films.make_film_block

    def spy(*a, **k):
        seen.append((k.get("refine"), k.get("t_grid")))
        return real(*a, **k)

    monkeypatch.setattr(films, "make_film_block", spy)
    films.simulate(_model(), AREA, pg.from_waveform(_ca()), t_eval=T_CC)
    films.simulate(_model(), AREA, Waveform("CV", -0.1, 0.1, 0.1))
    assert seen == [(1.0, 1e-3), (1.0, None)]


def test_a_step_behind_ru_sampled_too_early_is_refused():
    """Behind R_u a first output earlier than FILM_STEP_MIN_FIRST of the step's duration
    is refused, naming the bound to sample from (10 µs after a 1 s step: 392 s at C_dl 1e-7 F,
    past 10 min at C_dl 0, measured); the default output (1 ms) and R_u = 0 run."""
    early = np.concatenate([[1e-5], T_CC])
    model = _model(ks=10.0, Ru=200.0)
    why = surface.programme_refusal(model, None, AREA, 1e-7, _ca(), early)
    assert why is not None and "1e-05 s after its step is refused" in why
    assert "start sampling at 0.0001 s or later" in why and "until M5" not in why
    with pytest.raises(ValueError, match=r"sampled 1e-05 s after its step.*start sampling at"):
        surface.simulate(model, AREA, _ca(), t_eval=early, Cdl_F=1e-7)
    assert surface.programme_refusal(model, None, AREA, 1e-7, _ca()) is None
    assert surface.programme_refusal(model, None, AREA, 1e-7, _ca(), T_CC) is None
    assert surface.programme_refusal(_model(ks=10.0), None, AREA, 0.0, _ca(), early) is None
    # the app's per-model check (no waveform) cannot judge it, and passes
    assert surface.programme_refusal(model) is None


@pytest.mark.parametrize("duration", [0.1, 1.0, 10.0])
@pytest.mark.parametrize("Cdl", [0.0, 1e-7])
def test_early_sample_bound_holds_over_durations(duration, Cdl):
    """Measured on the native core: behind 200 Ω a first output 1e-5 of the step's duration
    ran 25-271 s at C_dl 1e-7 F and 755 s to past 15 min at C_dl 0 (τ 0.02-0.2 s, steps of
    0.1-10 s), at 1e-4 of it 3-80 s: the bound stays FILM_STEP_MIN_FIRST = 1e-4 of the
    duration (not an absolute time), refused below it."""
    assert surface.FILM_STEP_MIN_FIRST == 1e-4
    model = _model(ks=10.0, Ru=200.0)
    wave = Waveform("CA", E_start=-0.4, E_step=0.4, duration_s=duration, observation="charge")
    t = np.geomspace(1e-3, 1.0, 13) * duration
    bound = 1e-4 * duration
    at_bound = np.concatenate([[bound], t])
    for t1 in (1e-5 * duration, np.nextafter(bound, 0.0)):  # well below, and just below
        why = surface.programme_refusal(model, None, AREA, Cdl, wave, np.concatenate([[t1], t]))
        assert why is not None and "until M5" not in why
        assert f"start sampling at {bound:.3g} s or later" in why
    assert surface.programme_refusal(model, None, AREA, Cdl, wave, at_bound) is None
