"""D(θ) films on staircases, CA and chronocoulometry.

A routed D(θ) film runs programmes as the r = 1 films do: transport_films'
absolute block on films.programme_grid's grid (a staircase refined ×2, a step's δ from its
first output time), on a staircase at surface.PROGRAMME_HELD_RTOL at every R_u (at
the core's rtol the absolute θ ~ 1 left a kinetic staircase's first sample 1.9e-4 of i_p
off); a step at R_u 0 at the core's rtol (1.5e-11 from 1e-10 on a CA, 14× cheaper).

Validation logic (the gates of test_film_programmes.py; the test names carry the labels
e10 and g8):
a. the run takes the tight rtol and the programme grid (fast);
b. e10 on staircases (slow): the shipped run within 1e-5 of i_p of the Richardson
   reference of the ×2 and ×4 grids (second order);
c. g8 on chronocoulometry (slow): each charge sample on [1 ms, 1 s] within 5e-5 of the
   reference's (Richardson of the ×1 and ×2 grids), the CA current within 1e-5 of its largest value.
r 0.1, 10 and 100 (the grid carries √max(r, 1/r)); the rows are the probe's worst per class
(probed: every row with a reference within its gate, largest e10 1.7e-6 and g8
7.1e-6). The ×4 step grid ran past 10 min under the tight rtol,
hence (1, 2) on steps; a step at R_u 0 now runs at the core's rtol.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from echemlab import films, surface
from echemlab import transport_films as tf
from echemlab.params import Acquisition, Waveform
from echemlab.surface import SurfaceCouple, SurfaceModel

AREA = 1e-6  # m², 1 mm²
GAMMA = 1e-9  # mol cm⁻²
G8_TOL = 5e-5  # chronocoulometry (g8 tests), relative
E10_TOL = 1e-5  # staircase film on one grid (e10 tests), of i_p
CA_TOL_I = 1e-5  # the CA current, of its largest value (test_film_programmes)
T_CC = np.geomspace(1e-3, 1.0, 13)  # chronocoulometry samples, [1 ms, 1 s]


def _stair(sampling="sampled", gamma=1.0):
    """Staircase CV −0.1…0.1 V, 10 mV per 0.1 s (test_film_programmes' programme)."""
    acq = Acquisition("staircase", sampling, step_V=0.01, gamma=gamma)
    return replace(Waveform("CV", -0.1, 0.1, 0.1), acquisition=acq)


def _ca(observation="charge"):
    """A step from −0.4 to +0.4 V around E⁰ = 0, held 1 s."""
    return Waveform("CA", E_start=-0.4, E_step=0.4, duration_s=1.0, observation=observation)


def _model(ks, tau, Ru, r):
    """One-couple D(θ) film, Nernstian (ks None) or Butler–Volmer at k_s (s⁻¹)."""
    cp = SurfaceCouple() if ks is None else SurfaceCouple(ks_s=ks)
    return SurfaceModel(couples=(cp,), Gamma_mol_cm2=GAMMA, tau_film_s=tau, Ru_ohm=Ru,
                        tau_ratio=r)  # fmt: skip


# ------------------------------------------------------------------ a. the run
def test_d_theta_programme_takes_the_tight_rtol_and_the_programme_grid(monkeypatch):
    """At R_u 0 too: PROGRAMME_HELD_RTOL reaches the engine, the block is absolute and its
    grid is programme_grid's (staircase ×2)."""
    from echemlab import engine

    seen = {}
    run, make = engine._run_programme, films.make_film_block

    def spy_run(*a, **k):
        seen["rtol"] = a[5].rtol
        return run(*a, **k)

    def spy_make(*a, **k):
        block = make(*a, **k)
        seen["block"] = block
        return block

    monkeypatch.setattr(engine, "_run_programme", spy_run)
    monkeypatch.setattr(films, "make_film_block", spy_make)
    res = surface.simulate(_model(10.0, 0.257, 0.0, 0.1), AREA, _stair("sampled", 0.25))
    assert seen["rtol"] == surface.PROGRAMME_HELD_RTOL
    assert type(seen["block"]) is tf.TransportFilmBlock
    assert seen["block"].refine == films.PROGRAMME_STAIRCASE_REFINE
    assert f"{surface.PROGRAMME_HELD_RTOL:g}" in res.metadata["programme_path"]
    assert res.metadata["surface_path"] == surface.TRANSPORT_FILM_CORE_PATH_NOTE
    assert surface._programme_tight(_model(None, 0.2, 0.0, 10.0), _stair())
    assert not surface._programme_tight(_model(None, 0.2, 0.0, 1.0), _stair())
    # a step at R_u 0 keeps the core's rtol (CA τ 5 s, r 0.1: 1.5e-11 from 1e-10, 30 s vs
    # 431 s); behind R_u every programme is tight
    assert not surface._programme_tight(_model(None, 0.2, 0.0, 10.0), _ca())
    assert surface._programme_tight(_model(None, 0.2, 200.0, 10.0), _ca())


# ------------------------------------------------------------------ b, c. refinement
def _refined(model, wave, Cdl, t_eval, scale, monkeypatch):
    """(surface.simulate with programme_grid's refine × `scale`, t_grid kept; the cells of
    the block it ran)."""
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
    assert isinstance(make(model, AREA, wave), tf.TransportFilmBlock)
    return res, cells[-1]


def _richardson_error(model, wave, Cdl, monkeypatch, t_eval=None, charge=False, scales=(1, 2, 4)):
    """(shipped run, its values, Richardson reference of the last two grids, second order).
    A step takes (1, 2): its ×4 grid under the tight rtol ran past 10 min (probed)."""
    out = [_refined(model, wave, Cdl, t_eval, s, monkeypatch) for s in scales]
    cells = [c for _, c in out]
    assert all(a < b for a, b in zip(cells, cells[1:])), cells  # refinement reached the grid
    ys = [np.asarray(r.charge if charge else r.current) for r, _ in out]
    return out[0][0], ys[0], ys[-1] + (ys[-1] - ys[-2]) / 3


# (label, k_s s⁻¹ or None, τ s, R_u Ω, C_dl F, r, sampling, γ); w = f·v·τ ≈ 1 (τ 0.257 s)
# at 0.1 V/s. w 25 rows are probe-only: their ×4 reference took ~10 min under tight rtol.
STAIR_CASES = [
    ("kinetic w1 γ0.25 r0.1", 10.0, 0.257, 0.0, 0.0, 0.1, "sampled", 0.25),
    ("nernst w1 γ0.25 r10", None, 0.257, 0.0, 0.0, 10.0, "sampled", 0.25),
    ("nernst w1 averaged r100", None, 0.257, 0.0, 0.0, 100.0, "averaged", 1.0),
    ("nernst w1 R_u γ0.25 r100", None, 0.257, 200.0, 1e-7, 100.0, "sampled", 0.25),
]


@pytest.mark.slow
@pytest.mark.parametrize(
    "label, ks, tau, Ru, Cdl, r, sampling, gamma", STAIR_CASES, ids=[c[0] for c in STAIR_CASES]
)
def test_d_theta_staircase_meets_e10(label, ks, tau, Ru, Cdl, r, sampling, gamma, monkeypatch):
    """e10 on a staircase: the shipped run within 1e-5 of i_p of the reference (b)."""
    model = _model(ks, tau, Ru, r)
    res, y, ref = _richardson_error(model, _stair(sampling, gamma), Cdl, monkeypatch)
    assert res.metadata["surface_path"] == surface.TRANSPORT_FILM_CORE_PATH_NOTE
    assert np.max(np.abs(y - ref)) < E10_TOL * np.max(np.abs(ref))


CC_CASES = [
    ("nernst r10", None, 0.2, 0.0, 0.0, 10.0),
    ("kinetic k_s 10 r0.1", 10.0, 0.2, 0.0, 0.0, 0.1),
    ("nernst τ 5 r100", None, 5.0, 0.0, 0.0, 100.0),
    ("nernst R_u r100", None, 0.2, 200.0, 1e-7, 100.0),
]


@pytest.mark.slow
@pytest.mark.parametrize("label, ks, tau, Ru, Cdl, r", CC_CASES, ids=[c[0] for c in CC_CASES])
def test_d_theta_chronocoulometry_meets_g8(label, ks, tau, Ru, Cdl, r, monkeypatch):
    """g8 by refinement on [1 ms, 1 s] (c)."""
    model = _model(ks, tau, Ru, r)
    _, q, ref = _richardson_error(model, _ca(), Cdl, monkeypatch, T_CC, True, (1, 2))
    assert np.max(np.abs(q / ref - 1)) < G8_TOL
    _, i, iref = _richardson_error(model, _ca("current"), Cdl, monkeypatch, T_CC, False, (1, 2))
    assert np.max(np.abs(i - iref)) < CA_TOL_I * np.max(np.abs(iref))


# The class the rows above leave unverified: a kinetic film of τ 5 s behind R_u at r 0.1 and
# 100, whose ×2 reference under 1e-10 did not finish. The reference runs at 1e-9 (at the
# shipped grid 1e-9 and 1e-8 read the charge within 5e-11 / 8e-12 of 1e-10) on the ×1.5
# grid, Richardson of ×1 and ×1.5 (equal to ×1/×2 and ×1.5/×2 within 1e-8 at r 100,
# observed order 1.99). Measured: r 100 G8 3.3e-6, current 4.9e-6; r 0.1 G8 5.3e-6,
# current 6.9e-6 (probe only: its shipped run took 355-478 s).
REF_RTOL = 1e-9  # the reference's rtol (shipped: surface.PROGRAMME_HELD_RTOL, 1e-10)
REF_SCALE = 1.5  # the reference grid, refine × 1.5


@pytest.mark.slow
def test_d_theta_kinetic_tau5_behind_ru_r100_meets_g8(monkeypatch):
    """g8 for the class left unverified above (k_s 10 s⁻¹, τ 5 s, 200 Ω, C_dl 1e-7 F,
    r 100): charge within 5e-5 per sample on [1 ms, 1 s], current within 1e-5 of its max."""
    model = _model(10.0, 5.0, 200.0, 100.0)
    res, cells = _refined(model, _ca(), 1e-7, T_CC, 1.0, monkeypatch)
    assert res.metadata["surface_path"] == surface.TRANSPORT_FILM_CORE_PATH_NOTE
    with monkeypatch.context() as mp:
        mp.setattr(surface, "PROGRAMME_HELD_RTOL", REF_RTOL)
        ref, ref_cells = _refined(model, _ca(), 1e-7, T_CC, REF_SCALE, monkeypatch)
    assert ref_cells > cells  # refinement reached the grid
    fac = 1.0 / (REF_SCALE**2 - 1)  # second-order Richardson, ratio 1.5
    q0, q1 = np.asarray(res.charge), np.asarray(ref.charge)
    i0, i1 = np.asarray(res.current), np.asarray(ref.current)
    q_ref, i_ref = q1 + (q1 - q0) * fac, i1 + (i1 - i0) * fac
    assert np.max(np.abs(q0 / q_ref - 1)) < G8_TOL
    assert np.max(np.abs(i0 - i_ref)) < CA_TOL_I * np.max(np.abs(i_ref))
