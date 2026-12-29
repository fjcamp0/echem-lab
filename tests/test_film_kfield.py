"""echem-lab 2.0: one field per couple for r = 1 film blocks, the C_dl-aware form rule, and
the thin and feedback classes routed to the core.

Validation logic:
a. The frozen interface (solution.check_block) of KFilmLawBlock and KDeviationFilmBlock,
   Nernst and Butler–Volmer faces (k_s·t_scale 1e2 and 1e6), k = 1, 2, 3 couples, planar
   and sphere: Jacobian = central differences, nothing outside the pattern, the electrons
   identity, current() = evaluate.
b. Exact elimination, closed form: x_of rebuilds k + 1 states with Σ_j x_ij = 1 to
   roundoff, and the k-field block's face flux and current equal the two-field block's at
   the rebuilt state (the reduction G[S,0] + (G[S,S] − G[S,0]·1ᵀ)·y0 is G·x0 on rows S).
c. The form rule (films.form with Cdl_F) and make_film_block's classes, with
   K_FIELD_FILMS on (shipped) and off (two-field, the earlier rule).
d. The un-hold: the thin and feedback classes, once held (the hold switch is gone):
   surface.simulate routes them, programmes of those classes are no longer refused, and a
   step behind R_u sampled early still is (FILM_STEP_MIN_FIRST).
e. The behind-R_u gate (J3_BOUND, 1e-5 of i_p) for the un-held ramp classes, through
   surface.simulate, against the old path on the same grid at OHMIC_FILM_RTOL 1e-11: thin
   Nernst behind 200 Ω at C_dl 1e-9 (deviation) and C_dl 0 (absolute), k 1 and 2; the
   feedback row (w 1, 2e4 Ω, C_dl 0). Measured ≤ 2.0e-6.
f. Programmes of the un-held classes (slow): a thin staircase (w 1e-2 behind 200 Ω) and
   a feedback staircase (w 0.1, 2e4 Ω, C_dl 0), averaged, the shipped run (surface's
   PROGRAMME_HELD_RTOL 1e-10 behind R_u) against the same run at 1e-8 (the solver part of
   the error; the grid's is test_film_programmes').
"""

from __future__ import annotations

import math

import _retired_fixtures as rf
import numpy as np
import pytest

from echemlab import films, solution, surface
from echemlab.params import Acquisition, Waveform
from echemlab.surface import FARADAY, GAS_CONSTANT, SurfaceCouple, SurfaceModel

AREA = 1e-6  # m², 1 mm²
GAMMA = 1e-9  # mol cm⁻²
V = 0.1
f = FARADAY / (GAS_CONSTANT * 298.15)
CV = Waveform("CV", E_start=-0.4, E_vertex=0.4, scan_rate_V_s=V)
J3_BOUND = 1e-5


def _film(kts, w, k=1, Ru=0.0):
    """A film of k couples 0.1 V apart at w = f·v·τ, k_s·t_scale = kts ('nernst')."""
    tau = w / (f * V)
    ks = math.inf if kts == "nernst" else kts * f * V
    cs = tuple(SurfaceCouple(ks_s=ks, alpha=0.5, n=1, E0=0.1 * j - 0.05 * (k - 1))
               for j in range(k))  # fmt: skip
    return SurfaceModel(couples=cs, Gamma_mol_cm2=GAMMA, tau_film_s=tau, Ru_ohm=Ru)


def _perturbed(blk):
    """A non-equilibrium state of blk (check_block's probe)."""
    z = blk.initial(-0.1, None)
    rng = np.random.default_rng(3)
    n = blk.n_film
    dev = isinstance(blk, films.DeviationFilmBlock)
    z[:n] += 1e-3 * rng.standard_normal(n) * (1 if dev else 0.1)
    if dev:
        z[-1] = 0.01
    return z


# ------------------------------------------------------------------ a. contract
@pytest.mark.parametrize("geom", [None, "sphere"])
@pytest.mark.parametrize("k", [1, 2, 3])
@pytest.mark.parametrize("face", [("nernst", 1.0), (1e2, 0.1), (1e6, 1e-3)])
@pytest.mark.parametrize("cls", [films.KFilmLawBlock, films.KDeviationFilmBlock])
def test_k_field_blocks_meet_the_frozen_interface(cls, face, k, geom):
    """check_block at three potentials, at test_film_blocks' gates (worst
    jacobian 2.4e-9, identity 6.4e-10, current 8.6e-16)."""
    g = films.FilmGeometry("sphere", 0.3) if geom else None
    blk = cls(_film(*face, k=k), AREA, CV, g)
    assert blk.n_film == k * blk.cells and blk.size == blk.n_film + (cls is not films.KFilmLawBlock)
    z = _perturbed(blk)
    for E in (-0.05, 0.02, 1.9):
        err = solution.check_block(blk, 0.3, E, np.zeros(0), z)
        assert err["jacobian"] < 1e-5, err
        assert err["outside"] < 1e-8, err
        assert err["identity"] < 1e-8, err
        assert err["current"] < 1e-10, err


# ------------------------------------------------------------------ b. exact elimination
@pytest.mark.parametrize("face", ["nernst", 1e2])
@pytest.mark.parametrize("k", [1, 3])
def test_k_fields_are_the_two_field_block_at_the_rebuilt_state(face, k):
    """x_of sums to 1 per cell; the k-field dynamics (evaluate's dz: diffusion and the face
    flux per state, and ė), current, ∂i/∂E, charge forms and electrons equal the two-field
    block's rows of states 1..k at x = x_of(z) (abs) and at u = x − p(e_r) (dev)."""
    model = _film(face, 0.1, k=k)
    for kcls, cls in ((films.KFilmLawBlock, films.FilmLawBlock),
                      (films.KDeviationFilmBlock, films.DeviationFilmBlock)):  # fmt: skip
        kb, b = kcls(model, AREA, CV), cls(model, AREA, CV)
        z = _perturbed(kb)
        x = kb.x_of(z)
        X = x.reshape(kb.n_st, kb.cells)
        assert np.max(np.abs(X.sum(0) - 1.0)) < 1e-14
        if cls is films.FilmLawBlock:
            z2 = x
        else:
            z2 = np.concatenate([x - b.p(float(z[-1]))[0][b.fld], z[-1:]])
        for E in (-0.05, 0.08):
            dz1 = solution.dense_terms(kb, 0.2, E, np.zeros(0), z).dz
            dz2 = solution.dense_terms(b, 0.2, E, np.zeros(0), z2).dz
            scale = np.max(np.abs(dz2))
            assert np.max(np.abs(dz1[: kb.n_film] - dz2[kb.cells : b.n_film])) < 1e-12 * scale
            assert np.array_equal(dz1[kb.n_film :], dz2[b.n_film :])  # ė (dev) or nothing
            i1, d1 = kb.current(0.2, E, None, z)
            i2, d2 = b.current(0.2, E, None, z2)
            assert abs(i1 - i2) <= 1e-12 * max(abs(i2), 1e-30) + 1e-20
            assert abs(d1 - d2) <= 1e-10 * max(abs(d2), 1e-30) + 1e-20
        assert np.allclose(kb.charge_forms(z[:, None]), b.charge_forms(z2[:, None]), atol=1e-13)
        assert np.allclose(kb.electrons(z), b.electrons(z2), rtol=1e-13, atol=0)
        c = kb.content(z)
        assert c["S0[0]"] == pytest.approx(X[0, 0]) and f"S{k}[{kb.cells - 1}]" in c


# ------------------------------------------------------------------ c. the form rule
FORMS = [
    # (kts, w, Ru, Cdl, form, two-field form)
    ("nernst", 1e-2, 0.0, 0.0, "dev", "dev"),  # R_u 0: deviation
    ("nernst", 1e-2, 200.0, 0.0, "abs", "abs"),  # Nernst behind R_u, C_dl 0: absolute
    ("nernst", 1e-2, 200.0, 1e-9, "dev", "abs"),  # C_dl > 0: deviation
    ("nernst", 1.0, 2000.0, 1e-9, "dev", "abs"),
    (1e4, 1e-2, 200.0, 0.0, "dev", "dev"),  # kinetic behind R_u
    (0.01, 1.0, 200.0, 1e-9, "abs", "abs"),  # slow face (< DEVIATION_MIN_KT): the slow interface
]


@pytest.mark.parametrize("kts, w, Ru, Cdl, form, form2", FORMS)
def test_form_rule_reads_cdl_with_k_fields(kts, w, Ru, Cdl, form, form2, monkeypatch):
    """films.form(model, wave, Cdl_F) and make_film_block's class; K_FIELD_FILMS off gives
    the two-field classes and the earlier rule (C_dl ignored). A programme is absolute."""
    model = _film(kts, w, Ru=Ru)
    assert films.form(model, CV, Cdl) == form
    blk = films.make_film_block(model, AREA, CV, Cdl)
    assert type(blk) is (films.KDeviationFilmBlock if form == "dev" else films.KFilmLawBlock)
    assert films.form_note(blk)[0] == films.FORM_NOTE["k" + form]
    from echemlab.programme import Programme

    hold = Programme(legs=((0.0, 2.0, -0.4, 0.2), (2.0, 3.0, 0.0, 0.0)), E_start=-0.4)
    assert films.form(model, hold, Cdl) == "abs"
    assert type(films.make_film_block(model, AREA, hold, Cdl)) is films.KFilmLawBlock
    monkeypatch.setattr(films, "K_FIELD_FILMS", False)
    assert films.form(model, CV, Cdl) == form2
    blk = films.make_film_block(model, AREA, CV, Cdl)
    assert type(blk) is (films.DeviationFilmBlock if form2 == "dev" else films.FilmLawBlock)
    assert films.form_note(blk)[0] == films.FORM_NOTE[form2]


# ------------------------------------------------------------------ d. the un-hold
THIN = _film("nernst", 1e-2, Ru=200.0)
FEEDBACK = _film("nernst", 1.0, Ru=2e4)


def _stair(lo=-0.1, hi=0.1, step=0.01):
    """An averaged staircase CV at 0.1 V/s."""
    acq = Acquisition("staircase", "averaged", step_V=step)
    from dataclasses import replace

    return replace(Waveform("CV", lo, hi, V), acquisition=acq)


def test_held_classes_are_unheld():
    """Thin and feedback (ramps and staircases): surface routes them and programme_refusal
    lets them through (un-held; the switch that restored the holds is gone)."""
    assert not hasattr(films, "HOLD_FILM_CLASSES") and not hasattr(films, "held_class")
    for model, cdl in ((THIN, 1e-9), (THIN, 0.0), (FEEDBACK, 0.0)):
        assert surface._film_on_core(model, None, AREA, CV, cdl)
        assert surface.programme_refusal(model, None, AREA, cdl, _stair()) is None


def test_a_step_behind_ru_sampled_early_stays_refused():
    """The early-step class stays refused, whatever the hold switch."""
    model = _film(10.0 / (f * V), 0.2 * f * V, Ru=200.0)
    ca = Waveform("CA", E_start=-0.4, E_step=0.4, duration_s=1.0)
    early = np.concatenate([[1e-5], np.geomspace(1e-3, 1.0, 13)])
    why = surface.programme_refusal(model, None, AREA, 1e-7, ca, early)
    assert why is not None and "after its step is refused" in why and "until M5" not in why


def test_feedback_ca_on_its_run_grid_now_runs():
    """The feedback CA (Nernst, τ 0.2 s, 1 kΩ, C_dl 0, first output 1 ms: K_film 333
    on the grid that runs) was once refused; un-held, it runs and its charge ends at the film's
    full conversion FAΓ·Δx (within 1e-3: the step is −0.4 → +0.4 V around E⁰ = 0)."""
    model = _film("nernst", 0.2 * f * V, Ru=1000.0)
    ca = Waveform("CA", E_start=-0.4, E_step=0.4, duration_s=1.0, observation="charge")
    t = np.geomspace(1e-3, 1.0, 13)
    assert surface.programme_refusal(model, None, AREA, 0.0, ca, t) is None
    q = np.asarray(surface.simulate(model, AREA, ca, t_eval=t).charge)
    full = FARADAY * AREA * GAMMA * 1e4
    assert abs(q[-1] / full - 1.0) < 1e-3


# ---------------------------------------------- e. the behind-R_u gate, un-held ramps


J3_UNHELD = [
    # (w, Ru, Cdl, k, form); the quick rows take ~2 s, the slow ones 6-12 s
    pytest.param(1e-2, 200.0, 1e-9, 1, "kdev", id="thin-cdl1e-9-k1"),
    pytest.param(1e-2, 200.0, 1e-9, 2, "kdev", id="thin-cdl1e-9-k2"),
    pytest.param(1e-2, 200.0, 0.0, 1, "kabs", id="thin-cdl0-k1", marks=pytest.mark.slow),
    pytest.param(1.0, 2e4, 0.0, 1, "kabs", id="feedback-2e4-cdl0", marks=pytest.mark.slow),
    pytest.param(1e-2, 200.0, 0.0, 2, "kabs", id="thin-cdl0-k2", marks=pytest.mark.slow),
    pytest.param(1e-3, 200.0, 1e-9, 1, "kdev", id="w1e-3-cdl1e-9-k1", marks=pytest.mark.slow),
    pytest.param(1e-3, 2000.0, 0.0, 1, "kabs", id="w1e-3-2000-cdl0-k1", marks=pytest.mark.slow),
    pytest.param(1e-3, 200.0, 0.0, 2, "kabs", id="w1e-3-cdl0-k2", marks=pytest.mark.slow),
]


@pytest.mark.parametrize("w, Ru, Cdl, k, form", J3_UNHELD)
def test_j3_unheld_nernst_behind_ru(w, Ru, Cdl, k, form):
    """The behind-R_u gate: surface.simulate routes the row to the core in the form the rule
    gives, and the block lands within 1e-5 of i_p of the old path on the same grid (measured
    ≤ 2.0e-6). The old path is frozen (tests/_retired_fixtures.py: films.film_grid refined
    4×, OHMIC_FILM_RTOL 1e-11), the block run on that grid."""
    model = _film("nernst", w, k=k, Ru=Ru)
    assert surface._film_on_core(model, None, AREA, CV, Cdl)
    name = rf.kfield_name(w, Ru, Cdl, k)
    assert rf.CASES[name].model == model and rf.CASES[name].Cdl_F == Cdl
    t = rf.read(name)[1]["time_s"].to_numpy()
    blk = films.make_film_block(model, AREA, CV, Cdl, refine=rf.REFINE)
    got = films.simulate(model, AREA, CV, t_eval=t, Cdl_F=Cdl, block=blk)
    assert got.metadata["film_form"] == films.FORM_NOTE[form]
    assert rf.compare(name, got.current, J3_BOUND) < J3_BOUND


# ------------------------------------------------------------------ f. programmes
PROGS = [
    # thin staircase (w 1e-2 behind 200 Ω) at C_dl 0 and 1e-7; feedback (w 0.1, 2e4 Ω)
    pytest.param(1e-2, 200.0, 0.0, id="thin-cdl0"),
    pytest.param(1e-2, 200.0, 1e-7, id="thin-cdl1e-7"),
    pytest.param(0.1, 2e4, 0.0, id="feedback"),
]


@pytest.mark.slow
@pytest.mark.parametrize("w, Ru, Cdl", PROGS)
def test_unheld_staircases_run_and_converge_in_rtol(w, Ru, Cdl, monkeypatch):
    """An averaged staircase of an un-held class runs (surface.simulate at
    PROGRAMME_HELD_RTOL 1e-10 behind R_u, k-field absolute block) and the same run at
    1e-8 lands within 1e-6 of i_p of it (the solver part of the error; measured
    ≤ 7.3e-8. The trap: a sampled fast film's end-of-step current is at the roundoff
    floor, so the staircase is averaged and the bound is on i_p)."""
    from echemlab import engine

    model = _film("nernst", w, Ru=Ru)
    wave = _stair()
    seen = []
    real = engine._run_programme

    def spy(spec, el, wv, t_eval, cdl, numerics, boundary=None, cpe=None, **cell):
        """Record the rtol and output times the engine receives (cell: an R_u law, R_p)."""
        seen.append((numerics.rtol, None if t_eval is None else np.asarray(t_eval)))
        return real(spec, el, wv, t_eval, cdl, numerics, boundary=boundary, cpe=cpe, **cell)

    monkeypatch.setattr(engine, "_run_programme", spy)
    res = surface.simulate(model, AREA, wave, Cdl_F=Cdl)
    assert res.metadata["surface_path"] == surface.FILM_CORE_PATH_NOTE
    assert res.metadata["film_form"] == films.FORM_NOTE["kabs"]
    monkeypatch.setattr(surface, "PROGRAMME_HELD_RTOL", 1e-8)
    loose = surface.simulate(model, AREA, wave, Cdl_F=Cdl, t_eval=res.time)
    assert [s[0] for s in seen] == [1e-10, 1e-8]
    np.testing.assert_array_equal(loose.time, res.time)
    i_p = FARADAY * AREA * GAMMA * 1e4 * f * V / 4
    assert np.max(np.abs(res.current - loose.current)) < 1e-6 * i_p
