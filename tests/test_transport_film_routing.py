"""D(θ) films routed to the core (surface.ROUTE_TRANSPORT_FILMS_TO_CORE).

Validation logic (the route table and the blocks of test_transport_film_blocks.py):
a. Dispatch per class through surface.simulate: a one-couple D(θ) film within
   1e-6 ≤ r ≤ 1e6 runs transport_films' block in the form `transport_films.form` gives
   (R_u 0 and behind R_u, thin and Nernst included: no held class), never the old
   integrators; a CPE behind R_u is routed too; a ratio beyond 1e±6 (accepted by
   SurfaceModel at R_u 0) stays on the old path (surface._transport_film); the switch off
   puts every D(θ) film back.
b. Routed = the block run directly (films.simulate with the block the router builds):
   identical currents, so the j2/j3 tables of test_transport_film_blocks.py (block against
   the old path on one grid) are the routed results' validation.
c. Programmes: a D(θ) film runs a staircase, a CA and chronocoulometry in absolute form on
   films.programme_grid's grid (gates: test_transport_film_programmes.py); refused by
   name: a ratio beyond the blocks' range, routing off.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from echemlab import films, surface
from echemlab import transport_films as tf
from echemlab.params import Waveform
from echemlab.surface import FARADAY, GAS_CONSTANT, SurfaceCouple, SurfaceModel

AREA = 1e-6  # m², 1 mm²
GAMMA = 1e-9  # mol cm⁻²
V = 0.1
f = FARADAY / (GAS_CONSTANT * 298.15)
CV = Waveform("CV", -0.3, 0.3, V)
CA = Waveform("CA", E_start=-0.3, E_step=0.3, duration_s=1.0)
OLD = ("_transport_film", "_ohmic_transport_film")


def _film(kts, w, r, Ru=0.0):
    """One-couple D(θ) film at w = f·v·τ(½), ratio r, k_s·t_scale = kts ('nernst')."""
    ks = math.inf if kts == "nernst" else kts * f * V
    return SurfaceModel(couples=(SurfaceCouple(ks_s=ks),), Gamma_mol_cm2=GAMMA,
                        tau_film_s=w / (f * V), tau_ratio=r, Ru_ohm=Ru)  # fmt: skip


# ------------------------------------------------------------------ a. dispatch
ROWS = [
    # (kts, w, r, R_u, C_dl, cpe, routed, form)
    ("nernst", 1.0, 10.0, 0.0, 0.0, None, True, "dev"),
    (1e4, 1e-2, 0.01, 0.0, 0.0, None, True, "dev"),
    (1e-2, 1.0, 10.0, 0.0, 0.0, None, True, "abs"),  # slow face: absolute
    ("nernst", 1e-2, 0.01, 200.0, 1e-9, None, True, "dev"),  # thin Nernst behind R_u
    ("nernst", 1.0, 100.0, 200.0, 0.0, None, True, "dev"),  # C_dl 0: not held
    (1e2, 1.0, 0.1, 200.0, 0.0, (1e-7, 0.8), True, "dev"),  # CPE behind R_u: routed too
    ("nernst", 1.0, 1e7, 0.0, 0.0, None, False, None),  # beyond 1e6: the old path
    ("nernst", 1.0, 1e-7, 0.0, 0.0, None, False, None),
]


@pytest.mark.parametrize("kts, w, r, Ru, Cdl, cpe, routed, form", ROWS)
def test_dispatch_per_class(kts, w, r, Ru, Cdl, cpe, routed, form, monkeypatch):
    """Each class runs where the route table says; a routed run never reaches the old paths
    (_transport_film, _ohmic_transport_film), an old-path one never reaches films.simulate;
    no D(θ) class is held (films.held_class went with the single-τ old paths)."""
    model = _film(kts, w, r, Ru)
    assert surface._film_on_core(model, cpe, AREA, CV, Cdl) is routed
    if routed:
        for name in OLD:
            monkeypatch.setattr(surface, name, lambda *a, **k: pytest.fail("old path"))
    else:
        monkeypatch.setattr(films, "simulate", lambda *a, **k: pytest.fail("routed"))
    res = surface.simulate(model, AREA, CV, Cdl_F=0.0 if cpe else Cdl, cpe=cpe,
                           points_per_volt=200)  # fmt: skip
    assert np.all(np.isfinite(res.current))
    if routed:
        assert res.metadata["surface_path"] == surface.TRANSPORT_FILM_CORE_PATH_NOTE
        assert res.metadata["film_form"] == tf.FORM_NOTE[form]
    else:
        assert "surface_path" not in res.metadata


def test_switch_off_puts_every_d_theta_film_back(monkeypatch):
    """ROUTE_TRANSPORT_FILMS_TO_CORE False: _transport_film at R_u 0 and _ohmic_transport_film
    behind R_u, through surface.simulate; r = 1 films stay routed with the D(θ) switch off
    (ROUTE_FILMS_TO_CORE went with the single-τ old paths)."""
    model = _film("nernst", 1.0, 10.0)
    for name in ("ROUTE_TRANSPORT_FILMS_TO_CORE",):
        for Ru, old in ((0.0, "_transport_film"), (200.0, "_ohmic_transport_film")):
            calls = []
            real = getattr(surface, old)
            with monkeypatch.context() as mp:
                mp.setattr(surface, name, False)
                spy = lambda *a, real=real, **k: calls.append(1) or real(*a, **k)  # noqa: E731
                mp.setattr(surface, old, spy)
                mp.setattr(tf.TransportFilmBlock, "__init__",
                           lambda *a, **k: pytest.fail("routed"))  # fmt: skip
                m = replace(model, Ru_ohm=Ru)
                assert not surface._film_on_core(m, None, AREA, CV, 1e-9)
                res = surface.simulate(m, AREA, CV, Cdl_F=1e-9, points_per_volt=100)
            assert calls and "surface_path" not in res.metadata, (name, Ru)
    monkeypatch.setattr(surface, "ROUTE_TRANSPORT_FILMS_TO_CORE", False)
    assert surface._film_on_core(replace(model, tau_ratio=1.0), None, AREA, CV, 0.0)


def test_switch_ships_on():
    """The switch ships on (source text, so a test that flips it cannot hide it)."""
    import inspect
    import re

    src = inspect.getsource(surface)
    assert re.search(r"^ROUTE_TRANSPORT_FILMS_TO_CORE = True$", src, re.M)


def test_other_transport_law_is_not_routed(monkeypatch):
    """The blocks carry the exponential law: another surface.TRANSPORT_LAW keeps the old paths."""
    monkeypatch.setattr(surface, "TRANSPORT_LAW", "other")
    assert not surface._film_core_eligible(_film("nernst", 1.0, 10.0), None)


# ------------------------------------------------------------------ b. routed = block
@pytest.mark.parametrize(
    "kts, w, r, Ru, Cdl",
    [("nernst", 1.0, 10.0, 0.0, 0.0), (1e2, 1e-2, 0.01, 200.0, 1e-9), (1e-2, 1.0, 10.0, 0.0, 0.0),
     ("nernst", 1.0, 10.0, 0.0, 1e-7)],
)  # fmt: skip
def test_routed_run_is_the_block_run(kts, w, r, Ru, Cdl):
    """surface.simulate's routed current is films.simulate with
    make_transport_film_block's block, to round-off (+ C_dl's column at R_u 0)."""
    model = _film(kts, w, r, Ru)
    t = np.linspace(0.0, surface.duration(CV), 241)
    got = surface.simulate(model, AREA, CV, t_eval=t, Cdl_F=Cdl)
    blk = tf.make_transport_film_block(model, AREA, CV, Cdl)
    ref = films.simulate(model, AREA, CV, t_eval=t, Cdl_F=Cdl if Ru else 0.0, block=blk)
    if Ru == 0:  # surface adds C_dl·dE/dt to the core's faradaic current at R_u 0
        ref.current = ref.current + Cdl * surface._sweep_rate(CV, t)
    np.testing.assert_allclose(got.current, ref.current, rtol=0,
                               atol=1e-12 * np.max(np.abs(ref.current)))  # fmt: skip
    assert ref.metadata["film_form"] == got.metadata["film_form"]
    assert ref.metadata["path"] == tf.CORE_PATH


def test_make_film_block_dispatches_and_films_simulate_names_the_block():
    """films.make_film_block gives transport_films' block for r ≠ 1 (with the programme
    grid's refine and t_grid), films.form_note names it; transport_films.simulate is
    films.simulate and refuses r = 1."""
    model = _film("nernst", 1.0, 10.0)
    blk = films.make_film_block(model, AREA, CA, refine=2.0, t_grid=1e-3)
    assert type(blk) is tf.TransportFilmBlock
    assert blk.refine == 2.0 and blk.w_grid > blk.w_max
    assert films.form_note(blk) == (tf.FORM_NOTE["abs"], tf.CORE_PATH)
    dev = films.make_film_block(model, AREA, CV)
    assert films.form_note(dev) == (tf.FORM_NOTE["dev"], tf.CORE_PATH)
    plain = films.make_film_block(replace(model, tau_ratio=1.0), AREA, CV)
    assert films.form_note(plain)[1] == films.CORE_PATH
    with pytest.raises(ValueError, match="tau_ratio ≠ 1"):
        tf.simulate(replace(model, tau_ratio=1.0), AREA, CV)


def test_t_grid_sizes_the_grid_not_the_class():
    """t_grid shorter than t_scale refines δ (w_grid), w_max stays t_scale's; a t_grid too
    short for τ is an error (as films.FilmLawBlock)."""
    model = _film("nernst", 1.0, 10.0)
    a = tf.TransportFilmBlock(model, AREA, CA)
    b = tf.TransportFilmBlock(model, AREA, CA, t_grid=1e-3)
    assert b.w_max == a.w_max and b.w_grid == pytest.approx(a.w_grid * a.t_scale / 1e-3)
    assert b.cells > a.cells and b.h[0] < a.h[0]
    for bad in (1e-310, 0.0, math.nan):
        with pytest.raises(ValueError, match="time scale"):
            tf.TransportFilmBlock(model, AREA, CA, t_grid=bad)


# ------------------------------------------------------------------ c. programmes
def test_d_theta_film_runs_a_ca_on_the_programme_grid(monkeypatch):
    """A routed D(θ) film runs a CA in absolute form on films.grid_for's grid (its t_grid
    from the first output time)."""
    seen = []
    make = films.make_film_block

    def spy(*a, **k):
        seen.append(k)
        return make(*a, **k)

    monkeypatch.setattr(films, "make_film_block", spy)
    res = surface.simulate(_film(1e2, 1.0, 10.0), AREA, CA)
    assert res.metadata["surface_path"] == surface.TRANSPORT_FILM_CORE_PATH_NOTE
    assert res.metadata["film_form"] == tf.FORM_NOTE["abs"]
    assert seen and seen[-1]["t_grid"] == pytest.approx(films.grid_for(CA)[1])
    assert np.all(np.isfinite(res.current))


def test_programme_refusals_of_a_d_theta_film(monkeypatch):
    """Refused by name: a ratio beyond the blocks' range (the old path reads ramps only),
    routing off; a routed one passes; the early-sample rule behind R_u still applies."""
    far = _film("nernst", 1.0, 1e7)
    msg = surface.programme_refusal(far, None, AREA, 0.0, CA)
    assert "1e+07" in msg and "D(θ) film blocks' range" in msg
    with pytest.raises(ValueError, match=r"CA of this film: .*range"):
        surface.simulate(far, AREA, CA)
    model = _film("nernst", 1.0, 10.0, Ru=200.0)
    assert surface.programme_refusal(model, None, AREA, 0.0, CA) is None
    early = np.geomspace(1e-6, 1.0, 50)
    assert "first sampled" in surface.programme_refusal(model, None, AREA, 0.0, CA, early)
    monkeypatch.setattr(surface, "ROUTE_TRANSPORT_FILMS_TO_CORE", False)
    assert "D(θ) film routing off" in surface.programme_refusal(model)


# ------------------------------------------------------------------ Regressions
def test_films_simulate_runs_a_d_theta_programme_at_the_tight_rtol(monkeypatch):
    """films.simulate (and transport_films.simulate) on a staircase take
    surface.PROGRAMME_HELD_RTOL for a D(θ) film, as surface.simulate does; a sweep, and a
    step at R_u 0, keep the core's rtol (a CA: 1.5e-11 apart, 14× cheaper)."""
    from echemlab import programme as pg
    from echemlab import solution

    seen = []
    real = solution.simulate

    def spy(*a, **k):
        seen.append(k["numerics"].rtol)
        return real(*a, **k)

    monkeypatch.setattr(solution, "simulate", spy)
    model = _film(1e2, 1.0, 10.0)
    stair = pg.Programme(legs=((0.0, 0.1, -0.05, 0.0), (0.1, 0.2, 0.0, 0.0),
                               (0.2, 0.3, 0.05, 0.0)), E_start=-0.05)  # fmt: skip
    tf.simulate(model, AREA, stair)
    tf.simulate(model, AREA, CA)
    tf.simulate(model, AREA, CV)
    core = films.Numerics().rtol
    assert seen == [surface.PROGRAMME_HELD_RTOL, core, core]


def test_refusal_names_another_transport_law(monkeypatch):
    """A D(θ) film under another law is refused naming the law, not a ratio range."""
    monkeypatch.setattr(surface, "TRANSPORT_LAW", "other")
    msg = surface.programme_refusal(_film("nernst", 1.0, 0.1), None, AREA, 0.0, CA)
    assert "'other'" in msg and "range" not in msg
