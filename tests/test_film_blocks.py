"""echem-lab 2.0: finite films as blocks of the native core, routing off.

Validation logic: the film laws as blocks of the native core. Checked here:

a. the one film grid (films.film_grid): mirrored, monotone to the middle, every
   neighbour ratio ≤ FILM_GROWTH (closing cell included), h0 and the cap as the rule says;
b. the frozen interface (solution.check_block) of both forms, Nernst and kinetic faces,
   planar and radial: Jacobian = central differences, the electrons identity;
c. the film on one grid: the block on the one grid against a Richardson reference of the
   old path on the same rule refined 2× and 4×, ≤ 1e-5 of i_p (the grid is converged, not
   only shared);
d. the R_u = 0 gate (J2_BOUND, 3e-6) and the behind-R_u gate (J3_BOUND, 1e-5) for fast
   film couples, k_s·t_scale 1…1e6 and the Nernst face, against the old film paths on the
   same grid at tight rtol (FILM_RTOL 1e-10, OHMIC_FILM_RTOL 1e-11), each row in the form
   films.form picks. The old paths are frozen fixtures (tests/_retired_fixtures.py:
   films.film_grid refined 4×, own error refine 2 vs 4): both gates run the block on that
   grid, and the one-grid check's Richardson reference is the fixture minus a third of its
   own error column;
e. the slow-interface trap: at a slow interface (κ 1e-4, w 25, k_s 1.6e-5 s⁻¹) the averaged
   current on 0.25 mV bins is smooth (≤ 5e-5 of i_p) and equals its own sampled current within that;
f. the thin-film limit is the layer (w 1e-4, kinetic and Nernst);
g. charge per interval (independent of the averaging): each averaged current × its
   interval is the Simpson charge of the block's own sampled flux on a refined bin grid;
h. the class table (films.form) and the routing: every film with one transport
   coefficient runs on the core (its old paths retired), a D(θ) film only with
   ROUTE_TRANSPORT_FILMS_TO_CORE.
"""

import math
from dataclasses import replace

import _retired_fixtures as rf
import numpy as np
import pytest
from scipy.integrate import simpson

from echemlab import films, layers, solution, surface
from echemlab.params import Waveform
from echemlab.surface import FARADAY, GAS_CONSTANT, SurfaceCouple, SurfaceModel

AREA = 1e-6  # m², 1 mm²
GAMMA = 1e-9  # mol cm⁻²
V = 0.1
f = FARADAY / (GAS_CONSTANT * 298.15)
T_SCALE = 1.0 / (f * V)
CV = Waveform("CV", E_start=-0.4, E_vertex=0.4, scan_rate_V_s=V)
J2_BOUND = 3e-6
J3_BOUND = 1e-5


def _film(kts, w, Ru=0.0, n=1, alpha=0.5, v=V):
    """One-couple film at w = n·f·v·τ, k_s·t_scale = kts ('nernst': reversible face)."""
    tau = w / (n * f * v)
    ks = math.inf if kts == "nernst" else kts * f * v
    return SurfaceModel(couples=(SurfaceCouple(ks_s=ks, alpha=alpha, n=n),),
                        Gamma_mol_cm2=GAMMA, tau_film_s=tau, Ru_ohm=Ru)  # fmt: skip


def _on_fixture_grid(model, t, Cdl=0.0):
    """The block on the fixture's grid (films.film_grid refined rf.REFINE) at the times t."""
    blk = films.make_film_block(model, AREA, CV, Cdl, refine=rf.REFINE)
    return films.simulate(model, AREA, CV, t_eval=t, Cdl_F=Cdl, block=blk)


# ------------------------------------------------------------------ a. the grid
@pytest.mark.parametrize("w", [1e-3, 0.01, 1.0, 10.0, 100.0, 1e4])
def test_one_film_grid_is_mirrored_monotone_and_smooth(w):
    """Widths grow by ≤ FILM_GROWTH to ξ = ½ (closing cell included), mirror about ½, sum
    to 1; h0 = FILM_H0·δ to the half's scale and h ≤ FILM_HMAX·max(δ, ξ)."""
    h, xc = films.film_grid(w)
    half = h[: h.size // 2]
    assert h.size % 2 == 0 and np.allclose(h, h[::-1], rtol=0, atol=1e-15)
    assert abs(h.sum() - 1.0) < 1e-12 and abs(half.sum() - 0.5) < 1e-12
    ratio = half[1:] / half[:-1]
    assert np.all(ratio >= 1 - 1e-12) and np.all(ratio <= films.FILM_GROWTH * (1 + 1e-12))
    d = min(1.0, w**-0.5)
    assert films.FILM_H0 * d * 0.98 <= h[0] <= films.FILM_H0 * d
    start = np.concatenate([[0.0], np.cumsum(half)[:-1]])
    assert np.all(half[1:] <= films.FILM_HMAX * np.maximum(d, start[1:]) * (1 + 1e-12))
    assert np.allclose(xc, np.cumsum(h) - h / 2)


def test_refined_grid_keeps_the_rule():
    """refine r: h0/r, growth^(1/r), cap/r: about r times the cells."""
    n1 = films.film_grid(1.0)[0].size
    n4 = films.film_grid(1.0, 4.0)[0].size
    assert 3.6 * n1 < n4 < 4.4 * n1


# ------------------------------------------------------------------ b. contract
BLOCKS = {
    "nernst-abs": (films.FilmLawBlock, ("nernst", 1.0), None),
    "nernst-dev": (films.DeviationFilmBlock, ("nernst", 1.0), None),
    "bv-abs": (films.FilmLawBlock, (1e2, 0.1), None),
    "bv-dev": (films.DeviationFilmBlock, (1e2, 0.1), None),
    "bv-dev-sphere": (films.DeviationFilmBlock, (1e2, 0.1), films.FilmGeometry("sphere", 0.3)),
    "nernst-abs-cyl": (films.FilmLawBlock, ("nernst", 1.0), films.FilmGeometry("cylinder", 0.5)),
}


@pytest.mark.parametrize("name", sorted(BLOCKS))
@pytest.mark.parametrize("E", [-0.05, 0.02, 1.9])
def test_film_blocks_meet_the_frozen_interface(name, E):
    """check_block on a perturbed (non-equilibrium) state: Jacobian = FD, nothing outside
    the pattern, the electrons identity, current() = evaluate."""
    cls, args, geom = BLOCKS[name]
    blk = cls(_film(*args), AREA, CV, geom)
    z = blk.initial(-0.1, None)
    rng = np.random.default_rng(3)
    n = blk.n_film
    z[:n] += 1e-3 * rng.standard_normal(n) * (1 if cls is films.DeviationFilmBlock else 0.1)
    if cls is films.DeviationFilmBlock:
        z[-1] = 0.01
    err = solution.check_block(blk, 0.3, E, np.zeros(0), z)
    assert err["jacobian"] < 1e-5, err
    assert err["outside"] < 1e-8, err
    assert err["identity"] < 1e-8, err
    assert err["current"] < 1e-10, err


# ------------------------------------------------------------------ c. one grid
@pytest.mark.slow
@pytest.mark.parametrize("kts, w", [("nernst", 1.0), ("nernst", 10.0), (0.01, 10.0)])
def test_e10_one_grid_is_within_1e5_of_a_refined_reference(kts, w):
    """The block on films.film_grid against the Richardson extrapolation of the old path on
    the same rule refined 2× and 4× (second order: measured ratios 3.8–4.0),
    i4 + (i4 − i2)/3 = fixture − own_error_A/3 (frozen). The worst cases of the grid study:
    Nernst w 1 and 10, kinetic w 10 at κ 0.1."""
    model = _film(kts, w)
    name = rf.blocks_name(kts, w)
    assert rf.CASES[name].model == model
    _, df = rf.read(name)
    ref = df["current_A"].to_numpy() - df["own_error_A"].to_numpy() / 3.0
    got = films.simulate(model, AREA, CV, t_eval=df["time_s"].to_numpy())
    ip = np.max(np.abs(ref))
    dev = np.max(np.abs(got.current - ref)) / ip
    print(f"E10 {name}: {dev:.2e} of i_p <= 1e-5 (Richardson of the fixture)")
    assert dev < 1e-5


# ------------------------------------------------------- d. the R_u = 0 and R_u gates
J2_CASES = [
    ("nernst", 1e-3), ("nernst", 1e-2), ("nernst", 1.0), ("nernst", 10.0),
    (1.0, 1e-3), (1e2, 1e-2), (1e4, 1e-3), (1e6, 1e-3), (1e6, 0.1), (1e4, 1.0), (1.0, 10.0),
    (0.01, 1.0), (1e-3, 0.1),
]  # fmt: skip


@pytest.mark.parametrize("kts, w", J2_CASES)
def test_j2_fast_film_couples_at_ru0(kts, w):
    """The R_u = 0 gate: deviation form (films.form; absolute below DEVIATION_MIN_KT),
    within 3e-6 of i_p of the old path on the same grid at FILM_RTOL 1e-10 (the absolute
    block missed by up to 6.2e-5 for thin fast films); the old path frozen (the grid
    refined 4×)."""
    model = _film(kts, w)
    want = "abs" if kts != "nernst" and kts < films.DEVIATION_MIN_KT else "dev"
    assert films.form(model, CV) == want
    name = rf.blocks_name(kts, w)
    assert rf.CASES[name].model == model
    got = _on_fixture_grid(model, rf.read(name)[1]["time_s"].to_numpy())
    assert got.metadata["film_form"] == films.FORM_NOTE["k" + want]
    assert rf.compare(name, got.current, J2_BOUND) < J2_BOUND


J3_CASES = [
    (1e2, 1e-2, 200.0, 0.0), (1e6, 1e-2, 2000.0, 0.0), (1e4, 1.0, 200.0, 1e-9),
    (1e6, 1.0, 2000.0, 1e-9), (1e6, 1e-3, 200.0, 0.0),
    ("nernst", 1.0, 200.0, 0.0), ("nernst", 1.0, 2000.0, 1e-9), ("nernst", 1e-2, 200.0, 1e-9),
]  # fmt: skip


@pytest.mark.parametrize("kts, w, Ru, Cdl", J3_CASES)
def test_j3_fast_film_couples_behind_ru(kts, w, Ru, Cdl):
    """The behind-R_u gate: within 1e-5 of i_p of the old paths on the same grid at
    OHMIC_FILM_RTOL 1e-11; kinetic faces in deviation form, Nernst faces absolute at C_dl 0
    and in deviation form at C_dl > 0 (films.form; k-field blocks), every film row at the
    core's rtol. The thin Nernst row (w 1e-2), once held on the old path, is routed now
    (test_film_kfield.py). The old paths are frozen (the grid refined 4×)."""
    model = _film(kts, w, Ru=Ru)
    want = "abs" if kts == "nernst" and Cdl == 0 else "dev"
    assert films.form(model, CV, Cdl) == want
    name = rf.blocks_name(kts, w, Ru, Cdl)
    assert rf.CASES[name].model == model and rf.CASES[name].Cdl_F == Cdl
    got = _on_fixture_grid(model, rf.read(name)[1]["time_s"].to_numpy(), Cdl)
    assert rf.compare(name, got.current, J3_BOUND) < J3_BOUND


# ------------------------------------------------------------------ e. slow interface
@pytest.mark.slow
def test_e11_slow_interface_average_is_smooth_and_its_own_sample():
    """The slow-interface trap: κ 1e-4, w 25, k_s 1.6e-5 s⁻¹, 0.25 mV bins. The averaged
    current's bin roughness (|i_k − (i_k−1 + i_k+1)/2|) ≤ 5e-5 of i_p, and it equals the block's own
    sampled current within 5e-5 of i_p away from the ends and the vertex (old paths: ~2 %)."""
    w, kappa = 25.0, 1e-4
    tau = w / (f * V)
    model = SurfaceModel(couples=(SurfaceCouple(ks_s=kappa / tau),), Gamma_mol_cm2=GAMMA,
                         tau_film_s=tau)  # fmt: skip
    wave = Waveform("CV", -0.15, 0.15, V)
    t = np.linspace(0, surface.duration(wave), 2401)
    avg = films.simulate(model, AREA, wave, t_eval=t).current
    smp = films.simulate(model, AREA, wave, t_eval=t, average=False).current
    ip = np.max(np.abs(smp))
    keep = np.ones(t.size, bool)
    keep[[0, 1, 1199, 1200, 1201, -2, -1]] = False
    rough = np.abs(avg[1:-1] - 0.5 * (avg[:-2] + avg[2:]))[keep[1:-1]]
    assert np.max(rough) < 5e-5 * ip
    assert np.max(np.abs(avg - smp)[keep]) < 5e-5 * ip


# ------------------------------------------------------------------ f. thin film = layer
@pytest.mark.parametrize("kts", [1.0, 1e2, "nernst"])
def test_thin_film_is_the_layer(kts):
    """w 1e-4: the film is uniform, so it is the layer with the same face (the layer
    block; the Nernst layer's closed form, n²F²AΓv/4RT·4p(1−p)), to O(w) of i_p."""
    model = _film(kts, 1e-4)
    got = films.simulate(model, AREA, CV)
    layer = replace(model, tau_film_s=None)
    if kts == "nernst":
        p = 1.0 / (1.0 + np.exp(-f * got.potential))
        sign = np.sign(np.gradient(got.potential))
        ref = sign * FARADAY**2 * AREA * GAMMA * 1e4 * V / (GAS_CONSTANT * 298.15) * p * (1 - p)
    else:
        ref = layers.simulate(layer, AREA, CV, t_eval=got.time).current
    ip = np.max(np.abs(ref))
    keep = np.ones(got.time.size, bool)
    keep[[0, got.time.size // 2, -1]] = False  # ends and vertex bins
    assert np.max(np.abs(got.current - ref)[keep]) < 1e-3 * ip


# ------------------------------------------------------------------ g. charge per interval
@pytest.mark.parametrize("kts, Ru", [(1.0, 0.0), ("nernst", 0.0), (1e2, 2e4)])
def test_film_charge_per_interval(kts, Ru):
    """On a coarse, non-uniform CV grid (vertex on a bin edge) each averaged current ×
    interval is the Simpson charge (400 panels) of the block's own sampled faradaic
    current, to 2e-6 of the largest interval charge; the sampled current misses by > 1 %;
    over the cycle the charges sum to zero (the film returns). Independent of the
    averaging: the reference integrates the electrode-side flux, not the profile."""
    model = _film(kts, 2.0, Ru=Ru)
    wave = CV
    vertex = surface.duration(wave) / 2
    left = np.array([0.0, 0.4, 1.1, 2.3, 3.0, 3.5, 3.8, 4.3, 5.0, 5.6, 6.4, 7.2, 7.75]) * (
        vertex / 8.0
    )
    times = np.concatenate([left, 2 * vertex - left[::-1]])
    mid = 0.5 * (times[1:] + times[:-1])
    lo, hi = np.concatenate([times[:1], mid]), np.concatenate([mid, times[-1:]])
    blk = films.make_film_block(model, AREA, wave)
    got = films.simulate(model, AREA, wave, t_eval=times, block=blk).current
    grid = np.linspace(lo, hi, 401, axis=1)
    blk2 = films.make_film_block(model, AREA, wave)
    fine = films.simulate(model, AREA, wave, t_eval=np.unique(grid.ravel()), average=False,
                          block=blk2)  # fmt: skip
    flux = np.interp(grid.ravel(), fine.time, fine.current).reshape(grid.shape)
    charge = simpson(flux, x=grid, axis=1)
    scale = np.max(np.abs(charge))
    keep = np.ones(times.size, bool)
    if Ru > 0:  # no C_dl: the total is faradaic; start/vertex bins as in the R_u tests
        keep[[0, left.size - 1, left.size]] = False
    assert np.max(np.abs(got * (hi - lo) - charge)[keep]) < 2e-6 * scale
    sampled = films.simulate(model, AREA, wave, t_eval=times, average=False).current
    assert np.max(np.abs(sampled * (hi - lo) - charge)) > 1e-2 * scale
    assert abs(np.sum(got * (hi - lo))) < 2e-6 * scale * times.size


# ------------------------------------------------------------------ h. class table, switch
@pytest.mark.parametrize(
    "kts, w, Ru, Cdl, wave, form",
    [
        (1e4, 1e-3, 0.0, 0.0, "cv", "dev"),  # R_u 0, sweep: deviation
        ("nernst", 1.0, 0.0, 0.0, "cv", "dev"),
        ("nernst", 1e-2, 0.0, 0.0, "cv", "dev"),  # thin Nernst, R_u 0: routed
        (1e4, 1.0, 0.0, 0.0, "hold", "abs"),  # R_u 0, programme: absolute
        (1e4, 1e-2, 200.0, 0.0, "cv", "dev"),  # behind R_u, kinetic: deviation
        ("nernst", 1.0, 200.0, 1e-9, "cv", "dev"),  # Nernst, C_dl > 0: dev
        ("nernst", 1e-2, 200.0, 1e-9, "cv", "dev"),  # thin Nernst behind R_u
        ("nernst", 1.0, 200.0, 0.0, "cv", "abs"),  # Nernst, C_dl 0, K small
        ("nernst", 1.0, 2e4, 0.0, "cv", "abs"),  # C_dl 0, K > 300
        ("nernst", 1e-2, 200.0, 0.0, "cv", "abs"),  # thin and K > 300
        (1e4, 1.0, 200.0, 0.0, "hold", "abs"),  # behind R_u, programme: absolute
        (0.01, 1.0, 0.0, 0.0, "cv", "abs"),  # slow face (< DEVIATION_MIN_KT)
        (0.01, 1.0, 200.0, 0.0, "cv", "abs"),
    ],
)
def test_class_table(kts, w, Ru, Cdl, wave, form):
    """One row per class of the form rule (films.form with C_dl): the first class table plus
    the thin Nernst film behind R_u. The classes once held (thin, feedback) were un-held,
    and their switch is gone: every row runs on the core."""
    model = _film(kts, w, Ru=Ru)
    if wave == "hold":
        from echemlab.programme import Programme

        wave = Programme(legs=((0.0, 2.0, -0.4, 0.2), (2.0, 3.0, 0.0, 0.0)), E_start=-0.4)
    else:
        wave = CV
    assert films.form(model, wave, Cdl) == form
    assert surface._film_on_core(model, None, AREA, wave, Cdl)


def test_routing_ships_on(monkeypatch):
    """Every one-coefficient film runs films.simulate through surface.simulate (and says so);
    its old paths and their switches are gone (a bypassed routing is refused by name). A
    CPE behind R_u routes (its ladder a series element), a D(θ) film only with
    ROUTE_TRANSPORT_FILMS_TO_CORE."""
    model = _film(1e2, 1.0)
    for gone in ("ROUTE_FILMS_TO_CORE", "ROUTE_HELD_FILMS_TO_CORE", "_film", "_ohmic_film",
                 "_kinetic_film", "_ohmic_kinetic_film"):  # fmt: skip
        assert not hasattr(surface, gone), gone
    assert not hasattr(films, "HOLD_FILM_CLASSES")
    on = surface.simulate(model, AREA, CV)
    assert on.metadata["surface_path"] == surface.FILM_CORE_PATH_NOTE
    with monkeypatch.context() as mp:
        mp.setattr(surface, "_film_on_core", lambda *a: False)
        with pytest.raises(ValueError, match="has no old path"):
            surface.simulate(model, AREA, CV)
    assert surface._film_on_core(replace(model, tau_ratio=2.0), None, AREA, CV, 0.0)
    with monkeypatch.context() as mp:
        mp.setattr(surface, "ROUTE_TRANSPORT_FILMS_TO_CORE", False)
        assert not surface._film_on_core(replace(model, tau_ratio=2.0), None, AREA, CV, 0.0)
    assert surface._film_on_core(replace(model, Ru_ohm=50.0), (1e-9, 0.9), AREA, CV, 0.0)


def test_film_block_refuses_what_it_does_not_take():
    """A layer, a D(θ) film and an unknown geometry are refused by name."""
    with pytest.raises(ValueError, match="finite film"):
        films.FilmLawBlock(replace(_film(1.0, 1.0), tau_film_s=None), AREA, CV)
    with pytest.raises(ValueError, match="transport_films"):
        films.FilmLawBlock(replace(_film(1.0, 1.0), tau_ratio=3.0), AREA, CV)
    with pytest.raises(ValueError, match="geometry"):
        films.FilmLawBlock(_film(1.0, 1.0), AREA, CV, films.FilmGeometry("torus", 0.1))
    with pytest.raises(ValueError, match="d/r0"):
        films.FilmLawBlock(_film(1.0, 1.0), AREA, CV, films.FilmGeometry("sphere", 0.0))


def test_rate_cap_on_sweeps_not_on_jumps():
    """The kinetic face's prefactor cap is ln(RATE_CAP_T/(t_scale·k_s)) on a sweep (never
    above EXP_CAP), EXP_CAP on a programme with a jump; old paths keep EXP_CAP."""
    from echemlab.programme import Programme

    model = _film(1e6, 1.0)
    blk = films.FilmLawBlock(model, AREA, CV)
    want = math.log(films.RATE_CAP_T / (T_SCALE * model.couples[0].ks_s))
    assert blk.kin.cap[0] == pytest.approx(want)
    jump = Programme(legs=((0.0, 1.0, -0.4, 0.0), (1.0, 2.0, 0.4, 0.0)), E_start=-0.4)
    assert films.FilmLawBlock(model, AREA, jump).kin.cap[0] == surface.EXP_CAP
    assert surface._KineticFilm(model, CV).cap[0] == surface.EXP_CAP


def test_ca_waveform_runs_sampled():
    """A CA Waveform (is_ramp is true for it) runs the sampled current, with no sweep bins
    (_interval_edges raised for CA)."""
    wave = Waveform("CA", E_start=-0.4, E_step=0.4, duration_s=1.0)
    res = films.simulate(_film(1e2, 1.0), AREA, wave, t_eval=np.array([0.0, 0.5, 1.0]))
    assert np.all(np.isfinite(res.current)) and res.current[1] > 0


def test_vanishing_ru_on_the_core_is_the_film_plus_charging():
    """R_u → 0 on the core (deviation form behind R_u): the R_u = 0 film plus the R_u·C_dl
    charging circuit, to the size of the drop (≲ 1e-8 V; the core version of
    test_film_kinetics' old-path identity)."""
    model = _film(2.0 / 2.0, 2.0, v=1.0)
    wave = Waveform("CV", -0.4, 0.5, 1.0)
    t = np.linspace(0, surface.duration(wave), 2001)
    ru, cdl = 1e-3, 1e-7
    got = films.simulate(replace(model, Ru_ohm=ru), AREA, wave, t_eval=t, Cdl_F=cdl).current
    ref = films.simulate(model, AREA, wave, t_eval=t).current
    ref = ref + cdl * surface._rc_sweep_rate(wave, t, ru * cdl)
    assert np.max(np.abs(got - ref)) < 1e-5 * np.abs(ref).max()


def test_sampled_current_at_a_leg_end():
    """films.simulate(average=False) at an output exactly on a leg end (a thick film, w 25,
    at a cycle boundary at E⁰) equals the electrode-side flux of the same states. Before the
    vertex rule the core's forward difference read 6e-4 of i_p off here (it was once
    recorded as a strict xfail)."""
    from echemlab.mechanism import MechanismSpec
    from echemlab.params import Electrode

    model = _film("nernst", 25.0)
    wave = Waveform("CV", 0.0, 0.5, V, n_cycles=2)
    t = np.array([5.0, 9.0, 10.0, 11.0])
    got = films.simulate(model, AREA, wave, t_eval=t, average=False).current
    blk = films.make_film_block(model, AREA, wave)
    sim = solution.simulate(MechanismSpec("finite film", (), ()), Electrode(area_mm2=1.0), wave,
                            t_eval=t, boundary=blk)  # fmt: skip
    E = surface.potential_at(wave, t)
    flux = AREA * np.array(
        [blk.current(0.0, e, None, z)[0] for e, z in zip(E, sim.boundary_states)]
    )
    assert np.max(np.abs(got - flux)) < 1e-5 * np.max(np.abs(flux))
