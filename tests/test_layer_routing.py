"""surface.simulate routes finite-rate layers to the native core.

The leading numbers of the case names and ids label the surface paths (2 the kinetic layer,
4 the square, 7 the layer behind R_u, 1 the reversible closed form). Checked here:

a. the dispatch: which models surface._on_core sends to layers.simulate (the kinetic
   layer, the square and the layer behind R_u, a CPE behind R_u included) and which stay on
   their old paths (reversible closed form without R_u, films), and that a routed run
   never reaches the old kinetic integrators;
b. J2/J3 through the routed entry point: surface.simulate against the same call on the
   old path (surface._on_core bypassed), R_u = 0 within 3e-6 of i_p and behind R_u within
   1e-5, for each path, C_dl and an R_u = 0 CPE included; repeated output times;
c. the leg split at the blocks' `breakpoints` (solution._leg_pieces, _solve_leg): pieces
   merged over blocks with the smallest step limit, bad breakpoints refused, each piece
   solved under its limit, and halving every step limit changes nothing;
d. the block's own rtol (the vector rtol): behind R_u the layer's rows run at
   OHMIC_LAYER_RTOL on the vendored Radau and agree with a global 1e-9 run;
e. saved files: a fit.yaml of a routed model written and read back gives the same model
   (legacy format: the network format is tested in test_network_readers.py) and the same
   routed curve, bit for bit; the v1.0 square fixture still loads and its curve stays
   within J3 of the old path.
"""

from dataclasses import replace
from pathlib import Path

import _retired_fixtures as rf
import numpy as np
import pytest

from echemlab import config, engine, layers, solution, surface
from echemlab.params import Electrode, Numerics, Waveform
from echemlab.surface import SurfaceCouple, SurfaceModel, SurfaceSquare

AREA = 1e-6  # m²
CV = Waveform("CV", -0.4, 0.5, 0.1)
FIXTURES = Path(__file__).parent / "fixtures" / "v1_0"
J2_BOUND = 3e-6  # of i_p, R_u = 0
J3_BOUND = 1e-5  # of i_p, behind R_u


@pytest.fixture(autouse=True)
def _routed(monkeypatch):
    """Every test here runs with both routing switches on: the kinetic layer and the square
    ship routed, as does Frumkin without R_u and the layer behind R_u, except what
    surface._held_back still holds (tested here as built)."""
    monkeypatch.setattr(surface, "ROUTE_LAYERS_TO_CORE", True)
    monkeypatch.setattr(surface, "ROUTE_HELD_LAYERS_TO_CORE", True)


def _old(monkeypatch, *args, **kwargs):
    """surface.simulate on the path it took before routing (_on_core bypassed)."""
    with monkeypatch.context() as mp:
        mp.setattr(surface, "_on_core", lambda *a: False)
        return surface.simulate(*args, **kwargs)


def _square_fixture():
    """(model, area, wave) of the v1.0 square fixture (R_u 50 Ω, C_dl 0)."""
    cfg = config.from_yaml((FIXTURES / "fit_surface_square.yaml").read_text(encoding="utf-8"))
    return cfg.chemistry, engine.electrode_area_m2(cfg.electrode), cfg.waveform


KINETIC = SurfaceCouple(E0=0.05, ks_s=1.0)
CV1 = Waveform("CV", -0.3, 0.4, 1.0)


# ---------------------------------------------------------------------- a. dispatch
ROUTED = {
    "path 2 langmuir": (SurfaceModel(couples=(KINETIC,)), None),
    "path 2 chain": (SurfaceModel(couples=(KINETIC, SurfaceCouple(E0=0.3, ks_s=3.0))), None),
    "path 2 frumkin g 1.9": (SurfaceModel(couples=(KINETIC,), gamma=-1.9), None),
    "path 2 R_u 0 cpe": (SurfaceModel(couples=(KINETIC,)), (1e-7, 0.8)),
    "path 4 kinetic square": (SurfaceModel(couples=(SurfaceCouple(ks_s=5.0),),
                                           square=SurfaceSquare(ks_s=20.0, kH_ox=1e6,
                                                                kH_red=1e7)), None),
    "path 7 kinetic": (SurfaceModel(couples=(KINETIC,), Ru_ohm=200.0), None),
    "path 7 fast kinetic": (SurfaceModel(couples=(SurfaceCouple(E0=0.05, ks_s=1e3),),
                                         Ru_ohm=200.0), None),
    "path 7 reversible": (SurfaceModel(Ru_ohm=200.0), None),
    "path 7 reversible square": (SurfaceModel(square=SurfaceSquare(), Ru_ohm=200.0), None),
    # the phase law, at the critical point and past g = 2 behind R_u
    "phase g 1.999": (SurfaceModel(couples=(KINETIC,), gamma=-1.999), None),
    "phase g 3 behind R_u": (SurfaceModel(couples=(KINETIC,), gamma=-3.0, Ru_ohm=200.0), None),
    # a CPE behind R_u, its ladder a series element on the core's Kirchhoff row
    "path 7 kinetic cpe": (SurfaceModel(couples=(KINETIC,), Ru_ohm=200.0), (1e-7, 0.8)),
    "path 7 fast kinetic cpe": (SurfaceModel(couples=(SurfaceCouple(E0=0.05, ks_s=1e3),),
                                             Ru_ohm=200.0), (1e-7, 0.8)),
    "phase g 3 behind R_u cpe": (SurfaceModel(couples=(KINETIC,), gamma=-3.0, Ru_ohm=200.0),
                                 (1e-7, 0.8)),
}  # fmt: skip
KEPT = {
    "path 1 reversible": (SurfaceModel(), None),
    "path 1 reversible square": (SurfaceModel(square=SurfaceSquare()), None),
    "film": (SurfaceModel(couples=(KINETIC,), tau_film_s=0.1), None),
    "film behind R_u": (SurfaceModel(couples=(KINETIC,), tau_film_s=0.1, Ru_ohm=200.0), None),
}

OLD_KINETIC = ("_kinetic_layer", "_ohmic_layer")  # _square_layer no longer exists


@pytest.mark.parametrize("name", sorted(ROUTED))
def test_routed_layers_run_on_the_core_and_never_reach_the_old_integrators(monkeypatch, name):
    """Paths 2, 4 and 7 go to layers.simulate; the run is marked in its metadata."""
    model, cpe = ROUTED[name]
    cdl = 1e-7 if cpe is None else 0.0
    assert surface._on_core(model, cpe, AREA, CV1, cdl)

    def refuse(*a, **k):
        raise AssertionError("old kinetic path reached")

    for fn in OLD_KINETIC:
        monkeypatch.setattr(surface, fn, refuse)
    res = surface.simulate(model, AREA, CV1, cpe=cpe, Cdl_F=cdl)
    assert res.metadata["surface_path"] == surface.CORE_PATH_NOTE
    assert np.all(np.isfinite(res.current))


@pytest.mark.parametrize("name", sorted(KEPT))
def test_the_task_files_exceptions_stay_on_their_old_paths(monkeypatch, name):
    """The reversible closed form without R_u and films never reach the layer core (a CPE
    behind R_u does); films go to their own block (films.simulate)."""
    model, cpe = KEPT[name]
    assert not surface._on_core(model, cpe, AREA, CV1, 0.0)
    monkeypatch.setattr(layers, "_simulate_parts", lambda *a, **k: pytest.fail("routed"))
    res = surface.simulate(model, AREA, Waveform("CV", -0.3, 0.4, 1.0), cpe=cpe)
    if model.tau_film_s is not None:
        assert res.metadata["surface_path"] == surface.FILM_CORE_PATH_NOTE
    else:
        assert "surface_path" not in res.metadata


@pytest.mark.parametrize("name", sorted(ROUTED))
def test_the_switch_ships_on_and_off_keeps_every_layer_on_its_old_path(monkeypatch, name):
    """ROUTE_LAYERS_TO_CORE is True in the module (kinetic layer and square); turned off, an
    eligible layer goes back to its old path and layers.simulate is never called."""
    import re

    # the shipped values, read from the source (the fixture above sets both True anyway)
    src = Path(surface.__file__).read_text(encoding="utf-8")
    assert re.search(r"^ROUTE_LAYERS_TO_CORE = True$", src, re.M)
    assert re.search(r"^ROUTE_HELD_LAYERS_TO_CORE = False$", src, re.M)
    monkeypatch.setattr(surface, "ROUTE_LAYERS_TO_CORE", False)
    model, cpe = ROUTED[name]
    assert surface._core_eligible(model, cpe)
    assert not surface._on_core(model, cpe, AREA, CV1, 0.0)
    monkeypatch.setattr(layers, "_simulate_parts", lambda *a, **k: pytest.fail("routed"))
    if model.square is not None and model.Ru_ohm == 0:
        # the square has no old path any more (_square_layer is gone): refused by name
        with pytest.raises(ValueError, match="has no old path"):
            surface.simulate(model, AREA, Waveform("CV", -0.3, 0.4, 1.0), cpe=cpe)
        return
    res = surface.simulate(model, AREA, Waveform("CV", -0.3, 0.4, 1.0), cpe=cpe)
    assert "surface_path" not in res.metadata


@pytest.mark.parametrize("name", sorted(ROUTED))
def test_as_shipped_held_back_layers_stay_on_their_old_paths(monkeypatch, name):
    """With the shipped switches (the kinetic layer, the square, Frumkin without R_u and
    finite-rate layers behind R_u with k_s·t_scale ≥ DEVIATION_MIN_KT routed; a
    reversible couple behind R_u routed as Nernst constraints; k_s 1 s⁻¹ at 1 V/s,
    k_s·t_scale 0.026, held), a held-back layer never reaches layers.simulate; every
    other eligible one does (k_s 1e3 behind 200 Ω: k_s·t_scale 26, K 0.19 at C_dl 0)."""
    monkeypatch.setattr(surface, "ROUTE_HELD_LAYERS_TO_CORE", False)
    model, cpe = ROUTED[name]
    # the phase law is never held: it has no old path (k_s 1 s⁻¹ at 1 V/s here too)
    # a CPE behind R_u follows the same holds: k_s 1 held, k_s 1e3 routed
    # a reversible layer behind R_u runs as Nernst constraints (not held)
    routed = (model.Ru_ohm == 0 or "fast kinetic" in name or name.startswith("phase")
              or "reversible" in name)  # fmt: skip
    assert surface._held_back(model, AREA, CV1, 0.0) == (not routed)
    assert surface._on_core(model, cpe, AREA, CV1, 0.0) == routed
    if not routed:
        monkeypatch.setattr(layers, "_simulate_parts", lambda *a, **k: pytest.fail("routed"))
    res = surface.simulate(model, AREA, CV1, cpe=cpe)
    assert ("surface_path" in res.metadata) == routed


@pytest.mark.parametrize("cpe", [None, (1e-7, 0.8)], ids=["C_dl", "CPE"])
def test_a_negligible_ru_reaches_the_core_as_shipped(monkeypatch, cpe):
    """A layer behind a negligible R_u (ohmic_negligible, or _cpe_negligible with a CPE) is
    simulated at R_u = 0 plus the R_u–C charging; its faradaic part follows the R_u = 0
    dispatch, so this finite-rate Langmuir layer runs on the core with the shipped
    switches as the kinetic layer (validated at J2), with a CPE too (behind a
    non-negligible R_u it is routed as well) and although the layer itself would be held
    behind R_u: the shortcut comes first; it agrees with the old
    path, converged (KINETIC_RTOL 1e-10: at its default 1e-7 the old path itself is
    4.1e-6 of i_p off here, the core 3.9e-7), within J2."""
    monkeypatch.setattr(surface, "ROUTE_HELD_LAYERS_TO_CORE", False)
    model = SurfaceModel(couples=(KINETIC,), Ru_ohm=1e-5)
    wave = Waveform("CV", -0.3, 0.4, 1.0)
    kw = {"cpe": cpe} if cpe else {"Cdl_F": 1e-7}
    # the dispatch would hold the raw model (k_s·t_scale 0.026 behind R_u; a CPE
    # behind R_u is not core-eligible): the shortcut comes first and runs it at R_u = 0
    assert not surface._on_core(model, cpe, AREA, wave, kw.get("Cdl_F", 0.0))
    got = surface.simulate(model, AREA, wave, **kw)
    assert got.metadata["surface_path"] == surface.CORE_PATH_NOTE
    assert "ohmic_drop" in got.metadata
    monkeypatch.setattr(surface, "KINETIC_RTOL", 1e-10)
    monkeypatch.setattr(surface, "KINETIC_ATOL", 1e-14)
    ref = _old(monkeypatch, model, AREA, wave, **kw)
    assert "surface_path" not in ref.metadata
    ip = np.max(np.abs(ref.current))
    assert np.max(np.abs(got.current - ref.current)) <= J2_BOUND * ip


def test_g_above_two_behind_ru_is_routed_and_never_held():
    """Frumkin g > 2 behind R_u validates and goes to the core at any
    k_s·t_scale and feedback: the phase law has no old path to be held on."""
    model = SurfaceModel(couples=(KINETIC,), gamma=-2.5, Ru_ohm=100.0)
    model.validate()
    assert surface._on_core(model, None, AREA, CV1, 1e-7)
    slow = replace(model, couples=(replace(KINETIC, ks_s=1e-3),))
    assert surface._on_core(slow, None, AREA, CV1, 0.0)


# ---------------------------------------------------------------------- b. J2 / J3 bounds
def _square_r0():
    """The square fixture without R_u."""
    model, area, wave = _square_fixture()
    return replace(model, Ru_ohm=0.0), area, wave


J_CASES = {
    # name: (model, area, wave, simulate kwargs); measured values in the comment
    "2 langmuir": (SurfaceModel(couples=(KINETIC,)), AREA, CV, {}),  # 2.2e-6
    "2 langmuir cdl": (SurfaceModel(couples=(KINETIC,)), AREA, CV, {"Cdl_F": 1e-7}),
    "2 langmuir cpe": (SurfaceModel(couples=(KINETIC,)), AREA, CV, {"cpe": (1e-7, 0.8)}),
    "2 frumkin g -1": (SurfaceModel(couples=(KINETIC,), gamma=1.0), AREA, CV, {}),  # 2.5e-6
    "2 frumkin g 1.9": (SurfaceModel(couples=(KINETIC,), gamma=-1.9), AREA, CV, {}),
    "2 chain": (SurfaceModel(couples=(SurfaceCouple(E0=-0.1, ks_s=2.0),
                                      SurfaceCouple(E0=0.2, ks_s=0.5, alpha=0.4))),
                AREA, CV, {}),  # fmt: skip
    "2 marcus": (SurfaceModel(couples=(SurfaceCouple(ks_s=1.0, lambda_eV=0.5),)), AREA, CV,
                 {}),  # fmt: skip
    "4 square": (*_square_r0(), {}),
    "7 kinetic layer": (SurfaceModel(couples=(SurfaceCouple(E0=0.17, ks_s=0.1),),
                                     Gamma_mol_cm2=1e-8, T_K=295.15, Ru_ohm=200.0),
                        12.57e-6, Waveform("CV", -0.2, 0.5, 0.1), {}),  # fmt: skip
    "7 kinetic cdl": (SurfaceModel(couples=(SurfaceCouple(ks_s=10.0),), Ru_ohm=200.0), AREA,
                      Waveform("CV", -0.5, 0.5, 5.0), {"Cdl_F": 2e-7}),  # fmt: skip
    "7 reversible cdl": (SurfaceModel(Ru_ohm=500.0, Gamma_mol_cm2=1e-9), AREA, CV,
                         {"Cdl_F": 1e-7}),  # fmt: skip
    "7 square": (*_square_fixture(), {}),
    "7 chain cdl 0": (SurfaceModel(couples=(SurfaceCouple(E0=-0.1, ks_s=2.0),
                                            SurfaceCouple(E0=0.2, ks_s=0.5)),
                                   Ru_ohm=300.0, Gamma_mol_cm2=1e-9), AREA, CV, {}),
}  # fmt: skip


@pytest.mark.parametrize("name", sorted(J_CASES))
def test_routed_entry_point_matches_the_old_path(monkeypatch, name):
    """J2 (R_u = 0: ≤ 3e-6 of i_p; measured ≤ 2.5e-6) and J3 (behind R_u: ≤ 1e-5;
    measured ≤ 1.0e-6) on surface.simulate's default grid, the old path the reference."""
    model, area, wave, kw = J_CASES[name]
    bound = J2_BOUND if model.Ru_ohm == 0 else J3_BOUND
    got = surface.simulate(model, area, wave, **kw)
    assert got.metadata["surface_path"] == surface.CORE_PATH_NOTE
    if name == "4 square":
        # the old square path no longer exists: its curve is frozen at KINETIC_RTOL 1e-10
        # (tests/_retired_fixtures.py), on the same default output times
        case = rf.CASES["square_r0"]
        assert (case.model, case.area_m2, case.wave) == (model, area, wave) and not kw
        t = rf.read("square_r0")[1]["time_s"].to_numpy()
        np.testing.assert_array_equal(got.time, t)
        assert rf.compare("square_r0", got.current, bound) <= bound
        return
    ref = _old(monkeypatch, model, area, wave, **kw)
    assert "surface_path" not in ref.metadata
    np.testing.assert_array_equal(got.time, ref.time)
    ip = np.max(np.abs(ref.current))
    assert np.max(np.abs(got.current - ref.current)) <= bound * ip


def test_repeated_and_single_output_times_are_kept():
    """surface.simulate takes repeated times (the core needs increasing ones): each
    repeat reads its time's value; one time gives the single-time note."""
    model = SurfaceModel(couples=(KINETIC,), Ru_ohm=100.0)
    t = np.linspace(0.0, surface.duration(CV), 401)
    once = surface.simulate(model, AREA, CV, t_eval=t, Cdl_F=1e-7)
    rep = np.sort(np.concatenate([t, t[::7]]))
    twice = surface.simulate(model, AREA, CV, t_eval=rep, Cdl_F=1e-7)
    np.testing.assert_array_equal(twice.current, np.interp(rep, t, once.current))
    single = surface.simulate(model, AREA, CV, t_eval=[3.0])
    assert single.metadata["surface_current"] == surface.SINGLE_TIME_NOTE
    assert single.current.shape == (1,) and np.isfinite(single.current[0])


# ---------------------------------------------------------------------- c. leg split
class _Cuts(solution.BlockBase):
    """A size-0 block that only splits legs (for _leg_pieces)."""

    def __init__(self, times, steps):
        self.times, self.steps = np.asarray(times, float), np.asarray(steps, float)

    def breakpoints(self, t0, t1, E0, slope):
        """The fixed split."""
        return self.times, self.steps


def test_leg_pieces_merge_every_blocks_split_with_the_smallest_limit():
    """Two blocks: the union of their times; per piece the smaller limit; none → one
    piece with no limit."""
    a = _Cuts([1.0, 3.0], [np.inf, 0.1, 0.5])
    b = _Cuts([2.0], [0.2, np.inf])
    got = solution._leg_pieces([a, b], 0.0, 4.0, 0.0, 1.0)
    assert got == [(0.0, 1.0, 0.2), (1.0, 2.0, 0.1), (2.0, 3.0, 0.1), (3.0, 4.0, 0.5)]
    plain = solution._leg_pieces([solution.BlockBase()], 0.0, 4.0, 0.0, 1.0)
    assert plain == [(0.0, 4.0, np.inf)]


@pytest.mark.parametrize("times, steps", [
    ([2.0, 1.0], [1, 1, 1]),  # unsorted
    ([0.0], [1, 1]),  # at the leg's start
    ([4.0], [1, 1]),  # at its end
    ([1.0], [1]),  # one limit short
    ([1.0], [1, 0.0]),  # a zero limit
    ([1.0], [1, np.nan]),
])  # fmt: skip
def test_leg_pieces_refuse_bad_breakpoints(times, steps):
    """A block's breakpoints must be sorted times inside the leg, one limit > 0 per piece."""
    with pytest.raises(ValueError, match="breakpoints|step limits"):
        solution._leg_pieces([_Cuts(times, steps)], 0.0, 4.0, 0.0, 1.0)


def test_core_solves_each_piece_under_its_limit(monkeypatch):
    """A graded Frumkin layer (g 1.9): solve_ivp is called once per piece of the block's
    breakpoints (surface._step_pieces and the stiffness cuts), over that piece's span with
    its max_step."""
    model = SurfaceModel(couples=(SurfaceCouple(ks_s=50.0),), gamma=-1.9)
    wave = Waveform("LSV", -0.3, 0.3, 0.1)
    calls = []
    real = solution.solve_ivp

    def spy(fun, span, y0, **kw):
        calls.append((span, kw.get("max_step", np.inf)))
        return real(fun, span, y0, **kw)

    monkeypatch.setattr(solution, "solve_ivp", spy)
    res = layers.simulate(model, AREA, wave)
    t1 = surface.duration(wave)
    pieces = surface._step_pieces(model, 0.0, t1, -0.3, 0.1)
    assert len(pieces) > 3  # graded: the narrowed core and its shells
    # the block's breakpoints: the step pieces plus the stiffness cuts
    cuts, steps = layers.make_block(model, AREA, wave, 0.0).breakpoints(0.0, t1, -0.3, 0.1)
    edges = np.concatenate([[0.0], cuts, [t1]])
    assert {p[0] for p in pieces[1:]} <= set(cuts)
    assert [(c[0][0], c[0][1], c[1]) for c in calls] == list(zip(edges[:-1], edges[1:], steps))
    assert np.all(np.isfinite(res.current))


I3_CASES = {
    "langmuir": (SurfaceModel(couples=(KINETIC,)), 0.0),
    "frumkin g 1.9 graded": (SurfaceModel(couples=(SurfaceCouple(ks_s=50.0),), gamma=-1.9),
                             0.0),  # fmt: skip
    "square": (SurfaceModel(couples=(SurfaceCouple(ks_s=5.0),),
                            square=SurfaceSquare(ks_s=20.0, kH_ox=1e6, kH_red=1e7)), 0.0),
    "behind R_u": (SurfaceModel(couples=(KINETIC,), Ru_ohm=200.0), 1e-7),
    # the phase law, near-critical and past g = 2 behind R_u
    "phase g 1.999": (SurfaceModel(couples=(KINETIC,), gamma=-1.999), 0.0),
    "phase g 3 behind R_u": (SurfaceModel(couples=(KINETIC,), gamma=-3.0, Ru_ohm=200.0), 1e-7),
}  # fmt: skip


@pytest.mark.parametrize("name", sorted(I3_CASES))
def test_i3_halving_the_step_limit_changes_nothing(monkeypatch, name):
    """On the routed path STEPS_PER_WIDTH doubled moves the current by ≤ 1e-6 of
    i_p (the old path's bound; the phase law's cases too)."""
    model, cdl = I3_CASES[name]
    base = surface.simulate(model, AREA, CV, Cdl_F=cdl)
    monkeypatch.setattr(surface, "STEPS_PER_WIDTH", 2 * surface.STEPS_PER_WIDTH)
    fine = surface.simulate(model, AREA, CV, Cdl_F=cdl)
    ip = np.max(np.abs(base.current))
    assert np.max(np.abs(fine.current - base.current)) <= 1e-6 * ip


def test_split_and_unsplit_legs_give_the_same_charge(monkeypatch):
    """The joined dense output of the pieces serves the charge reader: Δq_F over the CV
    equals the unsplit run's to the solver's tolerance."""
    model = SurfaceModel(couples=(SurfaceCouple(ks_s=50.0),), gamma=-1.9)
    t = np.linspace(0.0, surface.duration(CV), 901)
    split = layers.simulate(model, AREA, CV, t_eval=t)
    monkeypatch.setattr(solution, "_leg_pieces", lambda b, t0, t1, e0, s: [(t0, t1, np.inf)])
    whole = layers.simulate(model, AREA, CV, t_eval=t)
    ip = np.max(np.abs(whole.current))
    assert np.max(np.abs(split.current - whole.current)) <= 1e-6 * ip


# ---------------------------------------------------------------------- d. vector rtol
@pytest.mark.parametrize("cdl", [0.0, 1e-7])
def test_layer_rows_take_the_blocks_rtol_on_the_vendored_radau(cdl):
    """Behind R_u the run mixes OHMIC_LAYER_RTOL (layer rows) and the core's rtol: it goes
    to MassMatrixRadau, and agrees with a global 1e-9 run within 1e-6 of i_p."""
    model = SurfaceModel(couples=(SurfaceCouple(ks_s=5.0),), Ru_ohm=200.0)
    wave = Waveform("CV", -0.4, 0.5, 1.0)
    own = layers.simulate(model, AREA, wave, Cdl_F=cdl)
    assert own.metadata["integrator"]["method"] == "MassMatrixRadau"
    tight = layers.simulate(model, AREA, wave, Cdl_F=cdl,
                            numerics=Numerics(rtol=surface.OHMIC_LAYER_RTOL))  # fmt: skip
    # one rtol for every row: still the vendored copy, for its Newton floor (change 6)
    assert tight.metadata["integrator"]["method"] == "MassMatrixRadau"
    ip = np.max(np.abs(tight.current))
    assert np.max(np.abs(own.current - tight.current)) <= 1e-6 * ip


# ---------------------------------------------------------------------- e. saved files
SAVED = {
    "path 2": SurfaceModel(couples=(SurfaceCouple(E0=0.05, ks_s=3.0, alpha=0.45),),
                           gamma=-1.2, Gamma_mol_cm2=2e-10),
    "path 4": SurfaceModel(couples=(SurfaceCouple(ks_s=5.0),),
                           square=SurfaceSquare(pH=6.0, ks_s=20.0, kH_ox=1e6, kH_red=1e7)),
    "path 7": SurfaceModel(couples=(SurfaceCouple(E0=0.1, ks_s=8.0),), Ru_ohm=400.0,
                           Gamma_mol_cm2=2e-11),
}  # fmt: skip


@pytest.mark.parametrize("name", sorted(SAVED))
def test_save_reload_gives_the_same_routed_curve(name):
    """fit.yaml written and read back: the same model (its network) and the same
    routed curve, bit for bit."""
    model = SAVED[name]
    cfg = config.FitConfig(chemistry=model, electrode=Electrode(area_mm2=1.0), waveform=CV,
                           fit=["ET1.E0"])  # fmt: skip
    text = config.to_yaml(cfg)
    assert "network:" in text and "surface:" not in text
    back = config.from_yaml(text).chemistry
    assert back == model
    a = surface.simulate(model, AREA, CV, Cdl_F=1e-7)
    b = surface.simulate(back, AREA, CV, Cdl_F=1e-7)
    assert a.metadata["surface_path"] == surface.CORE_PATH_NOTE
    np.testing.assert_array_equal(a.current, b.current)


def test_v1_square_fixture_still_loads_and_reproduces_within_j3(monkeypatch):
    """The 1.0 fixture fit_surface_square.yaml (layer behind R_u 50 Ω) reads as before and its
    routed curve is within J3 of the old path's."""
    model, area, wave = _square_fixture()
    assert model.Ru_ohm > 0 and surface._on_core(model, None, area, wave, 0.0)
    ref = _old(monkeypatch, model, area, wave)
    got = surface.simulate(model, area, wave)
    ip = np.max(np.abs(ref.current))
    assert np.max(np.abs(got.current - ref.current)) <= J3_BOUND * ip
