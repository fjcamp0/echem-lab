"""Finite-rate surface layers as boundary blocks on the native core.

layers.SurfaceLayerBlock wraps surface._LayerLaw in the frozen BoundaryBlock interface;
surface.simulate routes to it (test_layer_routing.py). Checked here:

a. the contract (solution.check_block) on every law: Jacobian = central differences,
   nothing outside the per-transition pattern, the current identity, current() =
   evaluate, ∂i/∂E_eff ≥ 0; the sparse fill equals the law's dense terms·FΓ; the pattern
   grows with the transitions, not with sites²; Marcus clamps outside its table;
   breakpoints are surface._step_pieces;
b. the core with the block against the earlier surface-layer paths: R_u = 0 within 3e-6
   of i_p and behind R_u within 1e-5 (measured before those paths were deleted);
c. the closed forms and independent references (test ids e1-e3, e5-e8) through the block;
d. the reduced Jacobian f_y + f_E·G_y the core assembles at C_dl = 0 behind R_u against
   central differences of the reduced RHS on multi-state layers; E_eff continuous at every
   staircase step with C_dl > 0 and the RC closed form after it; averaged currents on
   short bins late in a CV against an independent ODE.

Behind R_u the block asks for OHMIC_LAYER_RTOL: layers.simulate runs the layer rows at it
and the other rows at the core's rtol (the vector rtol); a test that builds its own run
takes it globally (TIGHT).
"""

import math
from dataclasses import replace

import _retired_fixtures as rf
import numpy as np
import pytest
import test_surface as ts
from test_ohmic_layer_speed import (
    AREA_KIN_LAYER,
    LAWS,
    _kin_layer,
    _kin_layer_wave,
    _state_space_reference,
)

from echemlab import deltaep, layers, solution, surface
from echemlab import programme as pg
from echemlab.mechanism import MechanismSpec
from echemlab.params import Electrode, Numerics, Waveform
from echemlab.surface import FARADAY, SurfaceCouple, SurfaceModel, SurfaceSquare

AREA = 7e-6  # m²
EL = Electrode(area_mm2=7.0)
CV = Waveform("CV", -0.4, 0.6, 0.1)
TIGHT = Numerics(rtol=surface.OHMIC_LAYER_RTOL)
CASES = {
    **LAWS,
    "chain-reversible": SurfaceModel(couples=(SurfaceCouple(E0=0.0),
                                              SurfaceCouple(E0=0.3, n=2))),  # fmt: skip
    "frumkin-g1.9": SurfaceModel(couples=(SurfaceCouple(E0=0.1, ks_s=50.0),), gamma=-1.9),
    "square-slow-kh": SurfaceModel(couples=(SurfaceCouple(ks_s=5.0),),
                                   square=SurfaceSquare(ks_s=20.0, kH_ox=1e6, kH_red=1e7)),
}  # fmt: skip


def _fg(model):
    """F·A·Γ (C): the current per unit fraction rate."""
    return FARADAY * AREA * model.Gamma_mol_cm2 * surface.MOL_CM2_TO_MOL_M2


# ---------------------------------------------------------------------- a. the contract
@pytest.mark.parametrize("name", sorted(CASES))
def test_every_layer_law_meets_the_block_contract(name):
    """check_block inside and past the exponent cap: Jacobian = FD (measured ≤ 9e-10),
    nothing outside the pattern (0), identity (≤ 4e-13), current() = evaluate (0),
    ∂i/∂E_eff ≥ 0."""
    blk = layers.SurfaceLayerBlock(CASES[name], AREA, CV)
    rng = np.random.default_rng(3)
    z = blk.initial(0.1, np.zeros(0)) * rng.uniform(0.8, 1.2, blk.size)
    for E in (-0.15, 0.12, 0.5, 4.0):
        err = solution.check_block(blk, 0.0, E, np.zeros(0), z)
        assert err["jacobian"] <= 1e-7, (E, err)
        assert err["outside"] == 0.0 and err["identity"] <= 1e-11, (E, err)
        assert err["current"] <= 1e-13 and err["dcur_dE"] <= 1e-12, (E, err)


@pytest.mark.parametrize("name", sorted(LAWS))
def test_sparse_fill_equals_the_laws_dense_terms(name):
    """The per-transition fill scattered dense equals _LayerLaw.terms()·FΓ (the adapter's
    reference) to round-off, and the jac=False path gives the same rates and current."""
    model = LAWS[name]
    blk = layers.SurfaceLayerBlock(model, AREA, Waveform("CV", -0.5, 0.6, 1.0))
    fg = FARADAY * blk.gamma
    rng = np.random.default_rng(5)
    z = blk.initial(0.1, np.zeros(0)) * rng.uniform(0.9, 1.1, blk.size)
    for E in (-0.15, 0.17, 0.4, 4.0):
        tm = blk.law.terms(0.0, E, surface._NO_SPECIES, z)
        d = solution.dense_terms(blk, 0.0, E, np.zeros(0), z)
        scale = np.max(np.abs(tm.dz_dz))
        np.testing.assert_allclose(d.dz_dz, tm.dz_dz, rtol=0, atol=1e-14 * scale)
        np.testing.assert_allclose(d.dz, tm.dz, rtol=1e-13, atol=1e-14 * np.abs(tm.dz).max())
        np.testing.assert_allclose(d.dz_dE, tm.dz_dE, rtol=1e-13, atol=1e-300)
        np.testing.assert_allclose(d.dcur_dz, fg * tm.dcur_dz, rtol=1e-13, atol=1e-300)
        assert d.current == pytest.approx(fg * tm.current, rel=1e-13, abs=1e-300)
        assert d.dcur_dE == pytest.approx(fg * tm.dcur_dE, rel=1e-13, abs=1e-300)
        rhs = solution.BoundaryTerms(blk.pattern, blk.size)
        blk.evaluate(0.0, E, np.zeros(0), z, rhs, False)
        np.testing.assert_allclose(rhs.dz, tm.dz, rtol=1e-12, atol=1e-12 * np.abs(tm.dz).max())
        assert rhs.current == pytest.approx(fg * tm.current, rel=1e-12, abs=1e-300)


def test_pattern_grows_with_transitions_not_sites_squared():
    """σ(E0') = 0.1 V (a 157-site case): 4 entries per transition, not the dense m² of the
    adapter."""
    model = SurfaceModel(couples=(SurfaceCouple(ks_s=5.0),), sigma_E0_V=0.1)
    blk = layers.SurfaceLayerBlock(model, AREA, CV)
    n_sites = blk.law.n_sites
    assert n_sites >= 150 and blk.size == 2 * n_sites
    assert len(blk.pattern.zz[0]) == 4 * n_sites
    assert solution.check_block(blk, 0.0, 0.05, np.zeros(0), blk.initial(0.0, None))[
        "outside"] == 0.0  # fmt: skip


def test_marcus_block_clamps_outside_its_table():
    """Far past the programme's range (a Kirchhoff bracket can probe 10 V away) a Marcus
    layer keeps its table-edge rates with zero E-slope on both sides instead of raising;
    a pure Marcus couple, so the whole current is clamped."""
    model = SurfaceModel(couples=(SurfaceCouple(E0=0.1, ks_s=5.0, lambda_eV=0.6),))
    blk = layers.SurfaceLayerBlock(model, AREA, CV)
    z = np.array([0.4, 0.6])
    nf = blk.law.nf[0]
    for sign in (1.0, -1.0):
        edge = 0.1 + sign * blk.eta_max / nf
        i_edge = blk.current(0.0, edge, None, z)[0]
        for far in (0.5, 12.0):
            i, di = blk.current(0.0, edge + sign * far, None, z)
            assert i == pytest.approx(i_edge, rel=1e-12) and di == 0.0
            d = solution.dense_terms(blk, 0.0, edge + sign * far, np.zeros(0), z)
            assert d.dcur_dE == 0.0 and not np.any(d.dz_dE)
    inside = solution.check_block(blk, 0.0, 0.5, np.zeros(0), z)
    assert inside["jacobian"] <= 1e-7


def test_reversible_square_is_one_couple_at_its_apparent_e0():
    """A reversible square (every ks and kH infinite) is one couple at E_r, as surface.
    simulate runs it: infinite protonation rates in K0 made the core's Newton matrix
    singular. Against the closed-form reversible path within
    5e-3 of i_p (measured 2.6e-4: Butler–Volmer at REVERSIBLE_KS_S is not Nernst, as in
    test_block_interface's Laviron check, 3.8e-4)."""
    model = SurfaceModel(couples=(SurfaceCouple(E0=-0.1),), square=SurfaceSquare(pH=6.0))
    blk = layers.SurfaceLayerBlock(model, AREA, CV)
    assert blk.size == 2 and blk.law.K0 is None
    assert blk.law.e0[0] == pytest.approx(surface.square_apparent_E0(model), abs=1e-15)
    t = np.linspace(0.0, surface.duration(CV), 2001)
    ref = surface.simulate(model, AREA, CV, t_eval=t)
    got = layers.simulate(model, AREA, CV, t_eval=t)
    assert np.max(np.abs(got.current - ref.current)) <= 5e-3 * np.max(np.abs(ref.current))


def test_block_refuses_films_and_takes_the_phase_law():
    """Finite films are not layer blocks; Frumkin g > 2 (the phase law) is."""
    with pytest.raises(ValueError, match="film"):
        layers.SurfaceLayerBlock(SurfaceModel(couples=(SurfaceCouple(ks_s=5.0),),
                                              tau_film_s=0.1), AREA, CV)  # fmt: skip
    blk = layers.SurfaceLayerBlock(SurfaceModel(couples=(SurfaceCouple(ks_s=5.0),), gamma=-3.0),
                                   AREA, CV)  # fmt: skip
    assert blk.phase and blk.size == 2


@pytest.mark.parametrize("name", ["single", "frumkin-g1.9", "square"])
def test_breakpoints_are_the_step_pieces(name):
    """breakpoints(t0, t1, E0, slope) hold surface._step_pieces' cuts, and each piece takes
    the step limit of the step piece it lies in (graded near the attractive Frumkin centre
    at g = 1.9); the stiffness cuts only split pieces; a hold is not split."""
    model = CASES[name]
    blk = layers.SurfaceLayerBlock(model, AREA, CV)
    for t0, t1, e0, slope in surface._segments(CV):
        times, max_step = blk.breakpoints(t0, t1, e0, slope)
        pieces = surface._step_pieces(blk.model, t0, t1, e0, slope)
        assert {p[0] for p in pieces[1:]} <= set(times)
        mids = 0.5 * (np.r_[t0, times] + np.r_[times, t1])
        want = [next(p[2] for p in pieces if p[0] <= mid < p[1]) for mid in mids]
        assert list(max_step) == want
        assert np.all((times > t0) & (times < t1)) and len(max_step) == len(times) + 1
        assert np.all(np.diff(times) > 0)
    if name == "frumkin-g1.9":
        assert len(max_step) > 5  # graded shells around the centre
    times, max_step = blk.breakpoints(0.0, 1.0, 0.2, 0.0)
    assert times.size == 0 and list(max_step) == [np.inf]


def test_reversible_couple_is_butler_volmer_at_reversible_ks():
    """ks = inf runs as REVERSIBLE_KS_S (mixed models' rule), and the block's
    rtol is OHMIC_LAYER_RTOL behind R_u only."""
    blk = layers.SurfaceLayerBlock(CASES["chain-reversible"], AREA, CV)
    assert list(blk.law.ks) == [layers.REVERSIBLE_KS_S] * 2
    assert blk.rtol() is None
    ohmic = layers.SurfaceLayerBlock(replace(LAWS["single"], Ru_ohm=50.0), AREA, CV)
    assert ohmic.rtol() == surface.OHMIC_LAYER_RTOL


# ---------------------------------------------------------------------- b. the earlier paths
J_CASES = ["single", "chain-marcus", "dispersion", "frumkin", "square", "frumkin-g1.9"]


@pytest.mark.parametrize("ru", [0.0, 200.0])
@pytest.mark.parametrize("name", J_CASES)
def test_core_matches_the_path_it_replaces(monkeypatch, name, ru):
    """R_u = 0 (≤ 3e-6 of i_p; measured ≤ 6e-7) and behind 200 Ω and 1 µF (≤ 1e-5;
    measured ≤ 2e-8), averaged currents on the same grid. The reference is the earlier
    path (surface._on_core bypassed: surface.simulate routes to the block). The square at
    R_u = 0 is no longer run by a separate path: its curve is frozen at
    KINETIC_RTOL 1e-10 on surface.simulate's default output times (tests/_retired_fixtures.py,
    case layer_square_r0), and the core runs on those times."""
    model = replace(CASES[name], Ru_ohm=ru)
    cdl = 1e-6 if ru else 0.0
    if name == "square" and ru == 0:
        case = rf.CASES["layer_square_r0"]
        assert (case.model, case.area_m2, case.wave) == (model, AREA, CV) and not case.Cdl_F
        t = rf.read("layer_square_r0")[1]["time_s"].to_numpy()
        got = layers.simulate(model, AREA, CV, t_eval=t)
        np.testing.assert_array_equal(got.time, t)
        assert rf.compare("layer_square_r0", got.current, 3e-6) <= 3e-6
        return
    t = np.linspace(0.0, surface.duration(CV), 2001)
    monkeypatch.setattr(surface, "_on_core", lambda *a: False)
    ref = surface.simulate(model, AREA, CV, t_eval=t, Cdl_F=cdl)
    monkeypatch.undo()
    assert "ohmic_drop" not in ref.metadata  # the full ohmic path, not the negligible shortcut
    got = layers.simulate(model, AREA, CV, t_eval=t, Cdl_F=cdl)
    ip = np.max(np.abs(ref.current))
    assert np.max(np.abs(got.current - ref.current)) <= (3e-6 if ru == 0 else 1e-5) * ip


# ------------------------------------------------- c. closed forms and references (e1-e8)
def _via_core(monkeypatch):
    """surface.simulate routed to the block for every layer the block takes (reversible
    couples at REVERSIBLE_KS_S included), the rest unchanged (a CPE goes through
    surface.simulate's own dispatch, which routes it behind R_u); returns the
    routed count."""
    real = surface.simulate
    routed = [0]

    def sim(model, area_m2, wave, t_eval=None, points_per_volt=2000, Cdl_F=0.0, cpe=None):
        if (cpe is not None or model.tau_film_s is not None or surface._on_phase_path(model)
                or (model.has_interactions and model.g > surface.G_MAX)):  # fmt: skip
            return real(model, area_m2, wave, t_eval, points_per_volt, Cdl_F, cpe)
        if t_eval is None:
            n = max(int(points_per_volt * wave.travel_V), 50) + 1
            t_eval = np.linspace(0.0, surface.duration(wave), n)
        routed[0] += 1
        return layers.simulate(model, area_m2, wave, t_eval=t_eval, Cdl_F=Cdl_F)

    monkeypatch.setattr(surface, "simulate", sim)
    return routed


@pytest.mark.parametrize("g", [-1.0, 1.0, 1.5])
def test_e1_frumkin_peak_through_the_core(monkeypatch, g):
    """Laviron 1974 eqs. (15), (18), (19) (test_surface's assertions: Ψ_p 1e-3, width
    0.2 mV, no shift) on the block at REVERSIBLE_KS_S."""
    routed = _via_core(monkeypatch)
    ts.test_frumkin_peak_height_and_width(g)
    ts.test_frumkin_shift()
    assert routed[0] == 2


@pytest.mark.slow
def test_e2_laviron_table_1_through_the_core(monkeypatch):
    """n·ΔE_p(1/m) within 0.5 mV of Laviron 1979 Table 1 (test_deltaep's check).
    deltaep.surface_curve is lru_cached: emptied before (a curve another test left in this
    worker would bypass the routing: routed 0, seen under -n 4) and after (the core's curve
    must not stand in for the shipped path's in a later test)."""
    import test_deltaep

    routed = _via_core(monkeypatch)
    deltaep.surface_curve.cache_clear()
    try:
        test_deltaep.test_surface_curve_reproduces_laviron_table_1()
    finally:
        deltaep.surface_curve.cache_clear()
    assert routed[0] == len(deltaep.INV_M_LOG10)


@pytest.mark.slow
@pytest.mark.parametrize("lam, mu", [(0.0005, 0.01), (0.05, 0.0075), (0.1, 0.01)])
def test_e3_roullier_laviron_table_2_through_the_core(monkeypatch, lam, mu):
    """ΔE_p of a reversible layer behind R_u and C_dl within Roullier & Laviron's
    Table 2 ±0.3 mV (test_surface's check), the block at REVERSIBLE_KS_S."""
    routed = _via_core(monkeypatch)
    ts.test_ohmic_peak_separation_matches_roullier_laviron_table2(lam, mu)
    assert routed[0] == 1


def test_e1_layer_on_a_large_sphere_equals_planar():
    """For the layer block: at r₀ = 1 m the sphere's
    current per unit area equals the planar one to 1e-10 (blocks are geometry-blind)."""
    model = SurfaceModel(couples=(SurfaceCouple(E0=0.1, ks_s=20.0),), gamma=-1.0)
    out = []
    for el in (EL, Electrode(geometry="sphere", radius_um=1e6)):
        blk = layers.SurfaceLayerBlock(model, el.area_m2, CV)
        res = solution.simulate(MechanismSpec("layer", (), ()), el, CV, boundary=blk)
        out.append(res.current / el.area_m2)
    assert np.max(np.abs(out[1] - out[0])) <= 1e-10 * np.max(np.abs(out[0]))


def _sampled_core(model, wave, times, cdl=0.0):
    """Sampled current (A) of the core with the block, on ts.AREA."""
    res = layers.simulate(model, ts.AREA, wave, t_eval=times, Cdl_F=cdl, average=False)
    return res.current


@pytest.mark.parametrize("ks, alpha", [(5.0, 0.5), (0.5, 0.3)])
def test_e3_kinetic_layer_behind_ru_matches_an_independent_kirchhoff_ode(ks, alpha):
    """Behind 200 Ω and 0.2 µF at 5 V/s: ≤ 1e-6 of i_p of test_surface's Kirchhoff ODE
    in (x_O, E_eff) (the full ohmic path's own bound)."""
    model = SurfaceModel(couples=(SurfaceCouple(ks_s=ks, alpha=alpha),), Ru_ohm=200.0)
    wave = Waveform("CV", -0.5, 0.5, 5.0)
    times = np.linspace(0.0, surface.duration(wave), 161)[1:]
    ref = ts._ohmic_reference(model, wave, times, 2e-7)
    got = _sampled_core(model, wave, times, 2e-7)
    assert np.max(np.abs(got - ref)) / np.abs(ref).max() < 1e-6


@pytest.mark.slow
def test_e5_kinetic_layer_through_the_core_is_accurate_and_cheap(monkeypatch):
    """The kinetic layer (k_s 0.1, 10, 1000 s⁻¹ at 0.01-0.1 V/s, 200 Ω, C_dl 0)
    within 2e-7 of i_p of the state-space reference (measured ≤ 7.4e-8) and ≤ 40 k RHS per
    CV (measured 9.0-17.6 k). The 0.5 s wall is recorded, not asserted (0.47-0.96 s on
    an Apple M2, kirchhoff_root's Python loop)."""
    count = [0]
    real = solution.solve_ivp

    def spy(*a, **kw):
        sol = real(*a, **kw)
        count[0] += sol.nfev
        return sol

    monkeypatch.setattr(solution, "solve_ivp", spy)
    for ks, v in ((0.1, 0.01), (10.0, 0.03), (1e3, 0.1)):
        model, wave = _kin_layer(ks), _kin_layer_wave(v)
        t = np.linspace(0.0, surface.duration(wave), int(2000 * wave.travel_V) + 1)
        count[0] = 0
        got = layers.simulate(model, AREA_KIN_LAYER, wave, t_eval=t)
        assert count[0] <= 40_000, (ks, v, count[0])
        ref = _state_space_reference(model, AREA_KIN_LAYER, wave, t)
        assert np.max(np.abs(got.current - ref)) / np.max(np.abs(ref)) < 2e-7, (ks, v)


def test_e6_marcus_layer_matches_an_independent_ode_with_quad_rates():
    """λ = 0.3 eV at 10 V/s against test_surface's quad-rate ODE, ≤ 1e-6 of i_p."""
    model = ts._marcus(0.3)
    times = np.linspace(0.0, surface.duration(ts.MARCUS_WAVE), 81)[1:-1]
    got = _sampled_core(model, ts.MARCUS_WAVE, times) / (
        FARADAY * ts.AREA * ts.GAMMA * surface.MOL_CM2_TO_MOL_M2
    )
    ref = ts._marcus_reference(model, ts.MARCUS_WAVE, times)
    assert np.max(np.abs(got - ref)) / np.abs(ref).max() < 1e-6


@pytest.mark.parametrize("name", list(ts.SQUARE_SLOW))
def test_e7_square_matches_laviron_population_ode(name):
    """The kinetic square (slow protonations) over two cycles against Laviron eqs.
    (10)-(15) integrated in test_surface, ≤ 1e-6 of i_p."""
    model = ts.SQUARE_SLOW[name]
    wave = replace(ts.SQ_WAVE, n_cycles=2)
    times = np.linspace(0.0, surface.duration(wave), 401)
    ref = ts._square_reference(model, wave, times) * FARADAY * ts.AREA * ts.GAMMA * 1e4
    got = _sampled_core(model, wave, times)
    assert np.max(np.abs(got - ref)) < 1e-6 * np.max(np.abs(ref))


@pytest.mark.slow
def test_e8_kinetic_dispersion_matches_the_population_ode():
    """σ(E0') = 40 mV, ks = 5 s⁻¹, against test_surface's 241-site population ODE,
    ≤ 2e-5 of i_p (its own bound: the block's site grid is surface's, coarser)."""
    model = SurfaceModel(couples=(SurfaceCouple(ks_s=5.0),), Gamma_mol_cm2=ts.GAMMA,
                         sigma_E0_V=0.04)  # fmt: skip
    wave = Waveform("CV", -0.4, 0.4, ts.V)
    times = np.linspace(0, surface.duration(wave), 201)
    shifts = np.linspace(-6 * 0.04, 6 * 0.04, 241)
    w = np.exp(-0.5 * (shifts / 0.04) ** 2)
    ref = ts._population_reference(model, wave, times, (shifts, w / w.sum()))
    got = _sampled_core(model, wave, times) / (FARADAY * ts.AREA * ts.GAMMA * 1e4)
    assert np.max(np.abs(got - ref)) < 2e-5 * np.max(np.abs(ref))


# ---------------------------------------------------------------------- d. Jacobian, E_eff, bins
REDUCED = {
    "chain": SurfaceModel(couples=(SurfaceCouple(E0=0.0, ks_s=20.0),
                                   SurfaceCouple(E0=0.25, ks_s=5.0, n=2, alpha=0.4)),
                          Gamma_mol_cm2=1e-9, Ru_ohm=500.0),
    "square": SurfaceModel(couples=(SurfaceCouple(ks_s=5.0),), Gamma_mol_cm2=1e-9,
                           square=SurfaceSquare(ks_s=20.0, kH_ox=1e6, kH_red=1e7),
                           Ru_ohm=500.0),
}  # fmt: skip


@pytest.mark.parametrize("name", sorted(REDUCED))
def test_reduced_jacobian_at_cdl_zero_matches_finite_differences(monkeypatch, name):
    """At C_dl = 0 behind R_u the core's analytic Jacobian of the reduced system,
    f_y + f_E·G_y with G_y = −(∂i_F/∂y)/(1/R_u + ∂i_F/∂E_eff), equals central differences
    of its reduced RHS (E_eff re-solved by the Kirchhoff root at every perturbed state) on
    a multi-state layer, at 12 states per leg across the wave: entrywise against each
    row's largest entry ≤ 1e-6 (measured worst 3.3e-9 chain, 6.7e-10 square). The step
    moves E_eff by ~1 µV (h = min(1e-6, 1e-6 V/|∂E_eff/∂z|)): a fixed 1e-6 on a state at
    1e-24 moves it by volts and measures the nonlinearity, not the slope. The rank-one
    term is not negligible here (≥ 0.1 of f_y; measured 1.1 chain, 0.26 square), so a
    missing G_y would fail."""
    model = REDUCED[name]
    blk = layers.SurfaceLayerBlock(model, AREA, CV)
    caught = []
    real = solution.solve_ivp

    def spy(fun, span, y0, **kw):
        sol = real(fun, span, y0, **kw)
        caught.append((fun, kw["jac"], kw["args"], sol))
        return sol

    monkeypatch.setattr(solution, "solve_ivp", spy)
    monkeypatch.setattr(solution, "KIRCHHOFF_ROW", "root")  # the root's reduced system
    spec = MechanismSpec("layer", (), (), Ru_ohm=model.Ru_ohm)
    res = solution.simulate(spec, EL, CV, numerics=TIGHT, boundary=blk, charge=True)
    assert res.metadata["kirchhoff"] == "root"
    m, worst, rank_one = blk.size, 0.0, 0.0
    for fun, jac, args, sol in caught:
        for k in np.linspace(0, sol.t.size - 1, 12).astype(int):
            t, y = sol.t[k], sol.y[:, k]
            e_app = args[0] + args[2] * (t - args[1])

            def total(x, z=y[:m], t=t):
                i, di = blk.current(t, x, None, z)
                return AREA * i, AREA * di

            x, _ = solution.kirchhoff_root(total, e_app, model.Ru_ohm)
            d = solution.dense_terms(blk, t, x, np.zeros(0), y[:m])
            g_y = -AREA * d.dcur_dz / (1.0 / model.Ru_ohm + AREA * d.dcur_dE)
            rank_one = max(rank_one, np.max(np.abs(np.outer(d.dz_dE, g_y)))
                           / np.max(np.abs(d.dz_dz)))  # fmt: skip
            J = jac(t, y, *args).toarray()[:, :m]
            fd = np.empty_like(J)
            for c in range(m):
                h = min(1e-6, 1e-6 / (abs(g_y[c]) + 1e-300))
                yp, ym = y.copy(), y.copy()
                yp[c] += h
                ym[c] -= h
                fd[:, c] = (fun(t, yp, *args) - fun(t, ym, *args)) / (2 * h)
            scale = np.max(np.abs(fd), axis=1, keepdims=True) + 1e-300
            worst = max(worst, float(np.max(np.abs(J - fd) / scale)))
    assert worst <= 1e-6, worst
    assert rank_one >= 0.1, rank_one


def test_e_eff_is_continuous_at_every_staircase_step():
    """A layer behind R_u = 1 kΩ, C_dl = 1 µF on a 10 mV
    staircase. E_eff at each step's end (left limit, out_legs) equals E_eff at the next
    step's start to round-off (measured 7e-18 V), so u = E − E_eff jumps by ΔE; after
    the step, total − faradaic follows (E_n − E_eff(t_n))/R_u·e^(−(t−t_n)/R_uC_dl) within
    1e-2 of ΔE/R_u (measured 4.9e-3, the layer's faradaic current being 6.5e-3 of it).
    With C_dl = 0, E_eff is the root at each step: no charging current at all, and
    u stays R_u·i_F (no jump)."""
    model = SurfaceModel(couples=(SurfaceCouple(E0=0.1, ks_s=1.0),), Gamma_mol_cm2=1e-11,
                         Ru_ohm=1000.0)  # fmt: skip
    prog = pg.staircase(Waveform("CV", 0.0, 0.2, 0.1), 0.01)
    ru, cdl, step = 1000.0, 1e-6, 0.01
    rc = ru * cdl
    blk = layers.SurfaceLayerBlock(model, AREA, prog)
    spec = MechanismSpec("layer", (), (), Ru_ohm=ru)
    legs = prog.legs
    t_n = np.array([leg.t0 for leg in legs[1:]])
    after = np.array([[leg.t0 + k * rc for k in (1, 2, 4)] for leg in legs[1:]]).ravel()
    t = np.sort(np.concatenate([[0.0], t_n, after]))
    at = np.isin(t, t_n)
    left = prog.leg_of(t)
    left[at] -= 1  # each step time read as the end of the leg before it
    jumps = np.array([legs[k].E0 - legs[k - 1].E0 for k in range(1, len(legs))])
    for c in (cdl, 0.0):
        run = dict(t_eval=t, Cdl_F=c, numerics=TIGHT, boundary=blk, charge=True)
        a = solution.simulate(spec, EL, prog, out_legs=left, **run)
        b = solution.simulate(spec, EL, prog, **run)
        du = (b.potential - b.potential_eff)[at] - (a.potential - a.potential_eff)[at]
        charging = b.current - b.current_faradaic
        if c:
            assert np.max(np.abs(b.potential_eff[at] - a.potential_eff[at])) <= 1e-15
            np.testing.assert_allclose(du, jumps, rtol=0, atol=1e-15)
            assert np.max(np.abs(b.current_faradaic)) <= 1e-2 * step / ru
            for leg in legs[1:]:
                e0 = b.potential_eff[t == leg.t0][0]
                sel = (t >= leg.t0) & (t <= leg.t0 + 4.5 * rc)
                ref = (leg.E0 - e0) / ru * np.exp(-(t[sel] - leg.t0) / rc)
                assert np.max(np.abs(charging[sel] - ref)) <= 1e-2 * step / ru
        else:
            assert np.max(np.abs(charging)) == 0.0
            assert np.max(np.abs(du)) <= 1e-2 * step  # u = R_u·i_F, not ΔE
            assert np.max(np.abs(b.current[at])) <= 1e-2 * step / ru  # no spike


@pytest.mark.slow
@pytest.mark.parametrize("bin_V", [1e-3, 1e-4])
def test_averaged_current_on_short_bins_late_in_a_cv(bin_V):
    """Δq_F/Δt is not accurate by construction. Three cycles of a kinetic layer
    (k_s 5 s⁻¹, α 0.4; 6 FAΓ passed by the last cycle) on bins of 1 and 0.1 mV against
    the interval average of an independent Laviron ODE (Radau, rtol 1e-13): ≤ 1e-5 of i_p
    in the last cycle (measured 1.8e-7, 8.1e-7), i.e. ≤ 1e-5·i_p·Δt of charge per window
    (≤ 2e-9 FAΓ measured at 1 mV)."""
    model = SurfaceModel(couples=(SurfaceCouple(E0=0.1, ks_s=5.0, alpha=0.4),),
                         Gamma_mol_cm2=1e-10)  # fmt: skip
    wave = Waveform("CV", -0.3, 0.5, 0.1, n_cycles=3)
    end = surface.duration(wave)
    dt = bin_V / wave.scan_rate_V_s
    t = np.arange(0.0, end + dt / 2, dt)
    t = t[t <= end]
    ref = _fg(model) * surface._interval_average(t, _laviron_theta(model, wave), wave)
    got = layers.simulate(model, AREA, wave, t_eval=t).current
    late = t > 2 * end / 3
    ip = np.max(np.abs(ref))
    assert np.max(np.abs(got - ref)[late]) <= 1e-5 * ip


def _laviron_theta(model, wave):
    """θ_O(t) of one Butler–Volmer couple (Laviron 1979 eq. 3), written here: Radau at
    rtol 1e-13 per leg, dense output."""
    c = model.couples[0]
    f = FARADAY / (surface.GAS_CONSTANT * model.T_K)

    def rhs(t, y, e0, t0, s):
        eta = f * (e0 + s * (t - t0) - c.E0)
        return [c.ks_s * ((1 - y[0]) * math.exp((1 - c.alpha) * eta)
                          - y[0] * math.exp(-c.alpha * eta))]  # fmt: skip

    runs, y0 = [], [1.0 / (1.0 + math.exp(-f * (wave.E_start - c.E0)))]
    for t0, t1, e0, s in surface._segments(wave):
        sol = solution.solve_ivp(rhs, (t0, t1), y0, method="Radau", rtol=1e-13, atol=1e-16,
                                 args=(e0, t0, s), dense_output=True)  # fmt: skip
        assert sol.success
        runs.append((t0, sol.sol))
        y0 = sol.y[:, -1]
    starts = np.array([r[0] for r in runs])

    def theta(tq):
        idx = np.clip(np.searchsorted(starts, tq, side="right") - 1, 0, len(runs) - 1)
        out = np.empty(tq.size)
        for j in np.unique(idx):
            out[idx == j] = runs[j][1](tq[idx == j])[0]
        return out

    return theta
