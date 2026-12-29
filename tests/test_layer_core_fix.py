"""The layer core far past E⁰, and the deviation block at R_u 0.

Checked here, the routing switch off throughout (layers.simulate is called directly and
surface.simulate is the old path, the reference):

a. wide windows: a fast couple (k_s 1e6, n = 2 or α = 0.1) held 2 V past E⁰ hung
   on the core (Newton at the rounding floor, the integrator's rounding-floor rule); now
   each finishes at once, with and without R_u, with no current;
b. ±2 V CVs without R_u agree with the old path within J2 (3e-6 of i_p): k_s 1e6 with
   n = 1, 2 and α = 0.1 (spikes of up to 10 i_p came from the rate law's ks·e^60 against
   the atol on the minor fraction: the rate cap), and k_s 1e-3 at 1 mV/s, whose minor
   fraction stayed 1e-14 where it is 2.5e-4 (a Jacobian from 10¹² times stiffer: the
   stiffness cuts); behind 200 Ω the ±2 V CVs at k_s 1e6 now finish (the old path fails)
   with the whole charge and no spike, and k_s 1e-3 agrees with the old path at R_u 0
   (the drop is ~0.1 µV);
c. the two block mechanisms: the stiffness cuts (where, how far apart) and the rate cap
   (equilibrium ratio exact, cap never below k_s);
d. the deviation block (DeviationLayerBlock): the frozen contract (check_block: Jacobian
   and current identity) on Langmuir, chain, dispersion, Marcus and the square;
   electrons and content of x = u + x_eq(e_r); the reference's slope at a vertex; a
   potential jump; which block make_block picks;
e. J2 with the deviation block: k_s 1e2 to 1e6 s⁻¹ and the fast square within 3e-6 of
   i_p of the old path (the absolute block was 6e-6 to 1.1e-4); one output time.
"""

import math
from dataclasses import replace

import numpy as np
import pytest

from echemlab import integrators, layers, solution, surface
from echemlab.mechanism import MechanismSpec
from echemlab.params import Acquisition, Electrode, Pulse, Waveform
from echemlab.programme import Leg, Programme
from echemlab.surface import FARADAY, SurfaceCouple, SurfaceModel, SurfaceSquare

AREA = 1e-6  # m²
GAMMA = 1e-10  # mol cm⁻²
J2_BOUND = 3e-6  # of i_p: agreement with the old path at R_u 0
J3_BOUND = 1e-5  # of i_p: agreement with the old path behind R_u
V = 0.1


def _fast(ru=0.0, ks=1e6, **kw):
    """One couple at Γ 1e-10 mol cm⁻², `kw` the couple's n or α."""
    return SurfaceModel(couples=(SurfaceCouple(ks_s=ks, **kw),), Gamma_mol_cm2=GAMMA,
                        Ru_ohm=ru)  # fmt: skip


def _grid(wave, per_volt=500):
    """Output times, `per_volt` per volt of travel."""
    return np.linspace(0.0, surface.duration(wave), int(per_volt * wave.travel_V) + 1)


# ---------------------------------------------------------------------- a. holds past E⁰
@pytest.mark.parametrize("ru", [0.0, 200.0])
@pytest.mark.parametrize("kw", [{"n": 2}, {"alpha": 0.1}], ids=["n2", "alpha0.1"])
@pytest.mark.parametrize("window", [(1.9, 2.1), (-2.1, -1.9)], ids=["anodic", "cathodic"])
def test_a_fast_couple_held_two_volts_out_finishes_with_no_current(ru, kw, window):
    """The hang (> 60 s): finite, no current (Nernst), in well under a second."""
    wave = Waveform("CV", *window, V)
    res = layers.simulate(_fast(ru, **kw), AREA, wave, t_eval=_grid(wave))
    n = kw.get("n", 1)
    scale = n * n * FARADAY**2 * AREA * V * GAMMA * 1e4 / (4 * surface.GAS_CONSTANT * 298.15)
    assert np.all(np.isfinite(res.current))
    assert np.max(np.abs(res.current)) < 1e-12 * scale
    assert res.metadata["integrator"]["nfev"] < 5000


def test_newton_counts_an_increment_at_the_rounding_floor_as_converged():
    """Change 6 alone: x_O = 1 with the minor x_R at e^-148 and k_ox 1e32 s⁻¹. Newton's
    second increment is rounding (x_O + Z loses Z), its rate ≈ 1 failed upstream's test
    and the step fell to 1e-12 s; with the floor 4 s take a few dozen evaluations."""
    ox, red = 1.142e32, 6.674e-33

    def f(t, x):
        rate = ox * x[0] - red * x[1]
        return np.array([-rate, rate])

    def jac(t, x):
        return np.array([[-ox, red], [ox, -red]])

    x0 = np.array([red / (ox + red), ox / (ox + red)])
    sol = solution.solve_ivp(f, (0.0, 4.0), x0, method=integrators.MassMatrixRadau, jac=jac,
                             rtol=1e-8, atol=1e-11)  # fmt: skip
    assert sol.success and sol.nfev < 200
    assert integrators.NEWTON_ROUNDING_FLOOR == np.finfo(float).eps


def test_a_stiffness_collapsing_inside_one_step_is_not_floor_converged():
    """y' = 1 - 1e30·e^(-t/1e-12)·y, first step 1 s. The step-start
    Jacobian makes every increment ~1e-30; the rounding-floor rule's residual check refuses it, so
    the solver resolves the collapse and y(1) = 1."""

    def f(t, y):
        return 1.0 - 1e30 * np.exp(-t / 1e-12) * y

    def jac(t, y):
        return np.array([[-1e30 * np.exp(-t / 1e-12)]])

    sol = solution.solve_ivp(f, (0.0, 1.0), np.zeros(1), method=integrators.MassMatrixRadau,
                             jac=jac, first_step=1.0, rtol=1e-8, atol=1e-6)  # fmt: skip
    assert sol.success and sol.y[0, -1] == pytest.approx(1.0, abs=1e-6)
    # the same ODE with a mass 1e-12 (residual per unit of mass), and a stiffness 1e200
    # whose increments underflow to 0 (no fall-through to dW_norm == 0)
    for k, c in ((1e30, 1e-12), (1e200, 1.0)):
        sol = solution.solve_ivp(
            lambda t, y, k=k, c=c: c * (1.0 - k * np.exp(-t / 1e-12) * y), (0.0, 1.0),
            np.zeros(1), method=integrators.MassMatrixRadau, mass=[c],
            jac=lambda t, y, k=k, c=c: np.array([[-c * k * np.exp(-t / 1e-12)]]),
            first_step=1.0, rtol=1e-8, atol=1e-6)  # fmt: skip
        assert sol.success and sol.y[0, -1] == pytest.approx(1.0, abs=1e-6)


def test_an_increment_at_the_floor_under_a_stale_jacobian_is_not_accepted():
    """y' = 1 with a first Jacobian of -1e30 (later 0). Every Newton
    increment is then ~1e-30, under the floor. The first step runs on that (current)
    Jacobian; after it, accepted as is, y stayed near 0. The floor refreshes the Jacobian
    first, so y(1) = 1 but for the first step's 1e-4."""
    calls = []

    def jac(t, y):
        calls.append(t)
        return np.array([[-1e30 if len(calls) == 1 else 0.0]])

    sol = solution.solve_ivp(lambda t, y: np.ones(1), (0.0, 1.0), np.zeros(1),
                             method=integrators.MassMatrixRadau, jac=jac, rtol=1e-8,
                             atol=1e-6)  # fmt: skip
    assert sol.success and sol.y[0, -1] == pytest.approx(1.0, abs=1e-3)
    assert len(calls) >= 2


def test_no_rate_cap_on_a_programme_with_a_jump():
    """A jump's transient decays at the full rate: the cap stays EXP_CAP,
    and the relaxation after -0.8 → +0.8 V at k_s 1e6 (τ ~ 1.7e-13 s) is the analytic
    exponential of the two-state law."""
    jump = 1e-3
    prog = Programme((Leg(0.0, jump, -0.8, 0.0), Leg(jump, 1.0, 0.8, 0.0)), E_start=-0.8)
    blk = layers.SurfaceLayerBlock(_fast(), AREA, prog)
    assert np.all(blk.law.cap == surface.EXP_CAP)
    t = jump + np.array([0.5, 1.0, 2.0, 4.0]) * 1.7e-13
    t = np.r_[0.0, jump * 0.5, t, 0.5]
    sim = solution.simulate(
        MechanismSpec("surface layer", (), ()),
        Electrode(area_mm2=AREA * 1e6),
        prog,
        t_eval=t,
        boundary=blk,
    )
    ox, red = blk.law._factors(0.8, np.zeros((2, 1)))[:2]
    lam = float(ox[0, 0] + red[0, 0])
    x0, x_inf = blk.law.initial(-0.8)[1], float(ox[0, 0]) / lam
    want = x_inf + (x0 - x_inf) * np.exp(-lam * (t[2:-1] - jump))
    np.testing.assert_allclose(sim.boundary_states[2:-1, 1], want, atol=1e-6)


# ---------------------------------------------------------------------- b. ±2 V CVs
@pytest.mark.parametrize("kw", [{}, {"n": 2}, {"alpha": 0.1}], ids=["n1", "n2", "alpha0.1"])
def test_a_two_volt_cv_of_a_fast_couple_at_ru0_is_the_old_paths(kw):
    """k_s 1e6, ±2 V at 0.1 V/s, R_u 0: within J2 of the old path (spikes of 0.5-10 i_p
    and ~1e-4 of i_p before the rate cap and the deviation block)."""
    wave = Waveform("CV", -2.0, 2.0, V)
    t = _grid(wave)
    model = _fast(**kw)
    old = surface.simulate(model, AREA, wave, t_eval=t).current
    new = layers.simulate(model, AREA, wave, t_eval=t).current
    assert np.max(np.abs(new - old)) <= J2_BOUND * np.max(np.abs(old))


def _slow_cv():
    """k_s 1e-3 s⁻¹ from -2 V to +2 V and back at 1 mV/s."""
    return _fast(ks=1e-3), Waveform("CV", -2.0, 2.0, 1e-3)


def test_a_slow_couple_swept_from_far_out_tracks_its_foot():
    """k_s 1e-3, ±2 V at 1 mV/s, R_u 0: the stiffness cuts refresh the Jacobian; without
    them x_O stayed at 1e-14 and the foot of the wave was missing (3.5e-3 of i_p)."""
    model, wave = _slow_cv()
    t = _grid(wave)
    old = surface.simulate(model, AREA, wave, t_eval=t).current
    new = layers.simulate(model, AREA, wave, t_eval=t).current
    assert np.max(np.abs(new - old)) <= J2_BOUND * np.max(np.abs(old))


def test_the_slow_couple_behind_ru_is_the_old_path_without_it():
    """Behind 200 Ω the drop is i·R_u ~ 0.1 µV, so the R_u = 0 old path is the reference
    (the old path behind R_u fails on this window: 'Required step size')."""
    model, wave = _slow_cv()
    t = _grid(wave)
    old = surface.simulate(model, AREA, wave, t_eval=t).current
    behind = SurfaceModel(couples=model.couples, Gamma_mol_cm2=GAMMA, Ru_ohm=200.0)
    new = layers.simulate(behind, AREA, wave, t_eval=t).current
    assert np.max(np.abs(new - old)) <= J3_BOUND * np.max(np.abs(old))


@pytest.mark.parametrize("kw", [{"n": 2}, {"alpha": 0.1}], ids=["n2", "alpha0.1"])
def test_a_two_volt_cv_of_a_fast_couple_behind_ru_finishes_whole(kw):
    """Behind 200 Ω, k_s 1e6, ±2 V: the core finishes (the old path fails there), passes
    nFAΓ on the forward sweep and never exceeds the R_u = 0 peak (no spike)."""
    wave = Waveform("CV", -2.0, 2.0, V)
    t = _grid(wave)
    res = layers.simulate(_fast(200.0, **kw), AREA, wave, t_eval=t)
    ref = layers.simulate(_fast(**kw), AREA, wave, t_eval=t).current
    half = len(t) // 2
    q = np.trapezoid(res.current[:half], t[:half])
    assert q == pytest.approx(kw.get("n", 1) * FARADAY * AREA * GAMMA * 1e4, rel=2e-3)
    assert np.max(np.abs(res.current)) <= 1.001 * np.max(np.abs(ref))


# ---------------------------------------------------------------------- c. block mechanisms
def test_stiffness_cuts_fall_where_a_stiff_rate_falls():
    """k_s 1e-3 swept from -2 V: cuts on the way to E⁰ (where k_red falls), no more than
    JAC_REFRESH_LOG/((1 - α)·f) apart, none on the way out past one grid step; a hold is
    not cut."""
    model, wave = _slow_cv()
    blk = layers.SurfaceLayerBlock(model, AREA, wave)
    f = FARADAY / (surface.GAS_CONSTANT * model.T_K)
    d_e = layers.JAC_REFRESH_LOG / (0.5 * f)
    times, steps = blk.breakpoints(0.0, 4000.0, -2.0, 1e-3)
    e_cut = -2.0 + 1e-3 * times
    assert times.size >= 5 and np.all(e_cut < d_e)  # towards E⁰ = 0 only
    assert np.max(np.diff(e_cut)) <= d_e * (1 + 1e-9)
    # α 0.1: the actual exponent decides where a rate is capped or falls (the
    # bound max(α, 1 - α) dropped cuts and let the rate fall by 200 between two)
    fast = layers.SurfaceLayerBlock(_fast(alpha=0.1), AREA, wave)
    cuts_f, _ = fast.breakpoints(0.0, 4000.0, -2.0, 1e-3)
    e = np.r_[-2.0, -2.0 + 1e-3 * cuts_f]
    law = fast.law
    e = np.r_[e[e < 0.0], 0.0]  # the falling side up to E⁰ = 0, stiff at k_s 1e6
    assert e.size > 5
    ox, red = law._factors(e, np.full((2, e.size), 0.5))[:2]
    lnk = np.log(ox[0] + red[0])
    assert np.all(-np.diff(lnk) <= layers.JAC_REFRESH_LOG + 1e-9)
    # Marcus (λ 2 eV, k_s 1, ±4 V at 1 mV/s): the law's own rates, not BV's
    marcus = SurfaceModel(couples=(SurfaceCouple(ks_s=1.0, lambda_eV=2.0),))
    mw = Waveform("CV", -4.0, 4.0, 1e-3)
    mb = layers.SurfaceLayerBlock(marcus, AREA, mw)
    cuts_m, _ = mb.breakpoints(0.0, 8000.0, -4.0, 1e-3)
    e = np.r_[-4.0, -4.0 + 1e-3 * cuts_m]
    e = np.r_[e[e < 0.0], 0.0]
    ox, red = mb.law._factors(e, np.full((2, e.size), 0.5))[:2]
    rate = ox[0] + red[0]
    stiff = rate[:-1] * 8000.0 > 1.0
    assert np.all((-np.diff(np.log(rate)))[stiff] <= layers.JAC_REFRESH_LOG + 1e-9)
    assert steps.size == times.size + 1 and np.all(steps > 0)
    times, steps = blk.breakpoints(0.0, 1.0, 0.3, 0.0)
    assert times.size == 0 and list(steps) == [np.inf]


def test_the_rate_cap_keeps_the_equilibrium_and_never_cuts_ks(monkeypatch):
    """law.cap = clip(ln(RATE_CAP_T/(t_scale·k_s)), 0, EXP_CAP): k_ox/k_red stays
    e^(nf(E - E⁰)) at 2 V, and the larger rate is RATE_CAP_T/t_scale there."""
    model = _fast(alpha=0.1)
    blk = layers.SurfaceLayerBlock(model, AREA, Waveform("CV", -2.0, 2.0, V))
    f = FARADAY / (surface.GAS_CONSTANT * model.T_K)
    assert blk.t_scale == pytest.approx(1 / (f * V))
    cap = math.log(layers.RATE_CAP_T / (blk.t_scale * 1e6))
    assert blk.law.cap[0] == pytest.approx(cap)
    ox, red = blk.law._factors(2.0, np.array([[0.0], [1.0]]))[:2]
    assert math.log(ox[0, 0] / red[0, 0]) == pytest.approx(f * 2.0, rel=1e-12)
    assert ox[0, 0] == pytest.approx(layers.RATE_CAP_T / blk.t_scale, rel=1e-12)
    monkeypatch.setattr(layers, "RATE_CAP_T", 1e-3)
    low = layers.SurfaceLayerBlock(model, AREA, Waveform("CV", -2.0, 2.0, V))
    assert low.law.cap[0] == 0.0  # never below k_s itself


# ---------------------------------------------------------------------- d. deviation block
CONTRACT = {
    "langmuir": SurfaceModel(couples=(SurfaceCouple(ks_s=1e4),)),
    "chain": SurfaceModel(couples=(SurfaceCouple(ks_s=1e3),
                                   SurfaceCouple(E0=0.2, ks_s=10.0, n=2))),
    "dispersion": SurfaceModel(couples=(SurfaceCouple(ks_s=1e2),), sigma_E0_V=0.05),
    "marcus": SurfaceModel(couples=(SurfaceCouple(ks_s=1e2, lambda_eV=0.8),)),
    "square": SurfaceModel(couples=(SurfaceCouple(ks_s=1e3),),
                           square=SurfaceSquare(ks_s=50.0, kH_ox=1e6, kH_red=1e7)),
}  # fmt: skip
WAVE = Waveform("CV", -0.6, 0.6, V)


@pytest.mark.parametrize("name", sorted(CONTRACT))
def test_the_deviation_block_meets_the_frozen_contract(name):
    """check_block at three potentials, from a state off equilibrium (u ~ 1e-4, e_r 50 mV
    from E): analytic Jacobian, the current identity F·∂electrons/∂z·dz = current,
    current() = evaluate."""
    blk = layers.DeviationLayerBlock(CONTRACT[name], AREA, WAVE)
    m = blk.size - 1
    z = blk.initial(-0.6, None)
    z = z + np.r_[np.random.default_rng(1).normal(0.0, 1e-4, m), 0.05]
    h = np.r_[np.full(m, 1e-7), 1e-6]
    for E in (-0.3, 0.05, 0.4):
        r = solution.check_block(blk, 3.0, E, np.zeros(0), z, h_z=h)
        assert r["jacobian"] < 1e-6 and r["identity"] < 1e-12 and r["current"] == 0.0


@pytest.mark.parametrize("name", sorted(CONTRACT))
def test_deviation_states_carry_the_absolute_fractions(name):
    """electrons(z) and content(z) are those of x = u + x_eq(e_r); the initial u is 0 to
    round-off; x_eq is Boltzmann and agrees with law.initial."""
    model = CONTRACT[name]
    dev = layers.DeviationLayerBlock(model, AREA, WAVE)
    ab = layers.SurfaceLayerBlock(model, AREA, WAVE)
    z0 = dev.initial(-0.6, None)
    assert np.max(np.abs(z0[:-1])) < 1e-14 and z0[-1] == -0.6
    for e in (-0.4, 0.1, 0.5):
        np.testing.assert_allclose(dev._x_eq(np.array([e]))[0][:, 0], ab.law.initial(e),
                                   atol=1e-13)  # fmt: skip
    u = np.random.default_rng(2).normal(0.0, 1e-3, dev.size - 1)
    z = np.r_[u, 0.1]
    x = u + ab.law.initial(0.1)
    assert dev.electrons(z) == pytest.approx(ab.electrons(x), rel=1e-12)
    zz = np.stack([z, z], axis=1)
    np.testing.assert_allclose(dev.electrons(zz), [ab.electrons(x)] * 2, rtol=1e-12)
    assert dev.content(z)["E_ref"] == 0.1
    for key, val in ab.content(x).items():
        assert dev.content(z)[key] == pytest.approx(val, abs=1e-14)


def test_the_reference_takes_the_slope_of_the_leg_being_integrated():
    """At the vertex (t = 12 s) _slope reads the leg the core last asked breakpoints for
    (the ending leg's slope at its own end), else the leg starting there."""
    blk = layers.DeviationLayerBlock(CONTRACT["langmuir"], AREA, WAVE)
    assert blk._slope(12.0) == -V
    blk.breakpoints(0.0, 12.0, -0.6, V)
    assert blk._slope(12.0) == V
    blk.breakpoints(12.0, 24.0, 0.6, -V)
    assert blk._slope(12.0) == -V


def test_the_reference_relaxes_after_a_potential_jump():
    """A double step (-0.3 → +0.3 V at 1 s, k_s 1e3): e_r follows the jump in ~τ and the
    layer ends at Nernst; the charge passed is the absolute block's."""
    model = SurfaceModel(couples=(SurfaceCouple(ks_s=1e3),))
    prog = Programme((Leg(0.0, 1.0, -0.3, 0.0), Leg(1.0, 2.0, 0.3, 0.0)), E_start=-0.3)
    spec = MechanismSpec("surface layer", (), ())
    el = Electrode(area_mm2=AREA * 1e6)
    t = np.linspace(0.0, 2.0, 201)
    dev = layers.DeviationLayerBlock(model, AREA, prog)
    ab = layers.SurfaceLayerBlock(model, AREA, prog)
    a = solution.simulate(spec, el, prog, t_eval=t, boundary=dev)
    b = solution.simulate(spec, el, prog, t_eval=t, boundary=ab)
    assert a.boundary_states[-1, -1] == pytest.approx(0.3, abs=1e-9)
    q = [blk.electrons(s.boundary_states[-1]) for blk, s in ((dev, a), (ab, b))]
    assert q[0] == pytest.approx(q[1], rel=1e-8)
    assert q[0] == pytest.approx(ab.gamma * ab.law.initial(0.3)[1], rel=1e-9)


def test_make_block_picks_the_deviation_form_for_fast_boltzmann_layers(monkeypatch):
    """Deviation when k_s·t_scale ≥ DEVIATION_MIN_KT and x_eq is Boltzmann, without R_u and
    behind it (any feedback at C_dl > 0, K ≤ DEVIATION_MAX_K_CDL0 at C_dl 0);
    absolute for a slow couple, for Frumkin, and with a switch off."""
    pick = lambda model, cdl=0.0: type(layers.make_block(model, AREA, WAVE, cdl))  # noqa: E731
    assert pick(CONTRACT["langmuir"]) is layers.DeviationLayerBlock
    # reversible: Nernst constraints (BV at 1e6 in deviation form with constraints=False:
    # R_p or a law reading E_eff at C = 0)
    assert pick(SurfaceModel()) is layers.ReversibleLayerBlock
    rev = layers.make_block(SurfaceModel(), AREA, WAVE, 0.0, constraints=False)
    assert type(rev) is layers.DeviationLayerBlock
    assert pick(_fast(ru=200.0)) is layers.DeviationLayerBlock  # Λ 7e-4, K 188
    assert pick(_fast(ru=2000.0)) is layers.SurfaceLayerBlock  # K 1.9e3 at C_dl 0
    assert pick(_fast(ru=2000.0), 1e-9) is layers.DeviationLayerBlock  # any K at C_dl > 0
    with monkeypatch.context() as mp:
        mp.setattr(layers, "DEVIATION_BEHIND_RU", False)
        assert pick(_fast(ru=20.0)) is layers.SurfaceLayerBlock
        assert pick(_fast(ru=20.0), 1e-9) is layers.SurfaceLayerBlock
        assert pick(CONTRACT["langmuir"]) is layers.DeviationLayerBlock
    assert pick(_fast(ks=1.0)) is layers.SurfaceLayerBlock  # ks·t_scale 0.26
    assert pick(SurfaceModel(couples=(SurfaceCouple(ks_s=1e4),), gamma=-1.0)) is (
        layers.SurfaceLayerBlock)  # fmt: skip
    with pytest.raises(ValueError, match="Boltzmann"):
        layers.DeviationLayerBlock(SurfaceModel(couples=(SurfaceCouple(ks_s=1e4),),
                                                gamma=-1.0), AREA, WAVE)  # fmt: skip
    monkeypatch.setattr(layers, "DEVIATION_AT_RU0", False)
    assert pick(CONTRACT["langmuir"]) is layers.SurfaceLayerBlock


def test_make_block_takes_the_absolute_block_on_every_programme_of_holds():
    """On a staircase CV or LSV, a CA, chronocoulometry, a pulse
    technique (SWV, NPV, DPV) or a caller's programme of holds make_block returns the absolute
    SurfaceLayerBlock, as surface.simulate builds there, also where a ramp takes the deviation
    form (k_s 50 s⁻¹ on a 5 mV staircase: k_s·t_scale 2.5, where the deviation form is
    3.6-54x slower); behind R_u with C_dl too. A ramp (CV, LSV), and a programme with a
    sweeping leg, keep the rule; a reversible layer keeps its Nernst constraints. Every
    programme here would take the deviation form by the ramp rule (its shortest hold ≥
    1/k_s)."""
    layer = SurfaceModel(couples=(SurfaceCouple(E0=0.05, ks_s=50.0, alpha=0.45),),
                         Gamma_mol_cm2=GAMMA)  # fmt: skip
    cv = Waveform("CV", -0.2, 0.3, 0.1)
    stair = replace(cv, acquisition=Acquisition("staircase", "averaged", step_V=0.005))
    holds = Programme((Leg(0.0, 0.05, 0.0, 0.0), Leg(0.05, 0.1, 0.1, 0.0)), -0.1)
    lsv = Waveform("LSV", -0.2, 0.3, 0.1)
    lsv_stair = replace(lsv, acquisition=Acquisition("staircase", "sampled", step_V=0.005,
                                                     gamma=0.5))  # fmt: skip
    swv = Waveform("SWV", E_start=0.2, pulse=Pulse(E_end=-0.1, step_V=0.01, t_pulse_s=0.1,
                                                   amplitude_V=0.025))  # fmt: skip
    npv = Waveform("NPV", E_start=-0.2, pulse=Pulse(E_end=0.3, step_V=0.02, t_pulse_s=0.05,
                                                    t_base_s=0.1, E_base=-0.3))  # fmt: skip
    dpv = Waveform("DPV", E_start=-0.2, pulse=Pulse(E_end=0.3, step_V=0.01, t_pulse_s=0.05,
                                                    t_base_s=0.5, pulse_V=0.05))  # fmt: skip
    ca = Waveform("CA", E_start=-0.2, E_step=0.3, duration_s=0.5)
    coul = replace(ca, observation="charge")
    for model, cdl in ((layer, 0.0), (replace(layer, Ru_ohm=200.0), 1e-6)):
        for ramp in (cv, lsv):
            assert type(layers.make_block(model, AREA, ramp, cdl)) is layers.DeviationLayerBlock
        for wave in (stair, lsv_stair, holds, swv, npv, dpv, ca, coul):
            assert type(layers.make_block(model, AREA, wave, cdl)) is layers.SurfaceLayerBlock
    # a sweep then a hold: the sweep's t_scale, the rule as before
    mixed = Programme((Leg(0.0, 2.0, -0.1, 0.1), Leg(2.0, 3.0, 0.1, 0.0)), -0.1)
    assert type(layers.make_block(layer, AREA, mixed, 0.0)) is layers.DeviationLayerBlock
    assert type(layers.make_block(SurfaceModel(), AREA, stair, 0.0)) is layers.ReversibleLayerBlock


# ---------------------------------------------------------------------- e. J2
J2_CASES = {
    **{f"k_s {k:g}": SurfaceModel(couples=(SurfaceCouple(ks_s=k),))
       for k in (1e2, 1e3, 1e4, 1e5, 1e6)},
    "square k_s 1e6 kH 1e14": SurfaceModel(couples=(SurfaceCouple(ks_s=1e6),),
                                           square=SurfaceSquare(ks_s=1e6, kH_ox=1e14,
                                                                kH_red=1e14)),
    "square k_s 1e3 kH 1e9": SurfaceModel(couples=(SurfaceCouple(ks_s=1e3),),
                                          square=SurfaceSquare(ks_s=1e3, kH_ox=1e9,
                                                               kH_red=1e9)),
}  # fmt: skip


@pytest.mark.parametrize("name", list(J2_CASES))
def test_j2_fast_layers_at_ru0_on_the_deviation_block(name):
    """J2 (3e-6 of i_p) against the old path, ±0.6 V at 0.1 V/s: the absolute block measured
    6e-6 to 1.1e-4 for k_s ≥ 1e3; here ≤ 1e-7."""
    model = J2_CASES[name]
    t = np.linspace(0.0, surface.duration(WAVE), 2401)
    old = surface.simulate(model, AREA, WAVE, t_eval=t).current
    new = layers.simulate(model, AREA, WAVE, t_eval=t)
    assert new.metadata["layer_form"] == layers.DEVIATION_NOTE
    assert np.max(np.abs(new.current - old)) <= J2_BOUND * np.max(np.abs(old))


def test_one_output_time_on_the_deviation_block_is_sampled_with_a_note():
    """One output time: no interval to average over, the sampled current and the note."""
    model = J2_CASES["k_s 10000"]
    one = layers.simulate(model, AREA, WAVE, t_eval=np.array([3.0]))
    assert one.metadata["surface_current"] == surface.SINGLE_TIME_NOTE
    sampled = layers.simulate(model, AREA, WAVE, t_eval=np.linspace(0, 3.0, 301),
                              average=False)  # fmt: skip
    assert one.current[0] == pytest.approx(sampled.current[-1], rel=1e-6)
