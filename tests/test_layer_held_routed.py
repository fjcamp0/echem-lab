"""The two classes of layer held back from the core: Frumkin without R_u is fixed and
routed; the layer behind R_u runs in deviation form and is routed by a rule; what is left
is still held back.

The core was measured against a converged old path (surface.simulate with its tolerances
at 1e-10) and two classes missed the bound: a Frumkin layer without R_u (J2, 3e-6 of i_p;
the absolute block at the core's rtol) and a finite-rate layer behind R_u (J3, 1e-5 of
i_p; the absolute block at OHMIC_LAYER_RTOL). Checked here:

a. Frumkin: the layer rows run at layers.FRUMKIN_LAYER_RTOL (1e-10) with or without R_u,
   and the core is within J2 of the converged old path where the core at its own rtol was
   not (k_s 1e4 at 10 mV/s; a repulsive layer at k_s 1e2), the old miss reproduced with
   the core's rtol;
b. behind R_u: layers.DeviationLayerBlock runs behind R_u, its reference potential following
   E_eff (DEVIATION_TAU_RU), at any ohmic feedback when C_dl > 0 and while
   K = Λ·k_s·t_scale ≤ DEVIATION_MAX_K_CDL0 when C_dl = 0 (make_block, both sides of
   each boundary); the frozen contract (check_block: Jacobian with the E_eff column,
   current identity) holds behind R_u; the core is within J3 of the converged old path
   where the absolute block was not (R_u 1–30 Ω, k_s 1e4–1e6, C_dl 1e-10–1e-7; Λ 1e-4 at
   C_dl 1e-9), the old miss reproduced with DEVIATION_BEHIND_RU off; at C_dl 0 just
   below the K bound within J3 at a bounded cost; a potential step behind R_u (C_dl 0
   and C_dl > 0) passes the absolute block's charge;
c. the shipped dispatch (surface._held_back, both sides of each boundary): routed are
   Frumkin without R_u (g ≥ 0) and finite-rate layers behind R_u (Frumkin g ≥ 0
   included) with k_s·t_scale ≥ DEVIATION_MIN_KT, at any C_dl > 0 and at C_dl 0 while
   also K ≤ DEVIATION_MAX_K_CDL0; held on the old path: a repulsive Frumkin layer, a
   reversible couple behind R_u that is not taken as Nernst constraints, a layer behind
   R_u below DEVIATION_MIN_KT, and C_dl 0 above the K bound, which then finishes on the old path;
d. wide windows behind R_u through surface.simulate as shipped: ±2 V CVs at k_s 1e6
   finish with the whole charge.
"""

from dataclasses import replace

import numpy as np
import pytest

from echemlab import layers, solution, surface
from echemlab.mechanism import MechanismSpec
from echemlab.params import Electrode, Waveform
from echemlab.programme import Leg, Programme
from echemlab.surface import FARADAY, SurfaceCouple, SurfaceModel, SurfaceSquare

AREA = 1e-6  # m²
GAMMA = 1e-10  # mol cm⁻²
J2_BOUND = 3e-6  # of i_p: agreement with the converged old path, no R_u
J3_BOUND = 1e-5  # of i_p: agreement with the converged old path behind R_u


def _converged_old(monkeypatch, model, wave, t, cdl=0.0):
    """surface.simulate on the old path with its tolerances at 1e-10 (the reference)."""
    with monkeypatch.context() as mp:
        mp.setattr(surface, "_on_core", lambda *a: False)
        mp.setattr(surface, "KINETIC_RTOL", 1e-10)
        mp.setattr(surface, "KINETIC_ATOL", 1e-14)
        mp.setattr(surface, "OHMIC_LAYER_RTOL", 1e-10)
        return surface.simulate(model, AREA, wave, t_eval=t, Cdl_F=cdl).current


def _miss(core, ref):
    """max |core − ref| as a fraction of the reference's peak."""
    return float(np.max(np.abs(core - ref)) / np.max(np.abs(ref)))


# ---------------------------------------------------------------------- a. Frumkin
def test_a_frumkin_layer_runs_its_rows_at_the_frumkin_rtol():
    """FRUMKIN_LAYER_RTOL with or without R_u; a Langmuir layer keeps the core's rtol at
    R_u 0 and OHMIC_LAYER_RTOL behind R_u."""
    wave = Waveform("CV", -0.4, 0.5, 0.1)
    frum = SurfaceModel(couples=(SurfaceCouple(ks_s=1e4),), lam=0.6, beta=0.6)
    lang = SurfaceModel(couples=(SurfaceCouple(ks_s=1e4),))
    assert layers.FRUMKIN_LAYER_RTOL == 1e-10
    for ru in (0.0, 30.0):
        blk = layers.make_block(replace(frum, Ru_ohm=ru), AREA, wave, 0.0)
        assert type(blk) is layers.SurfaceLayerBlock  # not of Boltzmann form
        assert blk.rtol() == layers.FRUMKIN_LAYER_RTOL
    assert layers.make_block(lang, AREA, wave, 0.0).rtol() is None
    behind = replace(lang, Ru_ohm=30.0)
    assert layers.make_block(behind, AREA, wave, 0.0).rtol() == surface.OHMIC_LAYER_RTOL


FRUMKIN_CASES = {
    # a held-back case: 1.3e-5 of i_p at the core's rtol 1e-8; measured 2.4e-9
    "g 1.2, k_s 1e4, 10 mV/s": (SurfaceModel(couples=(SurfaceCouple(E0=0.05, ks_s=1e4),),
                                             Gamma_mol_cm2=GAMMA, lam=0.6, beta=0.6), 0.01),
    # repulsive: 5.4e-6 at the core's rtol; measured 4.4e-7 (held back as shipped: at
    # k_s 1e4 it is still 5.7e-6 at FRUMKIN_LAYER_RTOL)
    "repulsive, k_s 1e2, 10 mV/s": (SurfaceModel(couples=(SurfaceCouple(E0=0.05,
                                                                        ks_s=1e2),),
                                                 Gamma_mol_cm2=GAMMA, lam=-1.0), 0.01),
}  # fmt: skip


@pytest.mark.parametrize("name", sorted(FRUMKIN_CASES))
def test_frumkin_without_ru_meets_j2_against_the_converged_old_path(monkeypatch, name):
    """J2 at FRUMKIN_LAYER_RTOL; with the core's rtol (the absolute block) the same case
    misses J2, so this test sees the fix."""
    model, v = FRUMKIN_CASES[name]
    wave = Waveform("CV", -0.4, 0.5, v)
    t = np.linspace(0.0, surface.duration(wave), 901)
    ref = _converged_old(monkeypatch, model, wave, t)
    assert _miss(layers.simulate(model, AREA, wave, t_eval=t).current, ref) <= J2_BOUND
    monkeypatch.setattr(layers, "FRUMKIN_LAYER_RTOL", None)
    # at the earlier step limit: λ = β = 0.6 (self-acceleration c = 1.2) narrows
    # peak_scale_V to 0.66, and that finer limit alone brings the core's rtol to 1.9e-6,
    # under J2; the control is about the rtol, so it keeps the earlier limit
    monkeypatch.setattr(surface, "_kinetic_width_factor", lambda model: 1.0)
    assert _miss(layers.simulate(model, AREA, wave, t_eval=t).current, ref) > J2_BOUND


# ---------------------------------------------------------------------- b. behind R_u
CONTRACT = {
    "langmuir": SurfaceModel(couples=(SurfaceCouple(ks_s=1e4),), Ru_ohm=50.0),
    "chain": SurfaceModel(couples=(SurfaceCouple(ks_s=1e3),
                                   SurfaceCouple(E0=0.2, ks_s=10.0, n=2)), Ru_ohm=50.0),
    "dispersion": SurfaceModel(couples=(SurfaceCouple(ks_s=1e2),), sigma_E0_V=0.05,
                               Ru_ohm=50.0),
    "marcus": SurfaceModel(couples=(SurfaceCouple(ks_s=1e2, lambda_eV=0.8),), Ru_ohm=50.0),
    "square": SurfaceModel(couples=(SurfaceCouple(ks_s=1e3),),
                           square=SurfaceSquare(ks_s=50.0, kH_ox=1e6, kH_red=1e7),
                           Ru_ohm=50.0),
}  # fmt: skip
WAVE = Waveform("CV", -0.6, 0.6, 0.1)


@pytest.mark.parametrize("name", sorted(CONTRACT))
def test_the_deviation_block_behind_ru_meets_the_frozen_contract(name):
    """check_block behind R_u at three E_eff, from a state off equilibrium (u ~ 1e-4, e_r
    50 mV from E_eff): analytic Jacobian (the E_eff column dz_dE included), the current
    identity F·∂electrons/∂z·dz = current (check_block's Ridders difference along dz, and
    the exact sum: the x_eq'·de_r/dt terms of the u rows and of the e_r row cancel),
    current() = evaluate. τ and the rtol are the behind-R_u ones."""
    blk = layers.DeviationLayerBlock(CONTRACT[name], AREA, WAVE)
    assert blk.ohmic and blk.tau == pytest.approx(layers.DEVIATION_TAU_RU * blk.t_scale)
    assert blk.rtol() == surface.OHMIC_LAYER_RTOL
    m = blk.size - 1
    z = blk.initial(-0.6, None)
    z = z + np.r_[np.random.default_rng(1).normal(0.0, 1e-4, m), 0.05]
    h = np.r_[np.full(m, 1e-7), 1e-6]
    out = solution.BoundaryTerms(blk.pattern, blk.size)
    for E in (-0.3, 0.05, 0.4):
        r = solution.check_block(blk, 3.0, E, np.zeros(0), z, h_z=h)
        assert r["jacobian"] < 1e-6 and r["identity"] < 1e-12 and r["current"] == 0.0
        blk.evaluate(3.0, E, np.zeros(0), z, out, False)
        x, xp, _ = blk._absolute(z)
        q_dot = FARADAY * (blk.e_w_x @ (out.dz[:m] + xp * out.dz[m]))
        scale = abs(out.current) + FARADAY * abs(blk.e_w_x) @ abs(xp * out.dz[m])
        assert abs(q_dot - out.current) <= 1e-12 * scale


def _at_k(model, area, wave, k):
    """`model` with R_u set so that layers.feedback_K is `k` (K ∝ R_u)."""
    one = layers.SurfaceLayerBlock(replace(model, Ru_ohm=1.0), area, wave)
    return replace(model, Ru_ohm=k / layers.feedback_K(one))


def _at_kt(model, area, wave, kt):
    """`model` (one couple) with k_s set so that k_s·t_scale is `kt`."""
    blk = layers.SurfaceLayerBlock(model, area, wave)
    couple = replace(model.couples[0], ks_s=kt / blk.t_scale)
    return replace(model, couples=(couple,))


def _chain(model, wave, *kts):
    """`model` as a chain of couples (E0 0.05, 0.15, ...) at these k_s·t_scale."""
    t_scale = layers.SurfaceLayerBlock(model, AREA, wave).t_scale
    couples = tuple(SurfaceCouple(E0=0.05 + 0.1 * i, ks_s=kt / t_scale) for i, kt in enumerate(kts))
    return replace(model, couples=couples)


def test_dispatch_and_make_block_at_the_bounds_themselves(monkeypatch):
    """Equality at each bound routes: held only below DEVIATION_MIN_KT
    and above DEVIATION_MAX_K_CDL0, the deviation form at k_s·t_scale = DEVIATION_MIN_KT
    and K = DEVIATION_MAX_K_CDL0 (each bound set to the case's own value, so the float
    product is met exactly); behind R_u make_block picks the absolute block below
    k_s·t_scale 1 and the deviation form above, at C_dl 0 and 1e-7."""
    wave = Waveform("CV", -0.3, 0.4, 1.0)
    base = SurfaceModel(couples=(SurfaceCouple(E0=0.05, ks_s=1e6),), Gamma_mol_cm2=1e-9)
    model = _at_kt(replace(base, Ru_ohm=200.0), AREA, wave, 1.0)
    blk = layers.SurfaceLayerBlock(model, AREA, wave)
    with monkeypatch.context() as mp:
        mp.setattr(layers, "DEVIATION_MIN_KT", float(blk.law.ks.max()) * blk.t_scale)
        mp.setattr(layers, "DEVIATION_MAX_K_CDL0", layers.feedback_K(blk))
        for cdl in (0.0, 1e-7):
            assert not surface._held_back(model, AREA, wave, cdl)
            assert type(layers.make_block(model, AREA, wave, cdl)) is layers.DeviationLayerBlock
        mp.setattr(layers, "DEVIATION_MAX_K_CDL0", layers.feedback_K(blk) * (1 - 1e-12))
        assert surface._held_back(model, AREA, wave, 0.0)
    for cdl in (0.0, 1e-7):
        for kt, kind in (
            (1 - 1e-9, layers.SurfaceLayerBlock),
            (1 + 1e-9, layers.DeviationLayerBlock),
        ):
            m = _at_kt(replace(base, Ru_ohm=200.0), AREA, wave, kt)
            assert type(layers.make_block(m, AREA, wave, cdl)) is kind, (kt, cdl)


def test_ohmic_feedback_and_k_are_the_peak_drop_and_the_rate_times_the_ohmic_time():
    """Λ = f·R_u·i_rev, the reversible peak's ohmic drop over RT/F (the kinetic layer, Γ 1e-8
    mol cm⁻² on 12.57 mm² behind 200 Ω at 0.1 V/s: Λ ≈ 0.9), and
    K = Λ·k_s·t_scale = R_u·k_s·C_ads with C_ads = F²AΓ/4RT."""
    wave = Waveform("CV", -0.3, 0.4, 0.1)
    model = SurfaceModel(couples=(SurfaceCouple(ks_s=1e3),), Gamma_mol_cm2=1e-8, Ru_ohm=200.0)
    area = 12.57e-6
    blk = layers.SurfaceLayerBlock(model, area, wave)
    f = FARADAY / (surface.GAS_CONSTANT * model.T_K)
    i_rev = FARADAY * f * area * 1e-8 * 1e4 * 0.1 / 4  # n²F²AΓv/4RT, A
    assert layers.ohmic_feedback(blk) == pytest.approx(f * 200.0 * i_rev, rel=1e-12)
    assert 0.5 < layers.ohmic_feedback(blk) < 1.0
    c_ads = FARADAY * f * area * 1e-8 * 1e4 / 4  # F²AΓ/4RT, F
    assert layers.feedback_K(blk) == pytest.approx(200.0 * 1e3 * c_ads, rel=1e-12)


@pytest.mark.parametrize("cdl", [0.0, 1e-15, 1e-9])
def test_make_block_behind_ru_takes_the_deviation_form_by_the_k_rule(monkeypatch, cdl):
    """Behind R_u the deviation form at any feedback when C_dl > 0 (down to
    1e-15 F); at C_dl 0 while K ≤ DEVIATION_MAX_K_CDL0 (300), the absolute block above
    (reached only with the hold forced off); DEVIATION_BEHIND_RU off: absolute."""
    wave = Waveform("CV", -0.3, 0.4, 0.1)
    base = SurfaceModel(couples=(SurfaceCouple(ks_s=1e6),), Gamma_mol_cm2=1e-9)
    assert layers.DEVIATION_MAX_K_CDL0 == 300.0
    pick = lambda m: type(layers.make_block(m, AREA, wave, cdl))  # noqa: E731
    for k in (1.0, 300.0 * (1 - 1e-9), 300.0 * (1 + 1e-9), 3e3, 2.6e5):
        model = _at_k(base, AREA, wave, k)
        assert layers.feedback_K(layers.SurfaceLayerBlock(model, AREA, wave)) == (
            pytest.approx(k, rel=1e-12))  # fmt: skip
        dev = cdl > 0 or k <= 300.0
        assert pick(model) is (layers.DeviationLayerBlock if dev else layers.SurfaceLayerBlock)
    monkeypatch.setattr(layers, "DEVIATION_BEHIND_RU", False)
    assert pick(_at_k(base, AREA, wave, 1.0)) is layers.SurfaceLayerBlock


PATH7_CASES = {
    # (R_u Ω, k_s, Γ, scan rate V/s, C_dl F[, points]); absolute block → deviation
    "R_u 1, k_s 1e5, 50 mV/s": (1.0, 1e5, GAMMA, 0.05, 1e-10),  # 3.5e-5 → 2.4e-9
    "R_u 1, k_s 1e6, Γ 1e-9, 10 mV/s": (1.0, 1e6, 1e-9, 0.01, 1e-10),  # 2.3e-5 → 3.5e-10
    "R_u 30, k_s 1e4, 10 mV/s, C_dl 1e-7": (30.0, 1e4, GAMMA, 0.01, 1e-7),  # 1.6e-5 → 4.7e-9
    "R_u 1, k_s 1e6, 1 V/s": (1.0, 1e6, GAMMA, 1.0, 1e-10),  # 3.0e-5 → 8.0e-9
    # a further grid: Λ 1e-4 (R_u 27.4 Ω) at C_dl 1e-9, on its 561 points: the absolute
    # block 1.7e-5 → 1.1e-8 (481 points miss the absolute block's worst instant: 6.6e-6)
    "Λ 1e-4, k_s 1e5, Γ 1e-9, 10 mV/s, C_dl 1e-9": (27.4, 1e5, 1e-9, 0.01, 1e-9, 561),
}


@pytest.mark.parametrize("name", sorted(PATH7_CASES))
def test_path_7_meets_j3_against_the_converged_old_path(monkeypatch, name):
    """J3 in deviation form behind R_u; the absolute block (DEVIATION_BEHIND_RU off) misses
    J3 on the same case, so this test sees the fix."""
    ru, ks, gamma, v, cdl, *points = PATH7_CASES[name]
    model = SurfaceModel(couples=(SurfaceCouple(E0=0.05, ks_s=ks),), Gamma_mol_cm2=gamma,
                         Ru_ohm=ru)  # fmt: skip
    wave = Waveform("CV", -0.3, 0.3 if v == 0.05 else 0.4, v)
    t = np.linspace(0.0, surface.duration(wave), points[0] if points else 481)
    assert not surface.ohmic_negligible(model, AREA, wave, cdl)
    ref = _converged_old(monkeypatch, model, wave, t, cdl)
    got = layers.simulate(model, AREA, wave, t_eval=t, Cdl_F=cdl)
    assert got.metadata["layer_form"] == layers.DEVIATION_NOTE
    assert _miss(got.current, ref) <= J3_BOUND
    monkeypatch.setattr(layers, "DEVIATION_BEHIND_RU", False)
    absolute = layers.simulate(model, AREA, wave, t_eval=t, Cdl_F=cdl)
    assert "layer_form" not in absolute.metadata
    assert _miss(absolute.current, ref) > J3_BOUND


@pytest.mark.parametrize("cdl", [0.0, 1e-7], ids=["C_dl 0", "C_dl 1e-7"])
def test_a_potential_step_behind_ru_passes_the_absolute_blocks_charge(cdl):
    """A double step behind 100 Ω (-0.3 → +0.3 V at 1 s, k_s 1e3): E_eff jumps (C_dl 0) or
    relaxes through R_u·C_dl, e_r follows it, the layer ends at Nernst, and the charge and
    the end of the transient are the absolute block's."""
    model = SurfaceModel(couples=(SurfaceCouple(ks_s=1e3),), Ru_ohm=100.0)
    prog = Programme((Leg(0.0, 1.0, -0.3, 0.0), Leg(1.0, 2.0, 0.3, 0.0)), E_start=-0.3)
    spec = MechanismSpec("surface layer", (), (), Ru_ohm=100.0)
    el = Electrode(area_mm2=AREA * 1e6)
    t = np.linspace(0.0, 2.0, 201)
    dev = layers.DeviationLayerBlock(model, AREA, prog)
    ab = layers.SurfaceLayerBlock(model, AREA, prog)
    a = solution.simulate(spec, el, prog, t_eval=t, boundary=dev, Cdl_F=cdl)
    b = solution.simulate(spec, el, prog, t_eval=t, boundary=ab, Cdl_F=cdl)
    assert a.boundary_states[-1, -1] == pytest.approx(0.3, abs=1e-9)
    q = [blk.electrons(s.boundary_states[-1]) for blk, s in ((dev, a), (ab, b))]
    assert q[0] == pytest.approx(q[1], rel=1e-8)
    assert q[0] == pytest.approx(ab.gamma * ab.law.initial(0.3)[1], rel=1e-9)
    late = t > 1.05
    assert np.max(np.abs(a.current[late] - b.current[late])) <= J3_BOUND * np.max(np.abs(b.current))


@pytest.mark.slow
def test_path_7_at_cdl_0_just_below_the_k_bound_meets_j3_at_a_bounded_cost(monkeypatch):
    """C_dl 0, k_s 1e6, Γ 1e-9 mol cm⁻², 0.1 V/s, K 250 (Λ 9.7e-4): routed as shipped, in
    deviation form, within J3 of the converged old path, and its RHS calls bounded
    (≤ 18 k up to K 300, 46 k at K 514, blow-up from K ≈ 770); the bound 25 k
    is the cost guard of the K rule."""
    wave = Waveform("CV", -0.3, 0.4, 0.1)
    base = SurfaceModel(couples=(SurfaceCouple(E0=0.05, ks_s=1e6),), Gamma_mol_cm2=1e-9)
    model = _at_k(base, AREA, wave, 250.0)
    t = np.linspace(0.0, surface.duration(wave), 561)
    assert not surface._held_back(model, AREA, wave, 0.0)
    ref = _converged_old(monkeypatch, model, wave, t)
    nfev = [0]
    real = solution.solve_ivp

    def spy(*a, **k):
        """Count RHS calls."""
        sol = real(*a, **k)
        nfev[0] += sol.nfev
        return sol

    monkeypatch.setattr(solution, "solve_ivp", spy)
    got = surface.simulate(model, AREA, wave, t_eval=t)
    assert got.metadata["surface_path"] == surface.CORE_PATH_NOTE
    assert nfev[0] <= 25_000
    assert _miss(got.current, ref) <= J3_BOUND


# ---------------------------------------------------------------------- c. dispatch
@pytest.mark.slow
def test_as_shipped_dispatch_routes_path_7_by_cdl_k_frumkin_sign_and_reversibility(
    monkeypatch,
):
    """The shipped switches, each boundary from both sides: Frumkin without R_u
    routed unless repulsive (g < 0: λ −1 at k_s 1e4 and 10 mV/s is 5.7e-6 of i_p off at
    FRUMKIN_LAYER_RTOL, J2 3e-6); behind R_u a finite-rate layer (Frumkin g ≥ 0 too) is
    routed at C_dl > 0 and at C_dl 0 while K ≤ DEVIATION_MAX_K_CDL0, held above it (and
    finishes there on the old path); held behind R_u at any C_dl below
    k_s·t_scale = DEVIATION_MIN_KT (there the absolute block would run, slower than the
    old path), Frumkin g ≥ 0 by the same rule; a
    reversible couple or square behind R_u is routed at any C_dl, as Nernst constraints;
    ROUTE_HELD_LAYERS_TO_CORE routes every held one."""
    assert surface.ROUTE_LAYERS_TO_CORE and not surface.ROUTE_HELD_LAYERS_TO_CORE
    wave = Waveform("CV", -0.3, 0.4, 1.0)
    kinetic = SurfaceCouple(E0=0.05, ks_s=1.0)
    fast = SurfaceModel(couples=(SurfaceCouple(E0=0.05, ks_s=1e6),), Gamma_mol_cm2=1e-9)
    frum = SurfaceModel(couples=(kinetic,), lam=0.6, beta=0.6)
    fast_frum = replace(fast, lam=0.6, beta=0.6)
    below, above = (_at_k(fast, AREA, wave, k) for k in (300.0 * (1 - 1e-9), 300.0 * (1 + 1e-9)))
    f_below, f_above = (_at_k(fast_frum, AREA, wave, k) for k in (290.0, 310.0))
    # both sides of DEVIATION_MIN_KT behind R_u, Langmuir and Frumkin g ≥ 0
    lo, hi, f_lo, f_hi = (
        _at_kt(m, AREA, wave, kt)
        for m in (replace(fast, Ru_ohm=200.0), replace(fast_frum, Ru_ohm=200.0))
        for kt in (1 - 1e-9, 1 + 1e-9)
    )
    cases = [  # (model, C_dl, routed)
        (frum, 0.0, True),
        (SurfaceModel(couples=(kinetic,), lam=-1.0), 0.0, False),
        (SurfaceModel(couples=(kinetic,), lam=-1.0, Ru_ohm=200.0), 1e-7, False),
        # k_s·t_scale 0.026 < DEVIATION_MIN_KT behind R_u: held, at any C_dl
        (replace(frum, Ru_ohm=200.0), 1e-7, False),
        (replace(frum, Ru_ohm=200.0), 0.0, False),
        (SurfaceModel(couples=(kinetic,), Ru_ohm=200.0), 0.0, False),
        (SurfaceModel(couples=(kinetic,), Ru_ohm=200.0), 1e-7, False),
        (lo, 0.0, False),
        (lo, 1e-7, False),
        (hi, 0.0, True),  # K ≪ 300
        (hi, 1e-7, True),
        (f_lo, 1e-7, False),
        (f_hi, 0.0, True),
        (f_hi, 1e-7, True),
        (replace(hi, lam=-1.0), 1e-7, False),  # repulsive behind R_u, fast: held for g < 0
        # the fastest rate decides (k_s·t_scale 0.5 and 2): routed. A finite/reversible mix
        # is refused by validate (chains and squares alike): "any" reversible step = "all"
        (_chain(hi, wave, 0.5, 2.0), 1e-7, True),
        (_chain(hi, wave, 0.5, 2.0), 0.0, True),
        (below, 0.0, True),
        (above, 0.0, False),
        (above, 1e-15, True),
        (f_below, 0.0, True),
        (f_above, 0.0, False),
        (f_above, 1e-9, True),
        # reversible couple or square behind R_u: Nernst constraints, routed
        (SurfaceModel(Ru_ohm=200.0), 0.0, True),
        (SurfaceModel(Ru_ohm=200.0), 1e-7, True),
        (SurfaceModel(square=SurfaceSquare(), Ru_ohm=200.0), 1e-7, True),
    ]
    for model, cdl, routed in cases:
        assert surface._held_back(model, AREA, wave, cdl) is (not routed), (model, cdl)
        assert surface._on_core(model, None, AREA, wave, cdl) is routed
    res = surface.simulate(frum, AREA, wave, Cdl_F=1e-7)
    assert res.metadata["surface_path"] == surface.CORE_PATH_NOTE
    res = surface.simulate(above, AREA, wave, Cdl_F=1e-15)
    assert res.metadata["surface_path"] == surface.CORE_PATH_NOTE
    res = surface.simulate(SurfaceModel(Ru_ohm=200.0), AREA, wave, Cdl_F=0.0)
    assert res.metadata["layer_form"] == layers.REVERSIBLE_NOTE
    held = [(m, c) for m, c, r in cases if not r]
    with monkeypatch.context() as mp:
        mp.setattr(layers, "_simulate_parts", lambda *a, **k: pytest.fail("routed"))
        for model, cdl in held:
            res = surface.simulate(model, AREA, wave, Cdl_F=cdl)
            assert "surface_path" not in res.metadata
            assert np.all(np.isfinite(res.current))
    monkeypatch.setattr(surface, "ROUTE_HELD_LAYERS_TO_CORE", True)
    assert all(surface._on_core(model, None, AREA, wave, cdl) for model, cdl in held)


# ---------------------------------------------------------------------- d. wide windows
@pytest.mark.parametrize("ru", [1.0, 200.0])
@pytest.mark.parametrize("n", [1, 2])
def test_wide_window_cvs_behind_ru_finish_with_the_whole_charge(monkeypatch, n, ru):
    """±2 V at 0.1 V/s, k_s 1e6, through surface.simulate as shipped (behind R_u routed at
    C_dl > 0, deviation form): finite, no spike, and the forward sweep passes nFAΓ."""
    model = SurfaceModel(couples=(SurfaceCouple(ks_s=1e6, n=n),), Gamma_mol_cm2=GAMMA,
                         Ru_ohm=ru)  # fmt: skip
    wave = Waveform("CV", -2.0, 2.0, 0.1)
    t = np.linspace(0.0, surface.duration(wave), 4001)
    res = surface.simulate(model, AREA, wave, t_eval=t, Cdl_F=1e-10)
    assert res.metadata["surface_path"] == surface.CORE_PATH_NOTE
    i = res.current
    assert np.all(np.isfinite(i))
    fwd = t <= surface.duration(wave) / 2
    q = n * FARADAY * AREA * GAMMA * 1e4  # C
    charging = 1e-10 * 4.0  # C_dl·ΔE over the forward sweep, ΔE_eff = ΔE end to end
    assert np.trapezoid(i[fwd], t[fwd]) - charging == pytest.approx(q, rel=1e-3)
    # the reversible peak n²F²AΓv/4RT bounds a layer behind R_u from above (no spike)
    f = FARADAY / (surface.GAS_CONSTANT * model.T_K)
    peak = n**2 * f * FARADAY * AREA * GAMMA * 1e4 * 0.1 / 4
    assert np.max(np.abs(i)) <= 1.05 * peak
