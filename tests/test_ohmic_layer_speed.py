"""Kinetic layers behind R_u in absolute fractions: cost, accuracy and Jacobian.

Integrating deviations from equilibrium at E_eff would put the fast Kirchhoff term into
every row: the kinetic layer here (k_s 0.1 s⁻¹, Γ 1e-8 mol cm⁻², 12.57 mm², R_u 200 Ω,
C_dl 0) took 1.2-2.7 M RHS evaluations per CV (37-85 s) that way, and a square scheme
3.9 M (204 s) at kH 1e9 and failed at kH 1e6. The bounds here are on solver
evaluations, not seconds, as a ratio to the same CV at R_u = 0. No literature
formula is used: the references are independent solutions written in this file, the
state-space C_dl = 0 problem and Kirchhoff's law in (x_R, x_O, E_eff, i_b) with C_dl or a CPE.
"""

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from echemlab import config, engine, solution, surface
from echemlab.params import Waveform
from echemlab.surface import FARADAY, GAS_CONSTANT, SurfaceCouple, SurfaceModel, SurfaceSquare

AREA_KIN_LAYER = 12.57e-6  # m²
SQUARE_FIXTURE = Path(__file__).parent / "fixtures" / "v1_0" / "fit_surface_square.yaml"
# RHS calls of a CV behind R_u against the same CV at R_u = 0, the bound of these tests:
# measured 1.75-3.5 here (11-19 k against 5-9 k), 170-500 (1.2-3.9 M) in the earlier
# deviation form. A ratio, not an absolute 25 k, which plausible models pass legitimately
# (26-36 k for a 3-couple chain, Frumkin g 1.99, a wide dispersion or a wide window at
# C_dl 0).
MAX_RHS_RATIO = 6.0


def _kin_layer(ks=0.1):
    """The kinetic layer (k_s 0.1 s⁻¹, Γ 1e-8 mol cm⁻², 12.57 mm²)."""
    return SurfaceModel(
        couples=(SurfaceCouple(E0=0.17, ks_s=ks, alpha=0.5),),
        Gamma_mol_cm2=1e-8,
        T_K=295.15,
        Ru_ohm=200.0,
    )


def _kin_layer_wave(v):
    """The layer's CV, -0.2 → 0.5 V and back."""
    return Waveform(technique="CV", E_start=-0.2, E_vertex=0.5, scan_rate_V_s=v)


def _rhs_ratio(monkeypatch, model, area, wave):
    """RHS calls of simulate behind the model's R_u over those at R_u = 0, and the result."""
    count = [0]

    def spy(real):
        def counted(*a, **kws):
            sol = real(*a, **kws)
            count[0] += sol.nfev
            return sol

        return counted

    # the old paths' integrator and, as these layers are routed, the core's
    monkeypatch.setattr(surface, "solve_ivp", spy(surface.solve_ivp))
    monkeypatch.setattr(solution, "solve_ivp", spy(solution.solve_ivp))
    res = surface.simulate(model, area, wave)
    behind = count[0]
    count[0] = 0
    surface.simulate(replace(model, Ru_ohm=0.0), area, wave)
    return behind / count[0], res


@pytest.mark.parametrize("v, ks", [(0.01, 0.1), (0.03, 0.1), (0.1, 0.1), (0.1, 10.0),
                                   (0.1, 1e3)])  # fmt: skip
def test_kinetic_layer_behind_ru_is_cheap(monkeypatch, v, ks):
    """The kinetic layer (and faster couples, which were slower still): ≤ 6× the R_u = 0 RHS
    calls."""
    ratio, res = _rhs_ratio(monkeypatch, _kin_layer(ks), AREA_KIN_LAYER, _kin_layer_wave(v))
    assert np.all(np.isfinite(res.current))
    assert ratio < MAX_RHS_RATIO, ratio


@pytest.mark.parametrize("kh", [1e9, 1e6])
def test_square_behind_ru_is_cheap_and_solves_at_kh_1e6(monkeypatch, kh):
    """The square fixture (R_u 50 Ω, C_dl 0, 0.2 V/s): 204 s and 3.9 M RHS in the earlier
    deviation form at kH 1e9, a solver failure after 347 s at kH 1e6; now ≤ 6× the R_u = 0
    RHS calls."""
    cfg = config.from_yaml(SQUARE_FIXTURE.read_text(encoding="utf-8"))
    model = cfg.chemistry
    model = replace(model, square=replace(model.square, kH_ox=kh, kH_red=kh))
    ratio, res = _rhs_ratio(monkeypatch, model, engine.electrode_area_m2(cfg.electrode),
                            cfg.waveform)  # fmt: skip
    assert np.all(np.isfinite(res.current))
    assert ratio < MAX_RHS_RATIO, ratio


def _state_space_reference(model, area, wave, t):
    """Faradaic current (A) of a one-couple Butler–Volmer layer behind R_u with C_dl = 0
    exactly, interval-averaged on t as simulate does.

    Index-1 DAE in state-space form (Hairer & Wanner VI.1): θ' = R(θ, E_eff), E_eff the root
    of (E - E_eff)/r = R(θ, E_eff), r = R_u·FAΓ, R = k_s[(1 - θ)e^((1-α)fη) - θe^(-αfη)]
    increasing in E_eff, so the root is unique and is bracketed by walking out from E. Written here
    from Kirchhoff's law, with no u state and no double-layer floor.
    """
    cpl = model.couples[0]
    f = FARADAY / (GAS_CONSTANT * model.T_K)
    fag = FARADAY * area * model.Gamma_mol_cm2 * surface.MOL_CM2_TO_MOL_M2
    r = model.Ru_ohm * fag

    def rate(th, ee):
        eta = f * (ee - cpl.E0)
        return cpl.ks_s * (
            (1 - th) * math.exp((1 - cpl.alpha) * eta) - th * math.exp(-cpl.alpha * eta)
        )

    def e_eff(th, e):
        def g(x):
            return (e - x) / r - rate(th, x)  # decreasing in x

        if g(e) == 0.0:
            return e
        # walk from E towards the root in doubling steps, then bisect-Brent the bracket
        sign = 1.0 if g(e) > 0 else -1.0
        step, end = 1e-6, e
        while g(end) * sign > 0:
            end, step = e + sign * step, 2 * step
        lo, hi = sorted((e, end))
        return brentq(g, lo, hi, xtol=1e-15, rtol=1e-15)

    def rhs(tt, y):
        e = float(surface.potential_at(wave, np.array([tt]))[0])
        th = min(max(y[0], 0.0), 1.0)  # R is monotone in E_eff only for 0 ≤ θ ≤ 1
        return [rate(th, e_eff(th, e))]

    runs = []
    y0 = [1.0 / (1.0 + math.exp(-f * (wave.E_start - cpl.E0)))]
    for t0, t1, _, _ in surface._segments(wave):
        sol = solve_ivp(rhs, (t0, t1), y0, method="Radau", rtol=1e-12, atol=1e-15,
                        max_step=(t1 - t0) / 2000, dense_output=True)  # fmt: skip
        assert sol.success
        runs.append((t0, sol.sol))
        y0 = sol.y[:, -1]
    starts = np.array([q[0] for q in runs])

    def theta_at(tq):
        idx = np.clip(np.searchsorted(starts, tq, side="right") - 1, 0, len(runs) - 1)
        out = np.empty(tq.size)
        for j in np.unique(idx):
            out[idx == j] = runs[j][1](tq[idx == j])[0]
        return out

    return fag * surface._interval_average(t, theta_at, wave)


@pytest.mark.parametrize("v, ks", [(0.1, 0.1), (0.1, 1e3)])
def test_kinetic_layer_matches_the_exact_c_dl_zero_solution(v, ks):
    """Within 2e-7 of i_p of the state-space solution (the earlier form's own error was
    1.6e-7 and 3.0e-7; measured now 3e-8 and 2e-8). At k_s 1e3 s⁻¹ the charging part taken as
    u/r - i_F on interpolated fractions was 2e-6 off (2e-5 at 0.01 V/s): it is c·dE_eff/dt
    from u's dense-output slope instead."""
    model, wave = _kin_layer(ks), _kin_layer_wave(v)
    res = surface.simulate(model, AREA_KIN_LAYER, wave)
    ref = _state_space_reference(model, AREA_KIN_LAYER, wave, res.time)
    assert np.max(np.abs(res.current - ref)) / np.max(np.abs(ref)) < 2e-7


def _kirchhoff_reference(model, area, wave, t, Cdl_F=0.0, cpe=None):
    """Current (A) of a one-couple Butler–Volmer layer behind R_u with C_dl or a CPE.

    Written here from Kirchhoff's law, independently of _LayerLaw and of the u state: states
    (x_R, x_O, E_eff, i_b...) per FΓ, c·dE_eff/dt = (E - E_eff)/r - n·R - Σ i_b and
    di_b/dt = w·dE_eff/dt - λ·i_b (the CPE ladder of surface.cpe_ladder, as simulate builds
    it), Radau at rtol 1e-12 with atol 1e-22 on the fractions, max_step a 4000th of a leg.
    The faradaic part is interval-averaged as simulate does; the charging part is
    c·dE_eff/dt + Σ i_b, dE_eff/dt by a central difference of the dense E_eff inside a leg
    and from Kirchhoff's law on the integrator's own node at a leg's ends (t = 0, vertices),
    where a difference across the jump in E_eff'' would be off by ~5e-6 of i_max.
    """
    cpl = model.couples[0]
    f = cpl.n * FARADAY / (GAS_CONSTANT * model.T_K)
    fag = FARADAY * area * model.Gamma_mol_cm2 * surface.MOL_CM2_TO_MOL_M2
    r = model.Ru_ohm * fag
    if cpe is not None:
        lad = surface.cpe_ladder(*cpe, surface.duration(wave), surface._output_dt(t, wave))
        lad = lad.scaled(fag)
        c, w, lam = lad.c_inf, lad.w, lad.lam
    else:
        c, w, lam = Cdl_F / fag, np.zeros(0), np.zeros(0)
    nb, a = len(w), cpl.alpha

    def kirchhoff(e, y):
        """The rate R = k_ox·x_R - k_red·x_O, its rate constants and dE_eff/dt."""
        eta = f * (y[2] - cpl.E0)
        ko, kr = cpl.ks_s * math.exp((1 - a) * eta), cpl.ks_s * math.exp(-a * eta)
        R = ko * y[0] - kr * y[1]
        return R, ko, kr, ((e - y[2]) / r - cpl.n * R - y[3:].sum()) / c

    def rhs(tt, y, e0, t0, s):
        R, _, _, dee = kirchhoff(e0 + s * (tt - t0), y)
        return np.concatenate([[-R, R, dee], w * dee - lam * y[3:]])

    def jac(tt, y, e0, t0, s):
        _, ko, kr, _ = kirchhoff(e0 + s * (tt - t0), y)
        dR = np.array([ko, -kr, f * ((1 - a) * ko * y[0] + a * kr * y[1])])
        J = np.zeros((3 + nb, 3 + nb))
        J[0, :3], J[1, :3] = -dR, dR
        dd = np.full(3 + nb, -1.0 / c)
        dd[:3] = -cpl.n * dR / c
        dd[2] -= 1.0 / (r * c)
        J[2] = dd
        J[3:] = np.outer(w, dd)
        J[3:, 3:] -= np.diag(lam)
        return J

    eta0 = f * (wave.E_start - cpl.E0)
    x_o = 1.0 / (1.0 + math.exp(-eta0))
    y = np.concatenate([[1.0 - x_o, x_o, wave.E_start], np.zeros(nb)])
    atol = np.concatenate([[1e-22, 1e-22, 1e-14], np.full(nb, 1e-14 / r)])
    runs = []
    for t0, t1, e0, s in surface._segments(wave):
        sol = solve_ivp(rhs, (t0, t1), y, method="Radau", jac=jac, args=(e0, t0, s),
                        rtol=1e-12, atol=atol, max_step=(t1 - t0) / 4000,
                        dense_output=True)  # fmt: skip
        assert sol.success, sol.message
        runs.append((t0, t1, e0, s, sol.sol))
        y = sol.y[:, -1]
    starts = np.array([q[0] for q in runs])

    def piece(tq):
        return np.clip(np.searchsorted(starts, tq, side="right") - 1, 0, len(runs) - 1)

    def state(tq):
        idx, out = piece(tq), np.empty((3 + nb, tq.size))
        for j in np.unique(idx):
            out[:, idx == j] = runs[j][4](tq[idx == j])
        return out

    st = state(t)
    h = 1e-8 * (t[-1] - t[0])
    dee = np.empty(t.size)
    for i, (tt, j) in enumerate(zip(t, piece(t))):
        t0, t1, e0, s, sol = runs[j]
        if tt - h < t0 or tt + h > t1:  # a leg's end: Kirchhoff's law on the node
            dee[i] = kirchhoff(e0 + s * (tt - t0), st[:, i])[3]
        else:
            dee[i] = (sol(tt + h)[2] - sol(tt - h)[2]) / (2 * h)
    far = surface._interval_average(t, lambda tq: cpl.n * state(tq)[1], wave)
    return fag * (far + c * dee + st[3:].sum(axis=0))


FAST_LAYER = SurfaceModel(
    couples=(SurfaceCouple(E0=0.17, ks_s=1e4, alpha=0.5),), Gamma_mol_cm2=1e-9, Ru_ohm=200.0
)
WIDE_CV = Waveform(technique="CV", E_start=-0.6, E_vertex=0.9, scan_rate_V_s=0.1)


@pytest.mark.parametrize("ks", [1e4, 1e6])
def test_cpe_behind_ru_matches_kirchhoffs_law_for_fast_couples(ks):
    """A CPE (Q 2e-5 F s^(α-1), α 0.9) behind R_u 200 Ω, wide CV: ≤ 1e-5 of i_max. The BDF
    path took the charging part as u/r - i_F on interpolated fractions, k·δx with k up to
    3e12 s⁻¹ at the window's end (E - E0' = -0.77 V): 7.3e-3 (k_s 1e4) and 0.73 (k_s 1e6)
    of i_max off; c·dE_eff/dt from u's BDF dense output
    measures ≤ 2.4e-8 here (5.1e-8 at k_s 1). Both run on the native core
    (k_s·t_scale ≥ DEVIATION_MIN_KT), the ladder a series element on the Kirchhoff row."""
    model = replace(FAST_LAYER, couples=(replace(FAST_LAYER.couples[0], ks_s=ks),))
    res = surface.simulate(model, AREA_KIN_LAYER, WIDE_CV, cpe=(2e-5, 0.9))
    assert res.metadata["surface_path"] == surface.CORE_PATH_NOTE
    ref = _kirchhoff_reference(model, AREA_KIN_LAYER, WIDE_CV, res.time, cpe=(2e-5, 0.9))
    assert np.max(np.abs(res.current - ref)) / np.max(np.abs(ref)) < 1e-5


@pytest.mark.parametrize("routed", [False, True], ids=["held", "core"])
def test_cpe_at_alpha_08_behind_ru_matches_kirchhoffs_law(routed, monkeypatch):
    """A CPE (Q 1e-5 F s^(α-1), α 0.8) behind R_u 500 Ω at k_s 1 s⁻¹, the layer's CV:
    ≤ 1e-5 of i_max. Not a limit (R_u → 0, α → 1): the branches must be driven by
    dE_eff/dt, not dE/dt, which moves the current by ~0.7 % here and passed every layer
    test. k_s·t_scale 0.26 is held on _ohmic_layer as shipped; with
    ROUTE_HELD_LAYERS_TO_CORE the core runs it with the ladder as a series element
    (absolute block), against the same reference."""
    monkeypatch.setattr(surface, "ROUTE_HELD_LAYERS_TO_CORE", routed)
    model = replace(FAST_LAYER, couples=(replace(FAST_LAYER.couples[0], ks_s=1.0),),
                    Ru_ohm=500.0)  # fmt: skip
    wave = _kin_layer_wave(0.1)
    res = surface.simulate(model, AREA_KIN_LAYER, wave, cpe=(1e-5, 0.8))
    assert ("surface_path" in res.metadata) is routed
    ref = _kirchhoff_reference(model, AREA_KIN_LAYER, wave, res.time, cpe=(1e-5, 0.8))
    assert np.max(np.abs(res.current - ref)) / np.max(np.abs(ref)) < 1e-5


@pytest.mark.parametrize("ks, ru", [(1e3, 500.0), (1e6, 200.0)])
def test_c_dl_behind_ru_matches_kirchhoffs_law_for_fast_couples(ks, ru):
    """C_dl 20 µF behind R_u, wide CV: ≤ 1e-5 of i_max. A wrong charging part was
    9.3e-3 off at k_s 1e6 s⁻¹; the C_dl = 0 test above leaves c·dE_eff/dt at ~1e-8 of
    the current, so it would not see a wrong charging part."""
    model = replace(FAST_LAYER, couples=(replace(FAST_LAYER.couples[0], ks_s=ks),), Ru_ohm=ru)
    res = surface.simulate(model, AREA_KIN_LAYER, WIDE_CV, Cdl_F=2e-5)
    ref = _kirchhoff_reference(model, AREA_KIN_LAYER, WIDE_CV, res.time, Cdl_F=2e-5)
    assert np.max(np.abs(res.current - ref)) / np.max(np.abs(ref)) < 1e-5


LAWS = {
    "single": SurfaceModel(couples=(SurfaceCouple(E0=0.1, ks_s=3.0, alpha=0.4),)),
    "chain-marcus": SurfaceModel(
        couples=(SurfaceCouple(ks_s=5.0, lambda_eV=0.6), SurfaceCouple(E0=0.25, ks_s=2.0, n=2))
    ),
    "dispersion": SurfaceModel(couples=(SurfaceCouple(ks_s=5.0),), sigma_E0_V=0.03),
    "frumkin": SurfaceModel(
        couples=(SurfaceCouple(ks_s=20.0, alpha=0.3),), lam=0.8, mu=-0.3, beta=0.2, gamma=0.1
    ),  # fmt: skip
    "square": SurfaceModel(
        couples=(SurfaceCouple(ks_s=5.0),),
        square=SurfaceSquare(ks_s=20.0, kH_ox=1e9, kH_red=1e10),
    ),
}


@pytest.mark.parametrize("name", sorted(LAWS))
@pytest.mark.parametrize("E", [-0.15, 0.12, 4.0])  # 4 V: past EXP_CAP for every couple
def test_layer_law_terms_match_finite_differences(name, E):
    """The law's Jacobian blocks (dz/dz, dz/dE_eff, d i_F/dz, d i_F/dE_eff) against central
    differences, inside and past the exponent cap; rates() agrees with terms()."""
    model = LAWS[name]
    law = surface._LayerLaw(model, Waveform("CV", -0.5, 0.6, 1.0))
    rng = np.random.default_rng(7)
    z = rng.uniform(0.1, 1.0, law.size)
    z = z.reshape(law.n_sites, law.n_states) / z.reshape(law.n_sites, -1).sum(1)[:, None]
    z = z.ravel()
    if name == "chain-marcus" and E == 4.0:
        E = 1.0  # inside the Marcus table (refused beyond it, by design)
    tm = law.terms(0.0, E, surface._NO_SPECIES, z)
    dz, cur = law.rates(E, z)
    np.testing.assert_allclose(dz, tm.dz, rtol=1e-12, atol=1e-12 * np.abs(tm.dz).max())
    assert cur == pytest.approx(tm.current, rel=1e-12, abs=1e-300)

    # The square's protonations are linear, K0·z with K0 up to 1e10 s⁻¹: taken off both sides
    # (K0 is a constant, not a derivative) so that the tolerance below is set by the
    # electron transfers (k_s 5-20 s⁻¹ at -0.15 V), not by K0.
    K0 = law.K0 if law.K0 is not None else np.zeros((law.size, law.size))

    def both(EE, zz):
        tt = law.terms(0.0, EE, surface._NO_SPECIES, zz)
        return np.concatenate([tt.dz - K0 @ zz, [tt.current]])

    an_z = np.vstack([tm.dz_dz - K0, tm.dcur_dz])
    # per row: rounding of a central difference is ~eps·|terms|/h, so each row is held to
    # 1e-6 of its own entries, never to a scale borrowed from another row or law
    row = np.abs(an_z).max(axis=1) * np.abs(z).max() + np.abs(both(E, z))
    h = 1e-7
    for j in range(law.size):
        e = np.zeros(law.size)
        e[j] = h
        fd = (both(E, z + e) - both(E, z - e)) / (2 * h)
        err = np.abs(an_z[:, j] - fd)
        assert np.all(err <= 1e-6 * np.abs(fd) + 1e-8 * row), (j, an_z[:, j], fd)
    hE = 1e-7
    fd = (both(E + hE, z) - both(E - hE, z)) / (2 * hE)
    an = np.concatenate([tm.dz_dE, [tm.dcur_dE]])
    np.testing.assert_allclose(an, fd, atol=1e-6 * max(np.abs(fd).max(), 1e-300) + 1e-12)


def test_single_couple_fast_path_equals_the_general_law():
    """The plain-float RHS of one Butler–Volmer couple is the vectorised law, to rounding."""
    law = surface._LayerLaw(LAWS["single"], Waveform("CV", -0.5, 0.6, 1.0))
    assert law.single is not None
    z = np.array([0.3, 0.7])
    for E in (-0.4, 0.1, 0.3, 5.0):
        fast = law.rates(E, z)
        law_general = surface._LayerLaw(LAWS["single"], Waveform("CV", -0.5, 0.6, 1.0))
        law_general.single = None
        slow = law_general.rates(E, z)
        np.testing.assert_allclose(fast[0], slow[0], rtol=1e-13)
        assert fast[1] == pytest.approx(slow[1], rel=1e-13)


def _check_ohmic_jac(fun, jac, args, tt, y, s, label):
    """_ohmic_layer's jac at (tt, y) against central differences of fun, steps 1e-6·s."""
    J = jac(tt, y, *args)
    J = J.toarray() if hasattr(J, "toarray") else np.asarray(J)
    fd = np.empty_like(J)
    for j in range(y.size):
        e = np.zeros(y.size)
        e[j] = 1e-6 * s[j]
        fd[:, j] = (fun(tt, y + e, *args) - fun(tt, y - e, *args)) / (2e-6 * s[j])
    # 1e-6 of the row's largest entry, plus the difference's own rounding, ~eps·(the row's
    # terms, Σ_k |J_ik|·s_k)/h_j: the ladder rows w·dE_eff/dt - λ·i_b cancel
    row = np.abs(fd).max(axis=1, keepdims=True)
    rounding = (np.abs(J) @ s)[:, None] / s[None, :]
    bad = np.abs(J - fd) > 1e-6 * row + 1e-8 * rounding
    assert not bad.any(), (label, tt, np.argwhere(bad).tolist())


@pytest.mark.parametrize(
    "name, kw",
    [("single", {}), ("frumkin", {"cpe": (2e-5, 0.9)}), ("chain-marcus", {"Cdl_F": 5e-6}),
     ("square", {"cpe": (2e-5, 0.9)}), ("dispersion", {"Cdl_F": 5e-6})],
)  # fmt: skip
def test_assembled_ohmic_jacobian_matches_finite_differences(monkeypatch, name, kw):
    """_ohmic_layer's jac (the u row -(1/r + ∂i_F/∂E)/c, the -∂z/∂E column, the CPE
    branches through _ladder_jac) against central differences of its rhs (a sign error
    there would only slow Radau or BDF, not fail an accuracy test). Checked before every
    solve, at y0 and at synthetic states, so that a wrong u row fails at once instead of
    crawling (a wrong row ran > 400 s when the check came only after the solve), then at
    states along the solution."""
    model = replace(LAWS[name], Gamma_mol_cm2=1e-9, Ru_ohm=300.0)
    wave = Waveform("CV", -0.5, 0.6, 0.1)
    law = surface._LayerLaw(model, wave)
    n_d = law.size
    rng = np.random.default_rng(3)
    calls = []
    real = surface.solve_ivp

    def spy(fun, span, y0, **kws):
        jac = kws.get("jac")
        ours = jac is not None and jac.__qualname__.startswith("_ohmic_layer.")
        if ours:
            # scales from the solver's atol: fractions 1, u r·i_scale, branches i_scale
            s = np.ones(y0.size)
            s[n_d:] = kws["atol"][n_d:] / surface.OHMIC_ATOL
            states = [(span[0], y0)]
            if not calls:  # off the rest state: u ±0.1·r·i_scale, fractions mixed, i_b ≠ 0
                for sign in (1.0, -1.0):
                    y = np.array(y0, float)
                    z = rng.uniform(0.2, 1.0, n_d).reshape(law.n_sites, law.n_states)
                    y[:n_d] = (z / z.sum(axis=1, keepdims=True)).ravel()
                    y[n_d] = sign * 0.1 * s[n_d]
                    y[n_d + 1 :] = -sign * 0.03 * s[n_d + 1 :]
                    states.append((0.5 * (span[0] + span[1]), y))
            for tt, y in states:
                _check_ohmic_jac(fun, jac, kws["args"], tt, y, s, name)
        sol = real(fun, span, y0, **kws)
        if ours:
            calls.append((fun, jac, kws["args"], sol))
        return sol

    monkeypatch.setattr(surface, "solve_ivp", spy)
    # _ohmic_layer itself (these layers are routed to the core)
    monkeypatch.setattr(surface, "_on_core", lambda *a: False)
    surface.simulate(model, AREA_KIN_LAYER, wave, **kw)
    assert calls, "the kinetic layer behind R_u did not run"
    for fun, jac, args, sol in (calls[0], calls[-1]):
        y_scale = np.abs(sol.y).max(axis=1)
        for k in np.linspace(1, sol.t.size - 1, 3).astype(int):
            y = sol.t[k], sol.y[:, k]
            s = np.maximum(np.maximum(np.abs(y[1]), y_scale), 1e-30)
            _check_ohmic_jac(fun, jac, args, y[0], y[1], s, name)
