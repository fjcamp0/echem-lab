"""Reversible surface layers as Nernst constraints (with the content floor
layers.LAYER_CONTENT_FLOOR).

layers.ReversibleLayerBlock holds λ = ln x per fraction and one multiplier per transition;
its rows are the Nernst (or Frumkin) constraints. Checked here:
- R_u = 0 against surface.simulate's closed form (Laviron 1979 for a Langmuir
  couple, the chain, dispersion, Frumkin and square isotherms), averaged and sampled;
- behind R_u against an independent reference: the same equilibrium layer reduced to one
  ODE in E_eff, dE_eff/dt = (E − E_eff)/(R_u·(C_dl + dQ_eq/dE)), on scipy's Radau (1e-5 of i_p
  at 10 V/s; the Butler–Volmer stand-in this replaces reached 1.1e-4);
- Feldberg 2011 eqs. 13–14 (test id e4): t_p ≅ √(2nR_uFΓA/|v|),
  i_p ≅ √(2nFΓA|v|/R_u), at ρ = i_p·R_u·F/RT ≥ 200, 5 % on i_p
  and t_p, d ln i_p/d ln v = 0.50 ± 0.02 between v and 4v;
- the floor's two a-priori bounds: books ≤ ε per unit of λ travelled below ln ε, per
  state; settled current where a content is below ε ≤ 4ε × the R_u = 0 Langmuir peak; and
  ε's effect on the Feldberg case;
- the block-internal projection at a jump without R_u (charge = F·Δelectrons), the C_dl > 0
  path (index 2 kept), the routing (the held "reversible" class lifted) and the index-1
  Newton's stall rule at a vertex.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.special import expit

from echemlab import layers, solution, surface
from echemlab.mechanism import MechanismSpec
from echemlab.params import Electrode, Numerics, Waveform
from echemlab.surface import FARADAY as F
from echemlab.surface import SurfaceCouple, SurfaceModel, SurfaceSquare

F_RT = F / (surface.GAS_CONSTANT * 298.15)
AREA = 1e-6  # m²
GAMMA = 1e-10  # mol cm⁻²
INF = math.inf
J3 = 1e-5  # of i_p
LANGMUIR = SurfaceModel(couples=(SurfaceCouple(E0=0.05, ks_s=INF),), Gamma_mol_cm2=GAMMA)
MODELS = {
    "langmuir": LANGMUIR,
    "n2": SurfaceModel(couples=(SurfaceCouple(E0=0.05, n=2, ks_s=INF),), Gamma_mol_cm2=GAMMA),
    "chain": SurfaceModel(
        couples=(SurfaceCouple(E0=-0.1, ks_s=INF), SurfaceCouple(E0=0.15, n=2, ks_s=INF)),
        Gamma_mol_cm2=GAMMA,
    ),
    "dispersion": replace(LANGMUIR, sigma_E0_V=0.03),
    "frumkin+": replace(LANGMUIR, lam=0.6, beta=0.6),
    "frumkin-": replace(LANGMUIR, lam=-1.0),
    "square": SurfaceModel(square=SurfaceSquare(), Gamma_mol_cm2=GAMMA),
}


def _miss(got, ref):
    """max |got − ref| over the reference's peak."""
    return float(np.max(np.abs(got - ref)) / np.max(np.abs(ref)))


def _times(wave, n=1801):
    """n output times over the programme."""
    return np.linspace(0.0, surface.duration(wave), n)


def _reference(model, wave, t, Cdl=0.0, Rp=INF, area=AREA):
    """(q_F(t) callable, C; sampled total current at t, A) of the equilibrium layer behind
    R_u reduced to one ODE in E_eff (module docstring), Q_eq from the block's own initial()
    (the isotherm in log space), dQ_eq/dE from the differentiated isotherm (c_eq). With R_p
    the row loses E_eff/R_p, and at C_dl = 0 E_eff starts at rest, E_start/(1 + R_u/R_p)
    (with C_dl > 0 at E_start, as the core's ODE row)."""
    blk = layers.ReversibleLayerBlock(replace(model, Ru_ohm=0.0), area, wave)

    def q_eq(E):
        """F·A·electrons at equilibrium at E (C)."""
        return F * area * float(blk.electrons(blk.initial(E, np.zeros(0))))

    def e_app(tt):
        """The applied potential."""
        return float(surface.potential_at(wave, np.array([tt]))[0])

    Ru, m, law = model.Ru_ohm, blk._m, blk.law

    def c_eq(E):
        """dQ_eq/dE (F), exact: dλ/dE from the differentiated isotherm, d g_k/dE = 0 per
        transition and Σ x·dλ = 0 per site (a difference of Q_eq loses it to round-off
        where the layer is saturated)."""
        lam = blk.initial(E, np.zeros(0))[:m]
        x = np.exp(lam)
        J = np.zeros((m, m))
        rhs_ = np.zeros(m)
        T = blk.src.size
        J[np.arange(T), blk.dst] += 1.0
        J[np.arange(T), blk.src] -= 1.0
        if blk.c_inter is not None:
            J[0, :2] -= blk.c_inter * x[:2]
        rhs_[:T] = blk.nf
        for s_ in range(law.n_sites):
            sl = slice(s_ * law.n_states, (s_ + 1) * law.n_states)
            J[T + s_, sl] = x[sl]
        dx = x * np.linalg.solve(J, rhs_)
        # Σ dx = 0 per site: N measured from each site's majority state, so a saturated
        # layer's tiny C is not a difference of O(1) terms
        n_rel = law.N[None, :] - law.N[np.argmax(x.reshape(law.n_sites, -1), axis=1)][:, None]
        w = blk.gamma * law.weights[:, None] * n_rel
        return F * area * float(np.sum(w.ravel() * dx))

    def rhs(tt, y):
        """dE_eff/dt."""
        # + 1e-20 F: a saturated layer's C underflows where Radau's Newton probes far E_eff
        # (C·|v| ≤ 1e-19 A, 1e-13 of these peaks)
        return [((e_app(tt) - y[0]) / Ru - y[0] / Rp) / (Cdl + c_eq(y[0]) + 1e-20)]

    e_start = e_app(0.0) / (1.0 + Ru / Rp) if Cdl == 0 else e_app(0.0)
    sol = solve_ivp(rhs, (t[0], t[-1]), [e_start], method="Radau", rtol=1e-11,
                    atol=1e-14, dense_output=True)  # fmt: skip
    assert sol.success

    def q(tq):
        """q_F at the times tq (C)."""
        return np.array([q_eq(e) for e in np.atleast_1d(sol.sol(np.atleast_1d(tq))[0])])

    return q, (surface.potential_at(wave, t) - sol.sol(t)[0]) / Ru


# ------------------------------------------------------------------- R_u = 0 closed forms
@pytest.mark.parametrize("name", sorted(MODELS))
def test_closed_form_without_ru(name):
    """Every reversible kind on the block (layers.simulate, averaged) against surface's
    closed form at 10 V/s, within J3 (measured ≤ 2.8e-6 at 0.1 and 10 V/s)."""
    model, wave = MODELS[name], Waveform("CV", -0.4, 0.5, 10.0)
    t = _times(wave)
    ref = surface.simulate(model, AREA, wave, t)
    got = layers.simulate(model, AREA, wave, t)
    assert got.metadata["layer_form"] == layers.REVERSIBLE_NOTE
    assert _miss(got.current, ref.current) <= J3


def test_sampled_current_without_ru():
    """The sampled current (dense electrons rule) of a Langmuir couple at 1 V/s against
    Laviron's closed form F·A·Γ·nf·x(1 − x)·v: within 5e-5 (measured 3.4e-5, as a
    prototype implementation; the averaged current is within 3e-6, the test above)."""
    wave = Waveform("CV", 0.3, -0.3, 1.0)
    t = np.linspace(0.0, 1.2, 4801)
    model = replace(LANGMUIR, couples=(SurfaceCouple(E0=0.0, ks_s=INF),))
    got = layers.simulate(model, AREA, wave, t, average=False)
    x = expit(F_RT * got.potential)
    q = F * AREA * GAMMA * 1e4
    ref = q * F_RT * x * (1 - x) * np.where(t <= 0.6, -1.0, 1.0)
    assert _miss(got.current, ref) <= 5e-5


# ------------------------------------------------------------- behind R_u, C_dl = 0 and > 0
@pytest.mark.parametrize("v, Ru", [(10.0, 20.0), (10.0, 200.0), (10.0, 2e4), (1.0, 2e3)])
def test_behind_ru_against_the_reduced_ode(v, Ru):
    """A Langmuir couple behind R_u through surface.simulate (routed to the block) against
    the one-ODE reference, averaged on the same bins: within J3 (measured ≤ 2.2e-6; BV at
    REVERSIBLE_KS_S was 1.1e-4 at 10 V/s)."""
    model, wave = replace(LANGMUIR, Ru_ohm=Ru), Waveform("CV", -0.3, 0.4, v)
    t = _times(wave, 2001)
    res = surface.simulate(model, AREA, wave, t)
    assert res.metadata["layer_form"] == layers.REVERSIBLE_NOTE
    q, _ = _reference(model, wave, t)
    assert _miss(res.current, surface._interval_average(t, q, wave)) <= J3


@pytest.mark.parametrize("name", ["chain", "dispersion", "frumkin+", "frumkin-", "square"])
def test_other_kinds_behind_ru(name):
    """The chain, a dispersion, Frumkin of either sign and the square behind 500 Ω at
    10 V/s against the one-ODE reference: within J3."""
    model, wave = replace(MODELS[name], Ru_ohm=500.0), Waveform("CV", -0.4, 0.5, 10.0)
    t = _times(wave)
    res = surface.simulate(model, AREA, wave, t)
    q, _ = _reference(model, wave, t)
    assert _miss(res.current, surface._interval_average(t, q, wave)) <= J3


def test_cdl_behind_ru_keeps_index_two():
    """C_dl > 0 behind R_u: E_eff is a state, the multiplier keeps index 2 (effective
    [0, 0, 2]); the sampled total current against the one-ODE reference with C_dl."""
    model, wave = replace(LANGMUIR, Ru_ohm=500.0), Waveform("CV", -0.3, 0.4, 10.0)
    t = _times(wave, 1401)
    res = layers.simulate(model, AREA, wave, t, Cdl_F=2e-8, average=False)
    assert res.metadata["algebraic"]["effective"] == [0, 0, 2]
    _, ref = _reference(model, wave, t, Cdl=2e-8)
    assert _miss(res.current[1:], ref[1:]) <= J3


def test_stalled_newton_at_a_vertex():
    """Behind 200 Ω at 0.1 V/s the vertex's index-1 Newton stalls at the Nernst row's
    round-off (|λ|·eps, 2e-3 of r's atol): solution.INDEX1_STALL accepts it (the run
    used to raise "did not converge in 30 iterations"), within J3."""
    model, wave = replace(LANGMUIR, Ru_ohm=200.0), Waveform("CV", -0.3, 0.4, 0.1)
    t = _times(wave, 1401)
    res = surface.simulate(model, AREA, wave, t)
    q, _ = _reference(model, wave, t)
    assert _miss(res.current, surface._interval_average(t, q, wave)) <= J3


# ---------------------------------------------------------- jump without R_u: projection
def _core(model, wave, t, **kw):
    """solution.simulate with the block (no species)."""
    blk = layers.ReversibleLayerBlock(model, AREA, wave, floor=kw.pop("floor", None))
    spec = MechanismSpec("layer", (), (), Ru_ohm=model.Ru_ohm)
    res = solution.simulate(spec, Electrode(area_mm2=AREA * 1e6), wave, t,
                            numerics=Numerics(engine="native"), boundary=blk, **kw)  # fmt: skip
    return res, blk


@pytest.mark.parametrize("name", ["langmuir", "chain"])
def test_jump_without_ru_projects_the_layer(name):
    """A potential step at R_u = 0 moves the layer onto its constraints along the
    multipliers' own flow: the jump charge is F·A·Δ(electrons at equilibrium) to 1e-9
    (one row; the chain's two by Newton on ξ ∈ R² to 1e-8, its floor's books) and the
    current after it is 0
    (this once raised NotImplementedError, "an index-2 row whose state sends no flux")."""
    model = MODELS[name]
    wave = Waveform("CA", E_start=0.3, E_step=-0.05, duration_s=0.1)
    res, blk = _core(model, wave, np.linspace(0.0, 0.1, 101), charge=True)
    jumps = res.metadata["algebraic"]["jumps"]
    assert len(jumps) == 1
    e = [float(blk.electrons(blk.initial(E, np.zeros(0)))) for E in (0.3, -0.05)]
    dq = F * AREA * (e[1] - e[0])
    # the chain's S0 starts at λ −27, below ln ε: the floor's books (≤ ε·6.5 of Γ) move
    # its charge by 2.3e-9 relative; one couple stays above ε (1e-12)
    rel = 1e-8 if name == "chain" else 1e-9
    assert jumps[0]["charge_C"] == pytest.approx(dq, rel=rel, abs=0.0)
    assert np.max(np.abs(res.current[1:])) <= 1e-9 * abs(dq) / 0.1
    lam = res.boundary_states[-1, : blk._m]
    g = lam[blk.dst] - lam[blk.src] - blk.nf * (-0.05 - blk.e0)
    assert np.max(np.abs(g)) <= 1e-9


# ----------------------------------------------------------------- Feldberg's asymptotes (e4)
def _e4(rho, v, floor=None):
    """(i_p, t_p − t(E⁰), Feldberg's i_p and t_p, ρ measured) of a symmetric CV ±(i_as·R_u
    + 0.5 V) behind the R_u that gives ρ at 1 V/s (R_u = (ρ·RT/F)²/(2FAΓ)), Γ 1e-10 mol
    cm⁻², 1 mm², through the block with the given floor."""
    q = F * AREA * GAMMA * 1e4
    Ru = (rho / F_RT) ** 2 / (2 * q)
    i_as, t_as = math.sqrt(2 * q * v / Ru), math.sqrt(2 * q * Ru / v)
    E_w = i_as * Ru + 0.5
    wave = Waveform("CV", E_w, -E_w, v)
    t = np.linspace(0.0, 4 * E_w / v, 20001)
    model = SurfaceModel(couples=(SurfaceCouple(E0=0.0, ks_s=INF),), Gamma_mol_cm2=GAMMA,
                         Ru_ohm=Ru)  # fmt: skip
    res, _ = _core(model, wave, t, floor=floor)
    k = int(np.argmin(res.current))
    i_p = -float(res.current[k])
    return i_p, t[k] - E_w / v, i_as, t_as, i_p * Ru * F_RT


def test_e4_feldberg_asymptote():
    """At ρ = i_p·R_u·F/RT ≥ 200 at the lower scan rate,
    i_p and t_p within 5 % of Feldberg's eqs. 14 and 13, and d ln i_p/d ln v = 0.50 ± 0.02
    between v and 4v (target ρ 215: measured ρ 207, i_p −3.3 %, t_p −1.1 %, slope 0.511;
    the asymptote is approached as ~1/√ρ)."""
    lo = _e4(215.0, 1.0)
    hi = _e4(215.0, 4.0)
    assert lo[4] >= 200.0
    for i_p, t_p, i_as, t_as, _ in (lo, hi):
        assert abs(i_p / i_as - 1) <= 0.05
        assert abs(t_p / t_as - 1) <= 0.05
    assert abs(math.log(hi[0] / lo[0]) / math.log(4.0) - 0.5) <= 0.02


# ------------------------------------------------------------------------- the floor
def test_floor_bounds_on_a_spent_layer():
    """The floor's two a-priori bounds, at ε = 1e-6 (so that they are well above round-off),
    behind 1e7 Ω (ρ ≈ 54: the peak near −1.3 V) on a CV from +3 V that spends the layer:
    the books — |1 − Σx| at every output ≤ ε × the λ path travelled below ln ε, summed
    over the states, and reached once the start's minority (λ_R ≈ −117) has left the floor
    (the layer then holds H_ε = 1 − ε·(that path), a state function: the spent O's path
    gives it back on the way down); the settled current where a content
    is below ε (before the wave and in the spent tail) ≤ 4ε × the R_u = 0 Langmuir peak
    n²F²AΓ|v|/4RT, and ≥ 0.9 of it (the floor's capacitance is that bound)."""
    eps, v, E_w = 1e-6, 1.0, 3.0
    model = SurfaceModel(couples=(SurfaceCouple(E0=0.0, ks_s=INF),), Gamma_mol_cm2=GAMMA,
                         Ru_ohm=1e7)  # fmt: skip
    wave = Waveform("CV", E_w, -E_w, v)
    t = np.linspace(0.0, 4 * E_w / v, 8001)
    res, blk = _core(model, wave, t, floor=eps)
    lam = res.boundary_states[:, : blk._m]
    below = np.minimum(lam, math.log(eps))
    path = np.cumsum(np.concatenate([[0.0], np.sum(np.abs(np.diff(below, axis=0)), axis=1)]))
    books = np.abs(1.0 - np.exp(lam).sum(axis=1))
    assert np.all(books <= eps * path * (1 + 1e-6) + 1e-12)
    out = int(np.argmax(np.all(lam > math.log(eps), axis=1)))  # both contents above ε
    assert out > 0 and books[out] >= 0.9 * eps * path[out]
    i_l = F * F_RT * AREA * GAMMA * 1e4 * v / 4
    E = res.potential
    pre = (E > 1.0) & (E < 2.9) & (t < 2 * E_w / v)  # x_R < ε, before the wave, settled
    tail = (E < -2.2) & (E > -2.9) & (t < 2 * E_w / v)  # spent: x_O < ε
    # the multiplier's current F·Γ·A·u (what flows through R_u); the reported current reads
    # d electrons/dt, the contents themselves, below the floor's
    u = np.abs(res.boundary_states[:, blk._m + blk.pivot]) * blk.fg * AREA
    for sel in (pre, tail):
        assert np.all(np.abs(res.current[sel]) <= 4 * eps * i_l * (1 + 1e-3))
        cur = u[sel]
        assert np.max(cur) <= 4 * eps * i_l * (1 + 1e-3)
        assert np.min(cur) >= 0.9 * 4 * eps * i_l


def test_floor_effect_on_e4():
    """ε's effect on the Feldberg case (ρ 215, 1 V/s): 1e-10 vs the shipped 1e-9 moves i_p by < 1e-5
    (measured 1.6e-6 sampled, ~1e-7 averaged through surface.simulate); 1e-6 vs 1e-9
    moves it by ~1e-4, which is the books' bound: the CV starts at +E_w (λ_R ≈ −nf·E_w ≈
    −220), so the layer books ε·(ln ε − λ_R) of Γ less, and i_p ∝ √Γ moves by half that
    (not < 5e-5, within its bound)."""
    assert layers.LAYER_CONTENT_FLOOR == 1e-9  # the shipped ε
    base = _e4(215.0, 1.0)
    tight = _e4(215.0, 1.0, floor=1e-10)
    loose = _e4(215.0, 1.0, floor=1e-6)
    # ½·ε·travel at 1e-9 is 1.1e-7; the sampled peak also carries the runs' different
    # steps (measured 1.6e-6 here): 1e-5, well under 5e-5 (the shipped ε is asserted
    # above, the effect bounded tighter than a 5e-5 target)
    assert abs(tight[0] / base[0] - 1) < 1e-5
    q = F * AREA * GAMMA * 1e4
    Ru = (215.0 / F_RT) ** 2 / (2 * q)
    E_w = math.sqrt(2 * q / Ru) * Ru + 0.5
    travel = F_RT * E_w + math.log(1e-6)  # λ_R from −nf·E_w up to ln ε
    shift = abs(loose[0] / base[0] - 1)
    assert shift <= 0.5 * 1e-6 * travel * 1.2
    assert shift >= 0.5 * 1e-6 * travel * 0.5


# ------------------------------------------------------------------------------- routing
def test_reversible_class_is_routed_behind_ru(monkeypatch):
    """surface._held_back does not hold a reversible layer behind R_u, at C_dl = 0
    and > 0, with a law that would have been refused at C_dl = 0 (K > 300 at
    REVERSIBLE_KS_S); layers.REVERSIBLE_AS_CONSTRAINTS False restores the hold and
    make_block's Butler–Volmer block."""
    wave = Waveform("CV", -0.3, 0.4, 1.0)
    for model in (replace(LANGMUIR, Ru_ohm=200.0), replace(MODELS["square"], Ru_ohm=200.0),
                  replace(MODELS["frumkin-"], Ru_ohm=200.0)):  # fmt: skip
        for cdl in (0.0, 1e-7):
            assert not surface._held_back(model, AREA, wave, cdl)
            assert surface._on_core(model, None, AREA, wave, cdl)
        assert isinstance(layers.make_block(model, AREA, wave, 0.0),
                          layers.ReversibleLayerBlock)  # fmt: skip
    model = replace(LANGMUIR, Ru_ohm=200.0)
    assert surface._cell_route(model, None, AREA, wave, 0.0) == ("layer", None)
    monkeypatch.setattr(layers, "REVERSIBLE_AS_CONSTRAINTS", False)
    assert surface._held_back(model, AREA, wave, 0.0)
    assert not isinstance(layers.make_block(model, AREA, wave, 0.0),
                          layers.ReversibleLayerBlock)  # fmt: skip


def test_initial_is_on_the_constraints_at_far_potentials():
    """initial() in log space: finite λ and every row's residual ≈ 0 at ±3 V and ±30 V
    (where e^λ underflows to 0), for the chain, the dispersion and Frumkin."""
    wave = Waveform("CV", -0.4, 0.5, 1.0)
    for name in ("chain", "dispersion", "frumkin+", "frumkin-"):
        blk = layers.ReversibleLayerBlock(MODELS[name], AREA, wave)
        for E in (-30.0, -3.0, 0.07, 3.0, 30.0):  # ±30 V: λ to −1e3 and below, e^λ = 0
            z = blk.initial(E, np.zeros(0))
            assert np.all(np.isfinite(z))
            out = solution.dense_terms(blk, 0.0, E, np.zeros(0), z)
            assert np.max(np.abs(out.dz[blk._m :])) <= 1e-9 * (1 + np.max(np.abs(z))), name
            x = np.exp(z[: blk._m]).reshape(blk.law.n_sites, -1).sum(axis=1)
            np.testing.assert_allclose(x, 1.0, rtol=1e-12, atol=0.0)


# ------------------------------------------------------------- stand-in and stall rule
def test_e_eff_law_at_cdl_zero_keeps_the_stand_in():
    """A law reading E_eff (SigmoidResistance) at C_dl = 0 is refused by
    the core beside algebraic block rows, so a reversible layer keeps the BV stand-in
    there (the constraint block would raise ValueError); at C_dl > 0 it
    runs as constraints."""
    from echemlab.elements import SigmoidResistance

    law = SigmoidResistance(100.0, 100.0, 0.0, 0.01)
    wave = Waveform("CV", -0.3, 0.4, 1.0)
    model = SurfaceModel(couples=(SurfaceCouple(ks_s=INF),), Gamma_mol_cm2=GAMMA)
    t = _times(wave, 401)
    res = surface.simulate(model, AREA, wave, t, resistance=law)
    assert np.all(np.isfinite(res.current))
    assert res.metadata["surface_path_held"] == surface.CELL_HELD_NOTES["reversible"]
    assert not layers.constraints_apply(math.inf, law, 0.0)
    assert layers.constraints_apply(math.inf, law, 1e-9)
    assert layers.constraints_apply(1e5, None, 1e-9)  # R_p on the block


def test_index1_stall_needs_a_round_off_residual():
    """The stall rule must not accept a Newton two-cycle on f(z) = (z/a)² + 0.75
    (no real root; a = atol = 1e-9, z0 = a/2: steps ±a, f = 1). The rule also asks every
    residual to be round-off of its row's terms, so this raises."""
    a = 1e-9

    def rhs(t, y, *args):
        """One algebraic row."""
        return np.array([(y[0] / a) ** 2 + 0.75])

    def jac(t, y, *args):
        """Its derivative."""
        return np.array([[2 * y[0] / a**2]])

    with pytest.raises(RuntimeError, match="did not converge"):
        solution._newton_index1(rhs, jac, np.array([a / 2]), (0.0, 0.0, 0.0), np.array([0]),
                                np.array([a]), 1e-8)  # fmt: skip


# ------------------------------------------------------------- R_p on the block
@pytest.mark.parametrize("Ru, Rp", [(1e-2, 1e3), (1e-2, 1e5), (3e-2, 1e3), (3e-2, 1e5)])
def test_rp_behind_a_small_ru_on_the_block(Ru, Rp):
    """A grid that once failed (Γ 1e-8 mol cm⁻², 7.2 mm², CV −0.4 → 0.4 V at 0.1 V/s): the
    block stopped ("step size") because the core projected the layer at E_start, off its
    rest point E_start/(1 + R_u/R_p) (solution._rest_projection). Now routed to the block
    and, against the one-ODE reference with R_p, the faradaic part averaged within J3
    (measured ≤ 1.7e-6) and the total within J3 of its peak."""
    area = 7.2e-6
    model = SurfaceModel(couples=(SurfaceCouple(E0=0.0, ks_s=INF),), Gamma_mol_cm2=1e-8,
                         Ru_ohm=Ru)  # fmt: skip
    wave = Waveform("CV", -0.4, 0.4, 0.1)
    t = _times(wave, 1601)
    res, far = layers._simulate_parts(model, area, wave, t, R_p_ohm=Rp)
    assert res.metadata["layer_form"] == layers.REVERSIBLE_NOTE
    q, tot = _reference(model, wave, t, Rp=Rp, area=area)
    ref_far = surface._interval_average(t, q, wave)
    assert _miss(far, ref_far) <= J3
    # the total: the faradaic average plus R_p's sampled E_eff/R_p (the reference's E_eff
    # from its sampled total), off the vertex, where its dense output crosses the kink
    e_eff = surface.potential_at(wave, t) - Ru * tot
    keep = t != t[len(t) // 2]
    assert _miss(res.current[keep], (ref_far + e_eff / Rp)[keep]) <= J3


def test_rest_projection_starts_without_current():
    """At C_dl = 0 behind R_u with R_p the run starts at rest: E_eff(0) = E_start/(1 +
    R_u/R_p), the layer carrying no current, so the sampled total at t = 0 is E_eff/R_p
    (with E_eff(0) = E_start the layer would discharge E_start/R_p at once)."""
    Ru, Rp = 1e-2, 1e3
    model = SurfaceModel(couples=(SurfaceCouple(E0=0.0, ks_s=INF),), Gamma_mol_cm2=1e-8,
                         Ru_ohm=Ru)  # fmt: skip
    wave = Waveform("CV", -0.4, 0.4, 0.1)
    blk = layers.ReversibleLayerBlock(model, 7.2e-6, wave)
    spec, el = MechanismSpec("s", (), (), Ru_ohm=Ru), Electrode(area_mm2=7.2)
    sim = solution.simulate(spec, el, wave, t_eval=np.linspace(0.0, 16.0, 161), boundary=blk,
                            R_p_ohm=Rp)  # fmt: skip
    e_rest = -0.4 / (1.0 + Ru / Rp)
    assert sim.potential_eff[0] == pytest.approx(e_rest, abs=1e-12)
    assert abs(sim.current_boundary[0]) <= 1e-9 * abs(e_rest / Rp)


@pytest.mark.parametrize("Ru, Rp", [(500.0, 1e6), (500.0, 1e8), (1e-2, 1e3)])
def test_square_with_rp(Ru, Rp):
    """A reversible square with R_p, within J3 of the one-ODE reference: behind 500 Ω
    (2.5e-5 before the block's step limits, `breakpoints`: started at rest, Radau's first
    step spanned 0.021 s and q_F was interpolated across it) and behind 1e-2 Ω (λ_O −20.2
    at rest: the index-1 Newton's start stalled above the multiplier's atol on round-off,
    INDEX1_STALL's |J⁻¹|·noise allowance)."""
    model, wave = replace(MODELS["square"], Ru_ohm=Ru), Waveform("CV", -0.4, 0.5, 10.0)
    t = _times(wave)
    _, far = layers._simulate_parts(model, AREA, wave, t, R_p_ohm=Rp)
    q, _ = _reference(model, wave, t, Rp=Rp)
    assert _miss(far, surface._interval_average(t, q, wave)) <= J3


def test_rp_with_cdl_and_with_a_mixing_law():
    """R_p beside C_dl > 0 (E_eff a state, index 2 kept; sampled total vs the reference
    starting at E_start) and beside a content-reading law at C_dl = 0 (the rest potential a
    fixed point of R_u(θ); faradaic averaged vs the law's one-ODE reference): within J3
    (measured ≤ 7.6e-7 and 5.0e-7)."""
    from echemlab.elements import MixingResistance

    wave = Waveform("CV", -0.3, 0.4, 10.0)
    t = _times(wave, 1401)
    model = replace(LANGMUIR, Ru_ohm=500.0)
    res = layers.simulate(model, AREA, wave, t, Cdl_F=2e-8, R_p_ohm=1e5, average=False)
    assert res.metadata["algebraic"]["effective"] == [0, 0, 2]
    _, ref = _reference(model, wave, t, Cdl=2e-8, Rp=1e5)
    assert _miss(res.current, ref) <= J3
    r_red, r_ox, rp, e0 = 300.0, 900.0, 1e5, 0.05

    def r_of(E):
        """R_u(θ(E)) at equilibrium."""
        th = expit(F_RT * (E - e0))
        return r_red * (1 - th) + r_ox * th

    def c_of(E):
        """The layer's capacitance at E (F)."""
        x = expit(F_RT * (E - e0))
        return F * AREA * GAMMA * 1e4 * F_RT * x * (1 - x)

    law = MixingResistance(r_red, r_ox)
    res, far = layers._simulate_parts(replace(LANGMUIR, Ru_ohm=r_ox), AREA, wave, t,
                                      R_p_ohm=rp, resistance=law)  # fmt: skip
    assert res.metadata["layer_form"] == layers.REVERSIBLE_NOTE
    x = wave.E_start
    for _ in range(100):
        x = wave.E_start / (1 + r_of(x) / rp)

    def e_app(tt):
        """The applied potential."""
        return float(surface.potential_at(wave, np.array([tt]))[0])

    sol = solve_ivp(lambda tt, y: [((e_app(tt) - y[0]) / r_of(y[0]) - y[0] / rp)
                                   / (c_of(y[0]) + 1e-20)],
                    (0.0, t[-1]), [x], method="Radau", rtol=1e-11, atol=1e-14,
                    dense_output=True)  # fmt: skip

    def q(tq):
        """q_F at the times tq (C)."""
        return F * AREA * GAMMA * 1e4 * expit(F_RT * (sol.sol(np.atleast_1d(tq))[0] - e0))

    assert _miss(far, surface._interval_average(t, q, wave)) <= J3


def test_rest_potential_with_a_steep_mixing_law():
    """The rest potential with a content-reading law is a root, not a fixed point:
    MixingResistance(100, 10000) on a couple at E⁰ 0.15 V from 0.4 V with R_p 1 kΩ makes a
    fixed-point iteration diverge (slope −2.4 at the rest point 0.1188 V), so it is
    bracketed: E_eff(0) at the root of (E − x) = R(θ(x))·x/R_p."""
    from scipy.optimize import brentq

    from echemlab.elements import MixingResistance

    law, rp, e0, es = MixingResistance(100.0, 1e4), 1e3, 0.15, 0.4
    model = SurfaceModel(couples=(SurfaceCouple(E0=e0, ks_s=INF),), Gamma_mol_cm2=GAMMA,
                         Ru_ohm=1e4)  # fmt: skip
    wave = Waveform("CV", es, -0.2, 1.0)
    blk = layers.ReversibleLayerBlock(model, AREA, wave)
    sim = solution.simulate(MechanismSpec("s", (), (), Ru_ohm=0.0), Electrode(area_mm2=1.0),
                            wave, t_eval=_times(wave, 41), boundary=blk, resistance=law,
                            R_p_ohm=rp)  # fmt: skip

    def resid(x):
        """(E − x) − R(θ(x))·x/R_p at equilibrium."""
        th = expit(F_RT * (x - e0))
        return (es - x) - (100.0 * (1 - th) + 1e4 * th) * x / rp

    x = brentq(resid, 0.0, es, xtol=1e-15)
    assert x == pytest.approx(0.118806108, abs=1e-8)
    assert sim.potential_eff[0] == pytest.approx(x, abs=1e-10)


def test_index1_stall_allowance_is_bounded():
    """A differential column's |J·y| (1e15·d) must not inflate the
    round-off allowance of the stall rule, which would then accept a two-cycle 0 → 1 → 0 of
    g = x³ − 2x + 2 + 1e15·(d − 1) (g = 2 there; the root is −1.769). The allowance stops
    at INDEX1_STALL_SIZE_MAX tolerances, so this raises."""

    def rhs(t, y, *args):
        """One algebraic row x and one differential state d."""
        return np.array([y[0] ** 3 - 2 * y[0] + 2 + 1e15 * (y[1] - 1), 0.0])

    def jac(t, y, *args):
        """Its derivatives."""
        return np.array([[3 * y[0] ** 2 - 2, 1e15], [0.0, 0.0]])

    with pytest.raises(RuntimeError, match="did not converge"):
        solution._newton_index1(rhs, jac, np.array([0.0, 1.0]), (0.0, 0.0, 0.0), np.array([0]),
                                np.array([1e-9, 1e-9]), 1e-8)  # fmt: skip
