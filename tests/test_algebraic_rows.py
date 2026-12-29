"""Algebraic block rows in the native core.

The node-0 Nernst block (the production solution.NernstBlock, given here as the caller's
block): the reduction flux r is a block state with `algebraic = 2`, its row the constraint
g = w_O·c_O(0) − w_R·c_R(0) (bounded weights w_O = 1/(1+e^ϑ), w_R = e^ϑ/(1+e^ϑ),
ϑ = nF(E_eff − E⁰)/RT), node 0 keeps its storage, the flux is ∓r into O and R. Checked here:
the reversible closed forms (peak, ΔE_p, E_mid at unequal D) and Cottrell through it;
node-0 projection at a jump (amount kept, charge = Δ(electrons held at node 0)); the
multiplier's start; the algebraic E_eff row behind R_u (against the root, against the
independent C_dl = 0 state-space reference, and with the Nernst block); zero current at an
equilibrium start.

Closed forms: tests/_reversible_cv.py (semi-integration, Nicholson & Shain checked on the
rendered PDF there) and Cottrell (Compton 2014 eq. 4.12), as tests/test_core_weights.py.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from _kirchhoff_reference import legs_of_cv
from _kirchhoff_reference import run as reference_run
from _reversible_cv import F_RT, reversible_cv
from scipy.special import expit

from echemlab import engine, lumping, solution
from echemlab.mechanism import ElectronTransfer, MechanismSpec, SpeciesSpec
from echemlab.params import Chemistry, Electrode, Numerics, Waveform
from echemlab.programme import Programme

F = solution.FARADAY
EL = Electrode(area_mm2=1.0)
AREA = 1e-6  # m²
NATIVE = Numerics(engine="native")
CV = Waveform("CV", 0.5, -0.6, 0.1)  # E_1/2 − E_λ = 600 mV for E⁰ = 0, equal D
STEP = Waveform("CA", E_step=-0.5, duration_s=1.0)
T_STEP = np.linspace(0.0, 1.0, 1001)
DEFAULT_TOL = 5e-5


class NernstNode0(solution.NernstBlock):
    """The production node-0 Nernst block with one couple O + n e⁻ ⇌ R, given as the
    caller's block: r (mol m⁻² s⁻¹, reduction > 0) a multiplier, index 2 with E_eff
    prescribed, and a chosen r(0)."""

    def __init__(self, ox: int, red: int, E0: float = 0.0, n: int = 1, r_atol=1e-13, r0=0.0):
        """`ox`, `red`: species indices; `r0` the multiplier's initial value (any: the core
        recomputes it)."""
        super().__init__([(ox, red, E0, n)], r_atol)
        self.r0 = r0

    def initial(self, E_start, c_bulk):
        """r(0) as given (the core makes it consistent)."""
        return np.array([self.r0])


def _stopgap(*args, **kw):
    """solution.simulate with the k0-None transfers on the BV stand-in at reversible_k0
    (NERNST_ROWS off: the core before the Nernst rows)."""
    old = solution.NERNST_ROWS
    solution.NERNST_ROWS = False
    try:
        return solution.simulate(*args, **kw)
    finally:
        solution.NERNST_ROWS = old


def _bare(chem: Chemistry, Ru=0.0):
    """The resolved spec without its transfer (the block carries the couple)."""
    spec = lumping.reduce(engine.resolve(chem, None)).spec
    return replace(spec, transfers=(), Ru_ohm=Ru)


def _nernst_run(chem, wave, t=None, Ru=0.0, numerics=NATIVE, **kw):
    """The Nernst block on the bare spec."""
    spec = _bare(chem, Ru)
    names = [s.name for s in spec.species]
    blk = NernstNode0(names.index("Ox"), names.index("Red"), chem.E0,
                      **{k: kw.pop(k) for k in ("r0",) if k in kw})  # fmt: skip
    return solution.simulate(spec, EL, wave, t, numerics=numerics, boundary=blk, **kw)


def _peak(E, i, sign):
    """(E_p, i_p) of the extremum of sign·i, parabola through the top three points."""
    k = int(np.argmax(sign * i))
    a, b, c = sign * i[k - 1 : k + 2]
    d = 0.5 * (a - c) / (a - 2 * b + c)
    return E[k] + d * (E[k + 1] - E[k - 1]) / 2, sign * (b - 0.25 * (a - c) * d)


def _cv_peaks(res, t_vertex=11.0):
    """Cathodic and anodic (E_p, i_p)."""
    fwd = res.time <= t_vertex
    return (_peak(res.potential[fwd], res.current[fwd], -1),
            _peak(res.potential[~fwd], res.current[~fwd], +1))  # fmt: skip


def _chi(chem, i_p, v=0.1):
    """i_p / (nFAc*√(D_O·Fv/RT))."""
    D = chem.D_ox_cm2_s * 1e-4
    return abs(i_p) / (F * AREA * chem.c_ox_mM * math.sqrt(D * F_RT * v))


# ---------------------------------------------------------------- the block itself
def test_nernst_block_passes_check_block():
    """The test block's partials and current identity (check_block, the tolerances
    of tests/test_block_interface.py), at E⁰ and far on both sides."""
    blk = NernstNode0(0, 1)
    for E in (-0.3, 0.02, 0.4):
        err = solution.check_block(blk, 0.0, E, np.array([0.7, 0.3]), np.array([3e-5]))
        assert err["jacobian"] <= 1e-6, (E, err)
        assert err["outside"] <= 1e-9, (E, err)
        assert err["identity"] <= 1e-10, (E, err)
        assert err["current"] <= 1e-12, (E, err)
        assert err["dcur_dE"] <= 1e-12, (E, err)


# ---------------------------------------------------------------- closed forms
def test_a3_a4_nernst_row_against_the_exact_curve():
    """The reversible-CV peak (χ_c) ≤ 5e-5 and ΔE_p ≤ 0.3 mV through the exact Nernst row
    (measured 2.1e-5 and +0.004 mV on a prototype implementation); fewer than half the BV
    stopgap's RHS (measured 2444 against 6037). The BV stopgap is the reference of the
    step-count ratio, not the subject: it is pinned to MassMatrixRadau, where the ratio was
    set."""
    chem = Chemistry()
    res = _nernst_run(chem, CV)
    bv = _stopgap(lumping.reduce(engine.resolve(chem, None)).spec, EL, CV, numerics=NATIVE,
                  _integrator="MassMatrixRadau")  # fmt: skip
    assert res.metadata["integrator"]["nfev"] <= 0.5 * bv.metadata["integrator"]["nfev"]
    ref = reversible_cv(600.0)
    (epc, ipc), (epa, _) = _cv_peaks(res)
    assert abs(_chi(chem, ipc) / ref["chi_c"] - 1) <= DEFAULT_TOL
    assert abs(1e3 * (epa - epc) - ref["dEp_mV"]) <= 0.3
    assert res.metadata["algebraic"]["effective"] == [2]
    assert res.metadata["integrator"]["method"] == "MassMatrixRadau"


def test_a5_unequal_d_through_the_nernst_row():
    """E_mid at unequal D: D_R/D_O = 0.5376 (Kätelhön Fig. 1, caption p. 2595), E_mid and
    ΔE_p ≤ 0.2 and 0.3 mV, χ_c ≤ 5e-5."""
    chem = Chemistry(D_red_cm2_s=0.5376 * 7e-6)
    half = 1e3 * math.log(0.5376) / (2 * F_RT)
    ref = reversible_cv(600.0 + half, 0.5376)
    (epc, ipc), (epa, _) = _cv_peaks(_nernst_run(chem, CV))
    assert abs(1e3 * (epa + epc) / 2 - ref["Emid_mV"]) <= 0.2
    assert abs(1e3 * (epa - epc) - ref["dEp_mV"]) <= 0.3
    assert abs(_chi(chem, ipc) / ref["chi_c"] - 1) <= DEFAULT_TOL


def test_a1_cottrell_through_the_nernst_row():
    """The Cottrell step through the Nernst row: node 0 projected at the step, then
    −Cottrell ≤ 5e-5 at every output after it (as the core's BV: 2.4e-5 at 1 ms)."""
    chem = Chemistry()
    res = _nernst_run(chem, STEP, T_STEP)
    D = chem.D_ox_cm2_s * 1e-4
    ref = -F * AREA * chem.c_ox_mM * np.sqrt(D / (np.pi * T_STEP[1:]))
    assert np.max(np.abs(res.current[1:] - ref) / np.abs(ref)) <= DEFAULT_TOL
    assert len(res.metadata["algebraic"]["jumps"]) == 1


# ---------------------------------------------------------------- jumps and starts
def test_jump_projection_keeps_node0_amount_and_charges_the_step():
    """A staircase of jumps: at each, node 0's c_O + c_R is kept to round-off, and the
    charge the core adds to q_F (left/right limits of charge_at) equals F·A·vol₀·Σ
    flux_electrons·Δc(0), the electrons node 0 gave up."""
    chem = Chemistry(c_ox_mM=0.6, c_red_mM=0.4)
    legs = [(0.0, 0.5, -0.05, 0.0), (0.5, 1.0, 0.1, 0.0), (1.0, 1.5, -0.2, 0.0)]
    prog = Programme(legs=tuple(legs), E_start=0.2)
    t = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5])
    # the same run twice: a jump's time sampled as the left limit (end of the leg before)
    # and as the right one (start of the new leg)
    res = _nernst_run(chem, prog, t, charge=True)
    left = _nernst_run(chem, prog, t, out_legs=np.array([0, 0, 0, 1, 1, 2, 2]))
    vol0 = solution._metric(res.x, "box1Y", "planar", None)[0][0]
    jumps = res.metadata["algebraic"]["jumps"]
    assert [j["t"] for j in jumps] == [0.0, 0.5, 1.0]
    for k, tj, leg in ((2, 0.5, 1), (4, 1.0, 2)):
        before = np.array([left.profiles["Ox"][k, 0], left.profiles["Red"][k, 0]])
        after = np.array([res.profiles["Ox"][k, 0], res.profiles["Red"][k, 0]])
        assert abs(after.sum() - before.sum()) <= 4 * np.finfo(float).eps * before.sum()
        assert np.max(np.abs(after - before)) > 1e-3 * before.sum()  # a real move
        dq = F * AREA * vol0 * (0.5 * (after[0] - before[0]) - 0.5 * (after[1] - before[1]))
        q = res.charge_at
        at, which = np.array([tj]), np.array([leg])
        jump_q = q.charges(at, which)[0, 0] - q.charges(at, which, left=True)[0, 0]
        jump_b = q.charges(at, which)[1, 0] - q.charges(at, which, left=True)[1, 0]
        jq = [j["charge_C"] for j in jumps if j["t"] == tj][0]
        assert jq == pytest.approx(dq, rel=1e-9, abs=0)
        assert jump_q == pytest.approx(jq, rel=1e-9, abs=0)
        assert jump_b == pytest.approx(jq, rel=1e-9, abs=0)  # q_B: the block's own


def test_inconsistent_multiplier_start_survives():
    """The block's r(0) far off (0 and 1000× the peak flux scale): the core's start and,
    with REINIT_MULTIPLIERS off, the h-scaled index-2 error alone give the same curve
    (same χ_c either way)."""
    chem = Chemistry()
    base = _nernst_run(chem, CV)
    ip = np.max(np.abs(base.current))
    scale = chem.c_ox_mM * math.sqrt(chem.D_ox_cm2_s * 1e-4 * F_RT * 0.1)
    bad = _nernst_run(chem, CV, r0=1e3 * scale)
    assert np.max(np.abs(bad.current - base.current)) <= 1e-9 * ip
    # r(0) from the hidden constraint dg/dt = 0 at the start (nernst_routes.py's formula):
    # w_O·face_O − w_R·face_R − vol₀·(F/RT)·v·w_O·w_R·(c_O + c_R) at node 0
    vol0, gf = solution._metric(base.x, "box1Y", "planar", None)
    vol0, gf0 = vol0[0], gf[0]
    th = F_RT * (CV.E_start - chem.E0)
    wo, wr = expit(-th), expit(th)
    co, cr = base.profiles["Ox"][0, :2], base.profiles["Red"][0, :2]
    D = chem.D_ox_cm2_s * 1e-4
    r_hidden = (wo * D * gf0 * (co[1] - co[0]) - wr * D * gf0 * (cr[1] - cr[0])
                - vol0 * F_RT * (-0.1) * wo * wr * (co[0] + cr[0]))  # fmt: skip
    assert base.boundary_states[0, 0] == pytest.approx(r_hidden, rel=1e-8, abs=0)
    assert bad.boundary_states[0, 0] == pytest.approx(r_hidden, rel=1e-8, abs=0)
    old = solution.REINIT_MULTIPLIERS
    try:
        solution.REINIT_MULTIPLIERS = False
        raw = _nernst_run(chem, CV, r0=1e3 * scale)
    finally:
        solution.REINIT_MULTIPLIERS = old
    assert raw.boundary_states[0, 0] == 1e3 * scale  # left as given
    assert np.max(np.abs(raw.current[1:] - base.current[1:])) <= 2e-5 * ip


@pytest.mark.parametrize("Ru", [0.0, 1e3])
def test_equilibrium_start_carries_no_current(Ru):
    """A bulk at Nernst with E_start (Ox = Red, E = E⁰) held there
    carries no current at any output, with and without R_u (E_eff on its row)."""
    chem = Chemistry(c_ox_mM=0.5, c_red_mM=0.5)
    wave = Waveform("CA", E_start=0.0, E_step=0.0, duration_s=1.0)
    t = np.linspace(0.0, 1.0, 21)
    res = _nernst_run(chem, wave, t, Ru=Ru)
    scale = F * AREA * 0.5 * math.sqrt(chem.D_ox_cm2_s * 1e-4 * F_RT * 0.1)
    assert np.max(np.abs(res.current)) <= 1e-9 * scale
    assert res.metadata["algebraic"]["jumps"] == []


# ---------------------------------------------------------------- behind R_u at C = 0
def _bv_spec(ru):
    """The C_dl = 0 reference case (tests/test_kirchhoff_row.py): BV k⁰ 1e-4 m/s, α 0.5,
    1 mM Ox."""
    chem = Chemistry(kinetics="butler_volmer", k0_cm_s=1e-2, alpha=0.5, D_ox_cm2_s=1e-5,
                     D_red_cm2_s=1e-5, Ru_ohm=ru)  # fmt: skip
    return lumping.reduce(engine.resolve(chem, None)).spec


F4_CV = Waveform("CV", 0.4, -0.4, 0.1)
F4_T = np.linspace(0.0, 16.0, 641)


@pytest.mark.parametrize("ru", [1e3, 1e5])
def test_algebraic_eeff_row_matches_the_root(ru):
    """The algebraic E_eff row (`_kirchhoff="algebraic"`) on a current-function law: ≤ 1e-7
    of i_max from the root path's run at rtol 1e-10 (measured 6.4e-8 at 1 kΩ, 8.9e-8 at 100 kΩ;
    the root's own 4.5e-8, 9.5e-8), and ≤ 2e-7 from the root at the default rtol
    (measured 9.7e-8, 1.4e-7: the two forms' rtol-sized errors). The root-path
    references are pinned to MassMatrixRadau, where the bounds were set: they are not the
    subject."""
    spec = _bv_spec(ru)
    mmr = "MassMatrixRadau"
    fine = solution.simulate(spec, EL, F4_CV, F4_T, numerics=replace(NATIVE, rtol=1e-10),
                             _kirchhoff="root", _integrator=mmr)  # fmt: skip
    root = solution.simulate(spec, EL, F4_CV, F4_T, numerics=NATIVE, _kirchhoff="root",
                             _integrator=mmr)  # fmt: skip
    alg = solution.simulate(spec, EL, F4_CV, F4_T, numerics=NATIVE, _kirchhoff="algebraic")
    assert root.metadata["kirchhoff"] == "root" and alg.metadata["kirchhoff"] == "algebraic"
    # the default is the row, the same run
    default = solution.simulate(spec, EL, F4_CV, F4_T, numerics=NATIVE)
    assert default.metadata["kirchhoff"] == "algebraic"
    assert np.array_equal(default.current, alg.current)
    imax = np.max(np.abs(fine.current))
    assert np.max(np.abs(alg.current - fine.current)) <= 1e-7 * imax
    assert np.max(np.abs(alg.current - root.current)) <= 2e-7 * imax
    assert np.max(np.abs(alg.potential_eff - root.potential_eff)) <= 1e-6


@pytest.mark.slow
@pytest.mark.parametrize("ru", [50.0, 2000.0])
def test_f4_on_the_algebraic_row(ru):
    """The C_dl = 0 check on the algebraic E_eff row: C_dl = 0 exactly against the
    independent state-space reference on the core's mesh (box1), ≤ 1e-6 of i_p after t = 0 except
    the vertex sample (≤ 2e-6 there, as the root's test)."""
    spec = _bv_spec(ru)
    times = np.linspace(0.0, 16.0, 161)
    sim = solution.simulate(spec, EL, F4_CV, times, 0.0, NATIVE, _metric_scheme="box1",
                            _kirchhoff="algebraic")  # fmt: skip
    ref, _ = reference_run(sim.x, (1e-9, 1e-9), 1.0, 1e-4, 0.5, 0.0, AREA, ru, 0.0,
                           legs_of_cv(0.4, -0.4, 0.1), times, 0.4)  # fmt: skip
    ip = np.max(np.abs(ref))
    err = np.abs(sim.current - ref) / ip
    vertex = times == 8.0
    assert np.max(err[1:][~vertex[1:]]) <= 1e-6
    assert np.max(err[vertex]) <= 2e-6


def test_nernst_behind_ru_takes_the_algebraic_row():
    """The Nernst block behind R_u at C = 0 runs on the algebraic E_eff row (no current
    function: the root cannot) with r demoted to index 1, and meets the BV stopgap behind
    the same R_u (root path, 1.5e-5 of i_p from exact on a prototype implementation) within
    5e-5 of i_p."""
    chem = Chemistry()
    ru = 1e3
    res = _nernst_run(chem, CV, Ru=ru)
    assert res.metadata["kirchhoff"] == "algebraic"
    assert res.metadata["algebraic"]["effective"] == [1]
    bv = _stopgap(lumping.reduce(engine.resolve(replace(chem, Ru_ohm=ru), None)).spec, EL, CV,
                  res.time, numerics=NATIVE)  # fmt: skip
    ip = np.max(np.abs(bv.current))
    assert np.max(np.abs(res.current - bv.current)) <= 5e-5 * ip


@pytest.mark.parametrize("cdl", [0.0, 1e-7])
def test_nernst_behind_ru_with_cdl_and_rp(cdl):
    """The other run modes with the index-2 block, on a staircase: C_dl > 0 behind R_u
    (the ODE row: r stays index 2 and its multiplier reads dE_eff/dt through the
    differential E_eff; no projection, E_eff continuous) and C_dl = 0 (the algebraic row),
    both with R_p and the charges. Against the BV stopgap in the same mode: the current
    within 5e-5 of i_p after t = 0 (measured ≤ 3.1e-5) except, at C = 0, the samples at
    the jumps, where the Nernst row reads the exact right limit ΔE/R_u and the stopgap's
    flux form a difference over its first 4e-8 s (half of it); q_F within 5e-5 of its
    largest value (measured 2.7e-5), and q_F = q_B (no transfer)."""
    chem, ru, rp = Chemistry(), 1e3, 1e5
    legs = [(0.0, 0.4, 0.3, 0.0), (0.4, 0.8, -0.05, 0.0), (0.8, 1.2, 0.0, 0.0)]
    prog = Programme(legs=tuple(legs), E_start=0.3)
    t = np.linspace(0.0, 1.2, 1201)
    res = _nernst_run(chem, prog, t, Ru=ru, Cdl_F=cdl, R_p_ohm=rp, charge=True)
    assert res.metadata["algebraic"]["effective"] == ([2] if cdl else [1])
    assert res.metadata["algebraic"]["jumps"] == []
    bv = _stopgap(lumping.reduce(engine.resolve(replace(chem, Ru_ohm=ru), None)).spec, EL, prog,
                  t, cdl, NATIVE, R_p_ohm=rp, charge=True)  # fmt: skip
    ip = np.max(np.abs(bv.current))
    keep = t > 0 if cdl else (t > 0) & ~np.isin(t, (0.4, 0.8))
    assert np.max(np.abs(res.current - bv.current)[keep]) <= 5e-5 * ip
    if not cdl:  # the exact right limit at a jump behind R_u at C = 0
        jump = np.isin(t, (0.4, 0.8))
        step = (res.potential - res.potential_eff) / ru
        # Kirchhoff: the reported i_F + E_eff/R_p is the drop through R_u
        assert np.allclose(res.current[jump], step[jump], rtol=1e-6, atol=0)
    q, q_bv = res.charge_at.charges(t), bv.charge_at.charges(t)
    assert np.max(np.abs(q[0] - q[1])) <= 1e-12 * np.max(np.abs(q[0]))
    assert np.max(np.abs(q[0] - q_bv[0])) <= 5e-5 * np.max(np.abs(q_bv[0]))


def test_algebraic_switch_is_refused_off_c0():
    """`_kirchhoff="algebraic"` only at C = 0 behind R_u; BDF refuses algebraic rows."""
    spec = _bv_spec(1e3)
    with pytest.raises(ValueError, match="C = 0 behind R_u"):
        solution.simulate(spec, EL, F4_CV, None, 1e-6, NATIVE, _kirchhoff="algebraic")
    with pytest.raises(ValueError, match="'auto', 'algebraic' or 'root'"):
        solution.simulate(spec, EL, F4_CV, None, numerics=NATIVE, _kirchhoff="x")
    with pytest.raises(ValueError, match="needs a current function"):
        _nernst_run(Chemistry(), CV, Ru=1000.0, _kirchhoff="root")
    with pytest.raises(NotImplementedError, match="MassMatrixRadau"):
        _nernst_run(Chemistry(), CV, _integrator="BDF")


# ---------------------------------------------------------------- regressions
def test_eeff_law_is_refused_on_the_algebraic_row():
    """An R_u law reading E_eff loses the root's uniqueness check (8b) on the
    algebraic row, so it is refused there (Nernst block at C = 0, and the switch)."""
    from echemlab.elements import SigmoidResistance

    law = SigmoidResistance(R_red=1e3, R_ox=2e3, E_s=0.0, w=0.05)
    with pytest.raises(ValueError, match="uniqueness check"):
        _nernst_run(Chemistry(), CV, resistance=law)
    spec = replace(_bv_spec(1e3), Ru_ohm=0.0)
    with pytest.raises(ValueError, match="uniqueness check"):
        solution.simulate(spec, EL, F4_CV, None, numerics=NATIVE, resistance=law,
                          _kirchhoff="algebraic")  # fmt: skip


def test_index1_newton_converges_at_a_tight_scale():
    """For z² − 2 = 0 at rtol 1e-12, atol 1e-14 (a scale below a double's resolution of
    √2), Newton converges instead of exhausting its iterations."""

    def rhs(t, y, *a):
        return np.array([y[0] ** 2 - 2.0])

    def jac(t, y, *a):
        return np.array([[2.0 * y[0]]])

    y = solution._newton_index1(rhs, jac, np.array([1.0]), (0.0, 0.0, 0.0), np.array([0]),
                                np.array([1e-14]), 1e-12)  # fmt: skip
    assert y[0] == pytest.approx(math.sqrt(2.0), rel=4e-16, abs=0)


def test_projection_accepts_a_root_on_the_bound():
    """A constraint whose root empties a species (here g = c_R, root ξ = −vol₀
    with c = (1, 1), s = (−1, +1)) is found on the bound, not refused."""

    class EmptyRed(NernstNode0):
        def evaluate(self, t, E, c0, z, out, jac):
            super().evaluate(t, E, c0, z, out, jac)
            out.dz[0] = c0[1]

    blk = EmptyRed(0, 1)
    tm = solution.BoundaryTerms(blk.pattern, 1)
    vol0 = 1e-6
    y = np.array([1.0, 1.0, 0.0])
    y2, xi, q = solution._project_node0(blk, tm, np.array([2]), y, 0.0, 0.0, 2, 2, 3, vol0,
                                        blk.pattern.species)  # fmt: skip
    assert xi == pytest.approx(-vol0, rel=1e-12)
    assert y2[1] == 0.0 and y2[0] == pytest.approx(2.0, rel=1e-12)
    assert q == pytest.approx(F * vol0, rel=1e-12)  # oxidation: anodic


# ---------------------------------------------------------------- production block
EE = MechanismSpec(
    "EE",
    (SpeciesSpec("A", 7e-6, 1.0), SpeciesSpec("B", 7e-6, 0.0), SpeciesSpec("C", 7e-6, 0.0)),
    (ElectronTransfer("A", "B", 0.0), ElectronTransfer("B", "C", -0.15)),
)
EE_CV = Waveform("CV", 0.4, -0.6, 0.1)


def _resolved(chem: Chemistry):
    """The resolved spec, transfers kept (the core routes the k0-None ones)."""
    return lumping.reduce(engine.resolve(chem, None)).spec


def _fast_bv(spec, k0_cm_s=1e4):
    """Every transfer as Butler–Volmer at k0_cm_s (cm/s)."""
    return replace(spec, transfers=tuple(replace(t, k0_cm_s=k0_cm_s) for t in spec.transfers))


def test_k0_none_transfers_take_the_nernst_rows_where_e_eff_is_known():
    """Routing: a k0-None transfer is a Nernst row without R_u, with C_dl > 0
    behind R_u (index 2) and on the algebraic E_eff row at C = 0 (one couple, demoted to
    1), and on a staircase without R_u (exact holds on the rows); it stays BV at
    reversible_k0 on the root path (_kirchhoff "root", BDF), for two couples behind R_u
    at C = 0, for a cycle of transfers and with NERNST_ROWS off."""
    spec = _resolved(Chemistry())
    short = Waveform("CV", 0.3, -0.3, 1.0)
    rows = [{"ox": "Ox", "red": "Red"}]
    for kw, eff in (({}, [2]), ({"Cdl_F": 1e-7, "ru": 1e3}, [2]), ({"ru": 1e3}, [1])):
        sp = replace(spec, Ru_ohm=kw.pop("ru", 0.0))
        res = solution.simulate(sp, EL, short, numerics=NATIVE, **kw)
        assert res.metadata["nernst_rows"] == rows
        assert res.metadata["algebraic"]["effective"] == eff
    stairs = Programme(legs=((0.0, 0.1, 0.2, 0.0), (0.1, 0.2, -0.2, 0.0)), E_start=0.3)
    res = solution.simulate(spec, EL, stairs, numerics=NATIVE)
    assert res.metadata["nernst_rows"] == rows
    assert res.metadata["exact_holds"] == {"legs": 2, "of": 2}
    cycle = MechanismSpec("cycle", EE.species, EE.transfers + (ElectronTransfer("A", "C", -0.075,
                                                                                2),))  # fmt: skip
    for sp, wave, kw in (
        (replace(spec, Ru_ohm=1e3), short, {"_kirchhoff": "root"}),
        (spec, short, {"_integrator": "BDF"}),
        (replace(EE, Ru_ohm=1e3), short, {}),
        (cycle, short, {}),
    ):
        res = solution.simulate(sp, EL, wave, numerics=NATIVE, **kw)
        assert "nernst_rows" not in res.metadata
        assert res.metadata.get("algebraic", {"declared": []})["declared"] == []
    off = _stopgap(spec, EL, short, numerics=NATIVE)
    assert "nernst_rows" not in off.metadata


def test_a12_production_row_against_bv_and_the_closed_form():
    """The fast-BV-against-Nernst identity on the production row (engine default chemistry,
    1 mm², E_1/2 − E_λ = 600 mV): χ_c ≤ 5e-5 from the closed form, and BV at 100 cm/s within
    5e-5 of both peaks (6.1e-6 / 7.5e-6 measured; an earlier stand-in only compared BV with
    BV)."""
    chem = Chemistry()
    t = np.linspace(0.0, 22.0, 8801)
    row = solution.simulate(_resolved(chem), EL, CV, t, numerics=NATIVE)
    bv = solution.simulate(_resolved(replace(chem, kinetics="butler_volmer", k0_cm_s=100.0)),
                           EL, CV, t, numerics=NATIVE)  # fmt: skip
    (_, ipc), (_, ipa) = _cv_peaks(row)
    (_, bpc), (_, bpa) = _cv_peaks(bv)
    assert abs(_chi(chem, ipc) / reversible_cv(600.0)["chi_c"] - 1) <= DEFAULT_TOL
    assert abs(bpc / ipc - 1) <= DEFAULT_TOL and abs(bpa / ipa - 1) <= DEFAULT_TOL


def test_vertex_on_e0_reads_the_left_limit():
    """The rows are read in flux form with the transfers, so a vertex on E⁰ keeps
    the left-limit vertex rule: within 1e-5 of i_p of BV at 10⁴ cm/s at every sample,
    vertex included (measured 4.3e-7; the sampled multiplier read the new leg's half-cell
    storage, 5.6e-3). Behind 1 kΩ at C = 0, within 5e-5 of the root path's stand-in at
    every sample (1.5e-5, the stand-in's error; the re-solved vertex read 1.7e-4). The
    references (fast BV, the root path) are pinned to MassMatrixRadau, where the bounds
    were set: they are not the subject."""
    spec = _resolved(Chemistry())
    wave, t = Waveform("CV", 0.3, 0.0, 0.1), np.linspace(0.0, 6.0, 1201)
    mmr = "MassMatrixRadau"
    row = solution.simulate(spec, EL, wave, t, numerics=NATIVE)
    bv = solution.simulate(_fast_bv(spec), EL, wave, t, numerics=NATIVE, _integrator=mmr)
    assert np.max(np.abs(row.current - bv.current)) <= 1e-5 * np.max(np.abs(bv.current))
    sp = replace(spec, Ru_ohm=1e3)
    t = np.linspace(0.0, 22.0, 4401)
    row = solution.simulate(sp, EL, CV, t, numerics=NATIVE)
    root = solution.simulate(sp, EL, CV, t, numerics=NATIVE, _kirchhoff="root",
                             _integrator=mmr)  # fmt: skip
    assert row.metadata["nernst_rows"] and "nernst_rows" not in root.metadata
    assert np.max(np.abs(row.current - root.current)) <= DEFAULT_TOL * np.max(np.abs(root.current))


@pytest.mark.parametrize("ru, cdl, tol", [(0.0, 0.0, 1e-6), (1e3, 1e-7, 5e-6)])
def test_ee_two_rows_on_node0_match_fast_bv(ru, cdl, tol):
    """EE (A/B at 0 V, B/C at −0.15 V, B shared): two multipliers on node 0 against BV at
    10⁴ cm/s, CV and CA (after 1 ms), without R_u and behind 1 kΩ with C_dl = 0.1 µF
    (measured 2.8e-7 / 1.2e-8, and 2.3e-7 / 8.4e-7 of i_p)."""
    sp = replace(EE, Ru_ohm=ru)
    for wave, t in ((EE_CV, np.linspace(0.0, 20.0, 2001)),
                    (STEP, T_STEP)):  # fmt: skip
        row = solution.simulate(sp, EL, wave, t, cdl, NATIVE)
        bv = solution.simulate(_fast_bv(sp), EL, wave, t, cdl, NATIVE)
        assert row.metadata["algebraic"]["effective"] == [2, 2]
        sel = t > 1e-3
        err = np.max(np.abs(row.current - bv.current)[sel])
        assert err <= tol * np.max(np.abs(bv.current[sel]))


def test_ee_jump_moves_node0_by_the_vector_extent():
    """EE, a sweep to 0.4 V then a jump to −0.5 V: the vector projection (two extents)
    keeps node 0's A + B + C to round-off, its charge is −F·A·vol₀·Δ(c_B + 2c_C) (the
    electrons node 0 took, B holding one and C two) to 1e-9, in q_F, not in q_B (no
    caller's block); then 2-electron Cottrell from the jump within 5e-5 after 1 ms
    (measured 5.4e-6 on a CA)."""
    prog = Programme(legs=((0.0, 0.5, 0.45, -0.1), (0.5, 1.5, -0.5, 0.0)), E_start=0.45)
    t = np.concatenate([[0.0, 0.25, 0.5], 0.5 + np.geomspace(1e-3, 1.0, 60)])
    res = solution.simulate(EE, EL, prog, t, numerics=NATIVE, charge=True)
    left = solution.simulate(EE, EL, prog, t, numerics=NATIVE,
                             out_legs=np.where(t <= 0.5, 0, 1))  # fmt: skip
    jumps = res.metadata["algebraic"]["jumps"]
    assert [j["t"] for j in jumps] == [0.5]  # t = 0 starts at E_start: no jump there
    vol0 = solution._metric(res.x, "box1Y", "planar", None)[0][0]
    k = 2
    before = np.array([left.profiles[s][k, 0] for s in "ABC"])
    after = np.array([res.profiles[s][k, 0] for s in "ABC"])
    assert abs(after.sum() - before.sum()) <= 8 * np.finfo(float).eps * before.sum()
    assert np.max(np.abs(after - before)) > 0.1 * before.sum()  # a real move
    dq = -F * AREA * vol0 * ((after[1] - before[1]) + 2 * (after[2] - before[2]))
    assert jumps[0]["charge_C"] == pytest.approx(dq, rel=1e-9, abs=0)
    q = res.charge_at
    at, which = np.array([0.5]), np.array([1])
    jump = q.charges(at, which) - q.charges(at, which, left=True)
    assert jump[0, 0] == pytest.approx(dq, rel=1e-9, abs=0)
    assert jump[1, 0] == 0.0  # q_B: no caller's block
    tt = t[3:] - 0.5
    ref = -2 * F * AREA * 1.0 * np.sqrt(7e-10 / (np.pi * tt))
    # the bulk at 0.4 V is A alone to e^{-15.6}: the step's own Cottrell
    assert np.max(np.abs(res.current[3:] / ref - 1)) <= DEFAULT_TOL


def test_vector_projection_at_rest_and_on_node0():
    """The t = 0 projection with two rows at rest (G(0) = 0 exactly: A = B = C, both E⁰ at
    E) returns node 0 unchanged and raises nothing (the earlier scalar code raised on K > 1);
    off rest it lands every constraint on 0 with the amounts kept."""
    blk = solution.NernstBlock([(0, 1, 0.0, 1), (1, 2, 0.0, 1)])
    tm = solution.BoundaryTerms(blk.pattern, 2)
    vol0, idx = 1e-7, np.array([2, 2])
    y = np.array([0.5, 0.5, 0.5, 0.0, 0.0])
    y2, xi, q = solution._project_node0(blk, tm, idx, y, 0.0, 0.0, 3, 3, 5, vol0,
                                        blk.pattern.species)  # fmt: skip
    assert np.array_equal(y2, y) and xi == 0.0 and q == 0.0
    y2, xi, q = solution._project_node0(blk, tm, idx, y, 0.0, -0.1, 3, 3, 5, vol0,
                                        blk.pattern.species)  # fmt: skip
    blk.evaluate(0.0, -0.1, y2[:3], y2[3:], tm, False)
    assert np.max(np.abs(tm.dz)) <= 1e-14
    assert y2[:3].sum() == pytest.approx(1.5, rel=1e-15)
    assert q == pytest.approx(-F * vol0 * ((y2[1] - 0.5) + 2 * (y2[2] - 0.5)), rel=1e-9)


def test_a_callers_block_shares_node0_with_the_rows():
    """A layer (LawLayerBlock, two-couple chain) over a reversible solution couple: the core
    builds the composite, and the result reports the caller's part alone: its
    states (n_t, 3), its current and q_B, against the BV stand-in run within 5e-5 of the
    total's i_p and 1e-4 of the layer's (the stand-in's 1.5e-5); q_F carries both."""
    from echemlab.mixed import LawLayerBlock, MixedModel
    from echemlab.surface import SurfaceCouple, SurfaceModel

    sol = MechanismSpec("sol", (SpeciesSpec("Ox", 1e-5, 0.5), SpeciesSpec("Red", 1e-5)),
                        (ElectronTransfer("Ox", "Red", -0.1),))  # fmt: skip
    lay = SurfaceModel(couples=(SurfaceCouple(E0=0.1, ks_s=20.0),
                                SurfaceCouple(E0=0.35, ks_s=20.0, n=2)),
                       Gamma_mol_cm2=1e-10)  # fmt: skip
    wave = Waveform("CV", 0.6, -0.4, 0.1)
    t = np.linspace(0.0, 20.0, 1001)

    def run(sim):
        blk = LawLayerBlock(MixedModel(sol, lay), AREA, wave)
        return sim(sol, EL, wave, t, numerics=NATIVE, boundary=blk, charge=True)

    row, bv = run(solution.simulate), run(_stopgap)
    assert row.metadata["nernst_rows"] == [{"ox": "Ox", "red": "Red"}]
    assert row.metadata["algebraic"]["effective"] == [0, 0, 0, 2]
    assert row.boundary_states.shape == bv.boundary_states.shape == (t.size, 3)
    ip, il = np.max(np.abs(bv.current)), np.max(np.abs(bv.current_boundary))
    assert np.max(np.abs(row.current - bv.current)) <= DEFAULT_TOL * ip
    assert np.max(np.abs(row.current_boundary - bv.current_boundary)) <= 1e-4 * il
    q, q_bv = row.charge_at.charges(t), bv.charge_at.charges(t)
    assert np.max(np.abs(q[1] - q_bv[1])) <= 1e-4 * np.max(np.abs(q_bv[1]))
    assert np.max(np.abs(q[0] - q_bv[0])) <= DEFAULT_TOL * np.max(np.abs(q_bv[0]))


# ---------------------------------------------------------------- regressions
def test_projection_of_a_strongly_inverted_pair_converts_half():
    """A/B at −0.9 V and B/C at +0.9 V at E = 0, from A alone: |g| starts at 6e-16 mol/m³ (a
    weight of 6e-16), yet half of A must go to C. The closed form lands on [0.5, e^{−θ}/2·…,
    0.5] with both residuals 0 and the charge −F·vol₀·Δ(c_B + 2c_C); the generic Newton,
    whose Z·S is singular to 1e-15 there, refuses instead of keeping node 0 (it accepted
    [1, 0, 0] on the absolute residual)."""
    blk = solution.NernstBlock([(0, 1, -0.9, 1), (1, 2, 0.9, 1)])
    tm = solution.BoundaryTerms(blk.pattern, 2)
    vol0, idx, sp = 1e-7, np.array([2, 2]), blk.pattern.species
    y = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
    y2, xi, q = solution._project_node0(blk, tm, idx, y, 0.0, 0.0, 3, 3, 5, vol0, sp)
    ratio = expit(-0.9 * F_RT) / expit(0.9 * F_RT)
    assert y2[0] == pytest.approx(0.5, rel=1e-14) and y2[2] == pytest.approx(0.5, rel=1e-14)
    assert y2[1] == pytest.approx(0.5 * ratio, rel=1e-12)
    blk.evaluate(0.0, 0.0, y2[:3], y2[3:], tm, False)
    assert np.max(np.abs(tm.dz)) <= 1e-30
    assert q == pytest.approx(-F * vol0 * (y2[1] + 2 * y2[2]), rel=1e-12)
    S = np.array([[-1.0, 0.0], [1.0, -1.0], [0.0, 1.0]])
    with pytest.raises(RuntimeError, match="index-2 constraints"):
        solution._node0_newton(blk, tm, np.array([0, 1]), S, y[:3], y[3:], 0.0, 0.0, vol0, sp)


@pytest.mark.parametrize("b, c", [(0.5, 0.25), (2e-16, 1e-16)])
def test_newton_does_not_stop_on_rows_with_no_terms(b, c):
    """Affine rows g = (c_B − b, c_C − c) from (1, 0, 0) have no concentration terms there
    (|Z|·c = 0) yet g ≠ 0; the scaled residual read 0 and the generic Newton kept node 0
    (and at b, c ~ 1e-16 the first absolute rule did too). The block overrides evaluate(),
    so _project_node0 sends it to Newton, not to the Nernst closed form (it once returned
    (⅓, ⅓, ⅓)); node 0 lands on (1 − b − c, b, c), amounts kept."""

    class Affine(solution.NernstBlock):
        def evaluate(self, t, E, c0, z, out, jac):
            super().evaluate(t, E, c0, z, out, jac)
            out.dz[:] = (c0[1] - b, c0[2] - c)
            if jac:
                out.zc[:] = (0.0, 1.0, 0.0, 1.0)  # (A, B) for row 0, (B, C) for row 1

    blk = Affine([(0, 1, 0.0, 1), (1, 2, 0.0, 1)])
    tm = solution.BoundaryTerms(blk.pattern, 2)
    vol0, y = 1e-7, np.array([1.0, 0.0, 0.0, 0.0, 0.0])
    y2, _, _ = solution._project_node0(blk, tm, np.array([2, 2]), y, 0.0, 0.0, 3, 3, 5, vol0,
                                       blk.pattern.species)  # fmt: skip
    assert y2[1] == pytest.approx(b, rel=1e-9, abs=0)
    assert y2[2] == pytest.approx(c, rel=1e-9, abs=0)
    assert y2[:3].sum() == pytest.approx(1.0, rel=4e-16)
