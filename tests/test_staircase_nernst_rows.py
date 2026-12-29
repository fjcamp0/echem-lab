"""Node-0 Nernst rows on staircases without R_u, held exactly.

Validation logic:

a. `_solve_affine` with index-2 rows (`alg`) on a closed-form DAE: one cell, two species
   exchanging with a bath at rates a and b, held at Nernst by a multiplier r, a charge row
   q' = r. The sum S = c_O + c_R relaxes as S∞ + (S0 − S∞)e^{−λt} with λ = a·w_R + b·w_O
   and S∞ = a·c_b/λ (w_O c_O = w_R c_R, w_O + w_R = 1 split it), r = w_O·(S' + b·S), and q
   is r's integral: state, multiplier, charge and derivative to 1e-10.
b. a block of that form whose G·B is singular (the constraint reads no species its
   multiplier feeds) is refused (None): the caller runs the integrator.
c. SWV, DPV and NPV without R_u on a reversible couple run on the Nernst rows (metadata
   `nernst_rows`) with every leg held exactly (`exact_holds`), within 5e-5 of the peak
   datum of the BV stand-in (NERNST_ROWS off; the stand-in's own error class); they used
   to keep the stand-in.
d. the exact holds equal the same rows on the integrator (EXACT_HOLDS off, MassMatrixRadau)
   to 1e-6 of the peak, for one couple and for EE (two rows sharing B);
e. ECE (one-way chemistry between the two rows' blocks) stays exact; a staircase the
   propagator refuses (EC′: B → A sits on B·G's coupling, _reduce_index2) runs its rows on the
   integrator with consistent multipliers (the exact attempt skips them, the fallback
   computes them): within 5e-5 of the stand-in's peak.
f. with equilibrium rows (`equilibrium="algebraic"`) a staircase without R_u takes
   the Nernst rows too, on the integrator: the exact holds
   eliminate the Nernst multipliers only, not the ρ of every node; the run equals the
   lumped model's (held exactly) to 1e-6 of i_p.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from scipy import sparse
from scipy.special import expit

from echemlab import engine, lumping, propagate, pulse, solution
from echemlab.mechanism import ChemicalStep, ElectronTransfer, MechanismSpec, SpeciesSpec
from echemlab.params import Acquisition, Chemistry, Electrode, Numerics, Pulse, Waveform

NAT = Numerics(engine="native")
EL = Electrode(area_mm2=1.0)
WAVES = {
    "SWV": Waveform(
        "SWV",
        E_start=0.25,
        pulse=Pulse(E_end=-0.25, step_V=0.02, t_pulse_s=0.01, amplitude_V=0.025),
    ),  # fmt: skip
    "DPV": Waveform(
        "DPV",
        E_start=0.25,
        pulse=Pulse(E_end=-0.25, step_V=0.02, t_pulse_s=0.05, t_base_s=0.5, pulse_V=-0.05),
    ),  # fmt: skip
    "NPV": Waveform(
        "NPV",
        E_start=0.25,
        pulse=Pulse(E_end=-0.25, step_V=0.02, t_pulse_s=0.05, t_base_s=0.5, E_base=0.25),
    ),  # fmt: skip
}
EE = MechanismSpec(
    "EE",
    (SpeciesSpec("A", 7e-6, 1.0), SpeciesSpec("B", 7e-6, 0.0), SpeciesSpec("C", 7e-6, 0.0)),
    (ElectronTransfer("A", "B", 0.0), ElectronTransfer("B", "C", -0.15)),
)
ECE = MechanismSpec(
    "ECE",
    tuple(SpeciesSpec(n, 7e-6, c) for n, c in (("A", 1.0), ("B", 0.0), ("C", 0.0), ("D", 0.0))),
    (ElectronTransfer("A", "B", 0.0), ElectronTransfer("C", "D", -0.2)),
    (ChemicalStep("first_order", ("B",), ("C",), 10.0),),
)
EC_CAT = MechanismSpec(
    "EC'",
    (SpeciesSpec("A", 7e-6, 1.0), SpeciesSpec("B", 7e-6, 0.0)),
    (ElectronTransfer("A", "B", 0.0),),
    (ChemicalStep("first_order", ("B",), ("A",), 5.0),),
)


def _spec(src):
    """The resolved spec of a Chemistry or a MechanismSpec (k0-None transfers kept)."""
    return lumping.reduce(engine.resolve(src, None)).spec


def _run(spec, wave, rows=True, exact=True):
    """pulse.run with NERNST_ROWS and EXACT_HOLDS set, both restored."""
    old = solution.NERNST_ROWS, solution.EXACT_HOLDS
    solution.NERNST_ROWS, solution.EXACT_HOLDS = rows, exact
    try:
        return pulse.run(spec, EL, wave, numerics=NAT)
    finally:
        solution.NERNST_ROWS, solution.EXACT_HOLDS = old


# ------------------------------------------------------------- a, b: the reduced leg
A_RATE, B_RATE, C_BATH, THETA = 3.0, 0.7, 2.0, 1.2  # s⁻¹, s⁻¹, mol m⁻³, ϑ = nF(E − E⁰)/RT
W_O, W_R = expit(-THETA), expit(THETA)


def _cell(feeds=True):
    """rhs and jac of y = (c_O, c_R, r, q): c_O' = a(c_b − c_O) − r, c_R' = −b·c_R + r,
    0 = w_O·c_O − w_R·c_R, q' = r. `feeds` False: r feeds neither species (G·B = 0)."""
    s = 1.0 if feeds else 0.0
    J = np.array([[-A_RATE, 0.0, -s, 0.0], [0.0, -B_RATE, s, 0.0],
                  [W_O, -W_R, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])  # fmt: skip
    b = np.array([A_RATE * C_BATH, 0.0, 0.0, 0.0])

    def rhs(t, y):
        """J·y + b."""
        return J @ y + b

    def jac(t, y):
        """J."""
        return sparse.csr_matrix(J)

    return rhs, jac


def _closed(t, s0, q0):
    """(c_O, c_R, r, q) and (dc_O, dc_R) of the cell's DAE in closed form."""
    lam = A_RATE * W_R + B_RATE * W_O
    s_inf = A_RATE * C_BATH / lam
    e = np.exp(-lam * t)
    s = s_inf + (s0 - s_inf) * e
    ds = -lam * (s0 - s_inf) * e
    r = W_O * (ds + B_RATE * s)
    int_s = s_inf * t + (s0 - s_inf) * (1.0 - e) / lam
    q = q0 + W_O * (s - s0 + B_RATE * int_s)
    return np.array([W_R * s, W_O * s, r, q]), np.array([W_R * ds, W_O * ds])


def test_reduced_leg_closed_form():
    """State, multiplier, charge and dc/dt of the reduced hold match the closed form."""
    rhs, jac = _cell()
    s0, q0 = 0.4, 0.1
    y0 = np.array([W_R * s0, W_O * s0, 123.0, q0])  # r0 arbitrary: the hold computes it
    t0, t1 = 2.0, 2.8
    ask = np.array([t0, 2.1, 2.45, t1])
    sol = solution._solve_affine(rhs, jac, t0, t1, y0, ask, (), 3, np.full(4, 10.0),
                                 alg=np.array([2]))  # fmt: skip
    assert sol is not None
    assert isinstance(sol.sol, propagate.ReducedLeg)
    want = np.array([_closed(t - t0, s0, q0)[0] for t in ask]).T
    assert np.max(np.abs(sol.y - want) / np.maximum(np.abs(want), 1.0)) < 1e-10
    tt = np.array([2.2, 2.7])
    d = sol.sol.derivative(tt)
    assert d.shape == (3, 2)
    d_want = np.array([_closed(t - t0, s0, q0)[1] for t in tt]).T
    assert np.max(np.abs(d[:2] - d_want)) < 1e-10 * np.max(np.abs(d_want))
    # dr/dt = R·dx/dt: here r = w_O·(S' + b·S) with S' = −λ(S − S∞), so dr/dt = w_O(b − λ)S'
    lam = A_RATE * W_R + B_RATE * W_O
    ds = d_want.sum(axis=0)
    assert np.allclose(d[2], W_O * (B_RATE - lam) * ds, rtol=1e-9, atol=0.0)


def test_reduced_leg_refuses_singular_coupling():
    """A multiplier that feeds no species the constraint reads: no exact hold."""
    rhs, jac = _cell(feeds=False)
    y0 = np.array([0.2, 0.2, 0.0, 0.0])
    sol = solution._solve_affine(rhs, jac, 0.0, 1.0, y0, np.array([0.0, 1.0]), (), 3,
                                 np.full(4, 1e-3), alg=np.array([2]))  # fmt: skip
    assert sol is None


# ------------------------------------------------------------- c-e: the core's runs
@pytest.mark.parametrize("tech", ["SWV", "DPV", "NPV"])
def test_pulse_without_ru_runs_exact_rows(tech):
    """A reversible couple's pulse without R_u: rows, every leg exact, near the stand-in."""
    spec = _spec(Chemistry())
    rows = _run(spec, WAVES[tech])
    meta = rows.sim.metadata
    assert meta.get("nernst_rows") == [{"ox": "Ox", "red": "Red"}]
    assert meta["exact_holds"]["legs"] == meta["exact_holds"]["of"] > 1
    stand = _run(spec, WAVES[tech], rows=False)
    assert stand.sim.metadata.get("nernst_rows") is None
    peak = np.max(np.abs(stand.datum))
    assert np.max(np.abs(rows.datum - stand.datum)) <= 5e-5 * peak


@pytest.mark.parametrize("src", [Chemistry(), EE], ids=["E", "EE"])
def test_exact_rows_equal_integrator_rows(src):
    """The exact holds against the same rows on MassMatrixRadau (EXACT_HOLDS off)."""
    spec = _spec(src)
    wave = WAVES["SWV"]
    fast = _run(spec, wave)
    slow = _run(spec, wave, exact=False)
    assert fast.sim.metadata["exact_holds"]["legs"] == fast.sim.metadata["exact_holds"]["of"]
    assert slow.sim.metadata.get("exact_holds", {"legs": 0})["legs"] == 0
    assert slow.sim.metadata.get("nernst_rows") == fast.sim.metadata.get("nernst_rows")
    peak = np.max(np.abs(slow.datum))
    assert np.max(np.abs(fast.datum - slow.datum)) <= 1e-6 * peak


def test_refused_hold_runs_rows_on_integrator():
    """EC′ (B → A on B·G's coupling, refused by _reduce_index2): rows on the integrator,
    with the multipliers the exact attempt skipped, near the stand-in."""
    spec = _spec(EC_CAT)
    short = Pulse(E_end=-0.15, step_V=0.04, t_pulse_s=0.01, amplitude_V=0.025)
    wave = Waveform("SWV", E_start=0.25, pulse=short)
    rows = _run(spec, wave)
    assert rows.sim.metadata.get("nernst_rows") is not None
    assert rows.sim.metadata["exact_holds"]["legs"] == 0
    stand = _run(spec, wave, rows=False)
    peak = np.max(np.abs(stand.datum))
    assert np.max(np.abs(rows.datum - stand.datum)) <= 5e-5 * peak


def _two_state(a_xx, b, g):
    """rhs and jac of y = (x1, x2, r): x' = A_xx·x + b·r, 0 = g·x."""
    J = np.zeros((3, 3))
    J[:2, :2], J[:2, 2], J[2, :2] = a_xx, b, g

    def rhs(t, y):
        """J·y."""
        return J @ y

    def jac(t, y):
        """J."""
        return sparse.csr_matrix(J)

    return rhs, jac


def test_reduced_leg_refuses_coupling_on_the_rows_couplings():
    """A_xx coupling the two species B·G couples passed the
    proxy guard at κ = 1 while the reduced matrix had the eigenvalue +0.44; both Talbot
    rules missed the growth over 250 s (e^110) and the hold was accepted near zero."""
    a_xx = np.array([[-5.45, 2.29], [1.69, -0.8]])
    rhs, jac = _two_state(a_xx, np.array([-1.0, 1.0]), np.array([0.8, -0.2]))
    y0 = np.array([0.2, 0.8, 0.0])
    sol = solution._solve_affine(rhs, jac, 0.0, 250.0, y0, np.array([0.0, 250.0]), (), 3,
                                 np.full(3, 1e-3), alg=np.array([2]))  # fmt: skip
    assert sol is None


def test_reduced_leg_derivative_with_interleaved_multiplier():
    """A multiplier between the propagated states; the
    derivative read the lifted layout as the reduced one ((−1, −3, −6) for (−1, −3, −4))."""
    A = sparse.csr_matrix(np.diag([-1.0, -2.0, 0.0]))  # x = (c1, c2, q), q' = 0
    x0 = np.array([1.0, 2.0, 0.0])
    leg = propagate.ReducedLeg(0.0, 1.0, x0, A, A @ x0, 2, 4, np.array([0, 2, 3]),
                               np.array([1]), np.array([[3.0, 0.0, 0.0]]), np.zeros(1))  # fmt: skip
    d = leg.derivative(0.0)[:, 0]
    assert np.allclose(d, [-1.0, -3.0, -4.0], rtol=1e-12, atol=1e-12)


def test_one_way_chemistry_between_couples_stays_exact():
    """ECE: B → C at node 0 couples the two rows' blocks one way only, outside B·G's
    pattern; a first form of the check refused every leg (22 s for 2 s)."""
    spec = _spec(ECE)
    rows = _run(spec, WAVES["SWV"])
    meta = rows.sim.metadata
    assert len(meta["nernst_rows"]) == 2
    assert meta["exact_holds"]["legs"] == meta["exact_holds"]["of"]
    stand = _run(spec, WAVES["SWV"], rows=False)
    peak = np.max(np.abs(stand.datum))
    assert np.max(np.abs(rows.datum - stand.datum)) <= 5e-5 * peak


def test_reduced_leg_refuses_non_dissipative_rows():
    """G·B ≥ 0 (a multiplier fed with the wrong sign): B·G is no BV coupling, refused."""
    rhs, jac = _two_state(np.diag([-1.0, -2.0]), np.array([1.0, -1.0]), np.array([0.8, -0.2]))
    y0 = np.array([0.2, 0.8, 0.0])
    sol = solution._solve_affine(rhs, jac, 0.0, 1.0, y0, np.array([0.0, 1.0]), (), 3,
                                 np.full(3, 1e-3), alg=np.array([2]))  # fmt: skip
    assert sol is None


# ------------------------------------------------------------- f: beside equilibrium rows
def test_staircase_with_equilibrium_rows_runs_nernst_rows_on_the_integrator():
    """CE (A ⇌ B fast, K = 1; B/R at Nernst) on a staircase CV without R_u: Nernst rows
    beside the ρ rows, no leg exact (the ρ sit past the charges, outside _reduce_index2's
    form), equal to the lumped CE (one Nernst row, every leg exact) to 1e-6 of i_p, sampled
    mid-step. Main had kept the BV stand-in here (5.9e-6 off the lumped model)."""
    kb = 1e9 / 2  # k_f + k_b = 1e9 s⁻¹, K = 1
    spec = MechanismSpec(
        "CE",
        (SpeciesSpec("A", 1e-5, 0.5), SpeciesSpec("B", 1e-5, 0.5), SpeciesSpec("R", 1e-5, 0.0)),
        (ElectronTransfer("B", "R", 0.0),),
        (ChemicalStep("reversible", ("A",), ("B",), kb, kb=kb, fast=True),),
    )
    e0 = math.log(0.5) / solution.F_RT  # the apparent E0
    wave = replace(Waveform("CV", e0 + 0.2, e0 - 0.3, 0.1),
                   acquisition=Acquisition("staircase", "sampled", step_V=0.02))  # fmt: skip
    t = np.r_[0.0, (np.arange(50) + 0.5) * 0.2]  # mid-step: away from each jump
    el = Electrode(area_mm2=7.07)
    rows = solution.simulate(spec, el, wave, t_eval=t, equilibrium="algebraic")
    lumped = solution.simulate(lumping.reduce(spec).spec, el, wave, t_eval=t)
    assert rows.metadata.get("nernst_rows") == [{"ox": "B", "red": "R"}]
    assert rows.metadata.get("exact_holds", {"legs": 0})["legs"] == 0
    assert lumped.metadata["exact_holds"]["legs"] == lumped.metadata["exact_holds"]["of"]
    gap = np.max(np.abs(rows.current - lumped.current)) / np.max(np.abs(lumped.current))
    assert gap <= 1e-6


def test_staircase_beside_rate_form_equilibrium_rows_keeps_the_stand_in():
    """Fast A ⇌ B, B/R at Nernst, R/S and A/S at finite k0: no exact electron weights over
    the fast step, so a Nernst row beside the ρ rows is refused (ValueError, as on a CV).
    A staircase without R_u keeps the BV stand-in it ran on before the Nernst rows were
    held exactly, and completes."""
    kb = 1e9 / 2
    spec = MechanismSpec(
        "CE+",
        tuple(
            SpeciesSpec(n, 7e-6, c) for n, c in (("A", 0.5), ("B", 0.5), ("R", 0.0), ("S", 0.0))
        ),  # fmt: skip
        (
            ElectronTransfer("B", "R", 0.0),
            ElectronTransfer("R", "S", 0.0, k0_cm_s=0.01),
            ElectronTransfer("A", "S", 0.0, k0_cm_s=0.01),
        ),  # fmt: skip
        (ChemicalStep("reversible", ("A",), ("B",), kb, kb=kb, fast=True),),
    )
    spec.validate()
    cv = Waveform("CV", 0.15, -0.15, 1.0)
    stair = replace(cv, acquisition=Acquisition("staircase", "sampled", step_V=0.05))
    t = np.arange(0.025, 0.6, 0.05)
    got = solution.simulate(spec, EL, stair, t_eval=t, equilibrium="algebraic")
    assert got.metadata.get("nernst_rows") is None
    assert np.all(np.isfinite(got.current))
    old = solution.NERNST_ROWS
    solution.NERNST_ROWS = False  # the stand-in everywhere: the model main ran here
    try:
        ref = solution.simulate(spec, EL, stair, t_eval=t, equilibrium="algebraic")
    finally:
        solution.NERNST_ROWS = old
    np.testing.assert_array_equal(got.current, ref.current)
    with pytest.raises(ValueError, match="fix one ratio twice"):
        solution.simulate(spec, EL, cv, t_eval=t, equilibrium="algebraic")


def test_assumptions_name_the_stand_in_classes_as_routed():
    """The run's assumption text lists where a k0-None transfer stays BV: no
    longer every staircase without R_u (those are held exactly), but the
    one beside rate-form equilibrium rows, and one couple beside a block with algebraic
    rows behind R_u at C_dl = 0 (the rank argument for the Nernst rows), besides two or more."""
    text = next(a for a in solution.ASSUMPTIONS if "Butler–Volmer at k0" in a)
    assert "a staircase without R_u," not in text
    assert "beside rate-form equilibrium rows and no block with algebraic rows" in text
    assert "or one beside a block with algebraic rows" in text
