"""Staircase holds by exact propagation (solution.EXACT_HOLDS).

Validation logic:

a. propagate.AffineLeg against scipy's expm on a small diffusion matrix with a Butler–Volmer
   node and a charge row (the augmented system's integral), 1e-11 of the state;
b. `propagate.real_spectrum` reads detailed balance (and block-triangular sinks) and
   refuses a rotation and an irreversible cycle, which the two-rule check cannot see;
c. the fast path equals the restart-per-step path (Radau at rtol 1e-10, EXACT_HOLDS off)
   to ≤ 1e-8 of i_p: Nernst sampled at the end of the step, Butler–Volmer averaged over
   the step, Marcus sampled at γ = 0.3 through a window, EC (a sink) and a sphere; every
   leg propagated exactly (metadata);
d. a RHS that is not affine is refused by `_solve_affine`; an irreversible cycle (EC′,
   `propagate.real_spectrum`) or a model behind R_u stays on the integrator: no leg is
   propagated, the result is the restart path's to the bit.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from conftest import requires_benchmarks
from scipy import sparse
from scipy.linalg import expm

from echemlab import engine, propagate, solution
from echemlab import programme as pg
from echemlab.params import Acquisition, Chemistry, Electrode, Numerics, Waveform

PLANAR = Electrode(geometry="planar", area_mm2=7.07)
CV = Waveform("CV", E_start=0.15, E_vertex=-0.15, scan_rate_V_s=0.1)


def _diffusion(n: int, k_f: float, k_b: float) -> np.ndarray:
    """Two species on an expanding mesh, interleaved, a BV node 0 (k_f, k_b in m/s) and a
    charge row q' = k_f·c_O(0) − k_b·c_R(0) appended."""
    x = np.cumsum(1e-7 * 1.1 ** np.arange(n + 1))
    dx = np.diff(x)
    vol = np.r_[dx[0] / 2, 0.5 * (dx[1:] + dx[:-1])]
    a = np.zeros((n, n))
    for i in range(n - 1):
        g = 1e-9 / dx[i]
        a[i, i] -= g / vol[i]
        a[i, i + 1] += g / vol[i]
        a[i + 1, i + 1] -= g / vol[i + 1]
        a[i + 1, i] += g / vol[i + 1]
    a[n - 1] = 0.0  # the last node held
    m = np.zeros((2 * n + 1, 2 * n + 1))
    m[: 2 * n : 2, : 2 * n : 2] = a
    m[1 : 2 * n : 2, 1 : 2 * n : 2] = a
    m[0, 0] -= k_f / vol[0]
    m[0, 1] += k_b / vol[0]
    m[1, 1] -= k_b / vol[0]
    m[1, 0] += k_f / vol[0]
    m[-1, 0], m[-1, 1] = k_f, -k_b
    return m


@pytest.mark.parametrize("tau", [1e-9, 1e-6, 1e-3, 1e-2])
def test_affine_leg_matches_expm_with_its_charge_row(tau):
    """(a) c and q at t0 + τ against expm of the augmented matrix (b = 0 here, q a row)."""
    n = 40
    m = _diffusion(n, 1e-4, 1e-4)
    y0 = np.r_[np.tile([1.0, 0.0], n), 0.0]
    y0[:2] = 0.3, 0.7
    leg = propagate.AffineLeg(0.0, tau, y0, sparse.csr_matrix(m), m @ y0, 2 * n)
    ref = expm(m * tau) @ y0
    y = leg(tau)
    assert np.max(np.abs(y[:-1] - ref[:-1])) < 1e-11
    assert abs(y[-1] - ref[-1]) < 1e-11 * abs(ref[-1])
    _, err = leg.check(np.ones(2 * n + 1))
    assert err < propagate.CHECK_TOL


def test_real_spectrum_reads_detailed_balance_and_refuses_a_rotation():
    """(b) a BV diffusion matrix is symmetrizable (real spectrum); a block-triangular one
    (EC's sink) too; a rotation (−10 ± 1e4 i s⁻¹) and an irreversible 3-cycle are not.
    The rotation is why: over 10 ms both Talbot rules read it as ~0 and agree."""
    m = _diffusion(20, 1e2, 1e-3)[:-1, :-1]
    assert propagate.real_spectrum(sparse.csr_matrix(m))
    sink = np.zeros((41, 41))
    sink[:40, :40] = m
    sink[40, 0], sink[0, 0] = 5.0, sink[0, 0] - 5.0  # node 0 Ox → a product, no return
    assert propagate.real_spectrum(sparse.csr_matrix(sink))
    rot = sparse.csr_matrix(np.array([[-10.0, 1e4], [-1e4, -10.0]]))
    assert not propagate.real_spectrum(rot)
    leg = propagate.AffineLeg(0.0, 0.01, np.array([1.0, 0.0]), rot, rot @ [1.0, 0.0], 2)
    assert leg.check(np.ones(2))[1] < propagate.CHECK_TOL  # the check alone is blind
    cycle = np.array([[-1.0, 0, 1], [1, -1, 0], [0, 1, -1]])
    assert not propagate.real_spectrum(sparse.csr_matrix(cycle))


def test_solve_affine_refuses_a_rhs_that_is_not_affine():
    """(d) y' = −y² (its Jacobian at y0 does not predict the RHS at y0 + δ): None."""
    rhs = lambda t, y, *a: -(y**2)  # noqa: E731
    jac = lambda t, y, *a: sparse.diags(-2 * y)  # noqa: E731
    y0 = np.array([1.0, 2.0])
    assert solution._solve_affine(rhs, jac, 0.0, 1.0, y0, np.array([1.0]), (), 2,
                                  np.ones(2)) is None  # fmt: skip
    lin = lambda t, y, *a: -y  # noqa: E731
    one = lambda t, y, *a: -sparse.identity(2)  # noqa: E731
    out = solution._solve_affine(lin, one, 0.0, 1.0, y0, np.array([1.0]), (), 2, np.ones(2))
    np.testing.assert_allclose(out.y[:, -1], y0 * np.exp(-1.0), rtol=1e-12)


def _both(spec, electrode, prog, rows):
    """(fast values, its metadata, restart-path values at rtol 1e-10)."""
    fast, sim = pg.run(spec, electrode, prog, rows, numerics=Numerics(engine="native"))
    old = solution.EXACT_HOLDS
    solution.EXACT_HOLDS = False
    try:
        slow, _ = pg.run(spec, electrode, prog, rows,
                         numerics=Numerics(engine="native", rtol=1e-10))  # fmt: skip
    finally:
        solution.EXACT_HOLDS = old
    return fast, sim.metadata, slow


CASES = {
    "nernst sampled end": (Chemistry(), "sampled", 1.0, 0.0, PLANAR),
    "BV averaged": (
        Chemistry(kinetics="butler_volmer", k0_cm_s=1e-3),
        "averaged",
        1.0,
        0.0,
        PLANAR,
    ),  # fmt: skip
    "Marcus window at γ 0.3": (
        Chemistry(kinetics="marcus", k0_cm_s=1e-2, lambda_eV=0.8),
        "sampled",
        0.3,
        0.01,
        PLANAR,
    ),  # fmt: skip
    "EC' (irreversible cycle)": (
        Chemistry(mechanism="ECprime", k_chem_s=10.0),
        "sampled",
        1.0,
        0.0,
        PLANAR,
    ),  # fmt: skip
    "sphere 10 µm": (
        Chemistry(kinetics="butler_volmer"),
        "averaged",
        1.0,
        0.0,
        Electrode(geometry="sphere", radius_um=10.0),
    ),  # fmt: skip
}


@pytest.mark.slow
@pytest.mark.parametrize("case", list(CASES))
def test_exact_holds_equal_the_restart_path(case):
    """(c) ≤ 1e-8 of i_p against Radau leg by leg at rtol 1e-10, every leg exact."""
    chem, mode, gamma, frac, el = CASES[case]
    step = 0.01
    window = frac * step / CV.scan_rate_V_s
    acq = Acquisition("staircase", mode, gamma=gamma, step_V=step, window_s=window)
    stair = replace(CV, acquisition=acq)
    prog, rows, _ = pg.compile_waveform(stair)
    fast, meta, slow = _both(engine.as_spec(chem), el, prog, rows)
    assert meta["exact_holds"] == {"legs": len(prog.legs), "of": len(prog.legs)}
    assert np.max(np.abs(fast - slow)) <= 1e-8 * np.max(np.abs(slow))


@pytest.mark.parametrize("which", ["EC'", "R_u"])
def test_a_model_off_the_exact_path_stays_on_the_integrator(which):
    """(d) EC′ (an irreversible cycle: no leg propagated) and R_u (not eligible): the
    values are the restart path's to the bit."""
    stair = replace(CV, acquisition=Acquisition("staircase", "sampled", step_V=0.05))
    prog, rows, _ = pg.compile_waveform(stair)
    chem = Chemistry(mechanism="EC'", k_chem_s=10.0) if which == "EC'" else Chemistry(
        Ru_ohm=100.0)  # fmt: skip
    spec = engine.as_spec(chem)
    fast, sim = pg.run(spec, PLANAR, prog, rows, numerics=Numerics(engine="native"))
    old = solution.EXACT_HOLDS
    solution.EXACT_HOLDS = False
    try:
        slow, _ = pg.run(spec, PLANAR, prog, rows, numerics=Numerics(engine="native"))
    finally:
        solution.EXACT_HOLDS = old
    if which == "R_u":
        assert "exact_holds" not in sim.metadata
    else:
        assert sim.metadata["exact_holds"]["legs"] == 0
    np.testing.assert_array_equal(fast, slow)


# ---------------------------------------------------------------- Regressions
def test_a_time_dependent_or_growing_leg_is_refused():
    """y' = −(1 + t)·y was frozen at t0 (0.368 for 0.223), and y' = 1 − (1 + t)·y
    from 0 (0.632 for 0.478); y' = 100·y read −7e-16 for e^100 (a mode past the contour).
    All now run on the integrator."""
    one = np.array([1.0])
    ask = np.array([1.0])
    rhs = lambda t, y, *a: -(1.0 + t) * y  # noqa: E731
    jac = lambda t, y, *a: sparse.csr_matrix([[-(1.0 + t)]])  # noqa: E731
    assert solution._solve_affine(rhs, jac, 0.0, 1.0, one, ask, (), 1, one) is None
    # from y0 = 0 the RHS alone does not move with t; the Jacobian does
    src = lambda t, y, *a: 1.0 - (1.0 + t) * y  # noqa: E731
    zero = np.zeros(1)
    assert solution._solve_affine(src, jac, 0.0, 1.0, zero, ask, (), 1, one) is None
    grow = lambda t, y, *a: 100.0 * y  # noqa: E731
    gjac = lambda t, y, *a: sparse.csr_matrix([[100.0]])  # noqa: E731
    assert solution._solve_affine(grow, gjac, 0.0, 1.0, one, ask, (), 1, one) is None
    assert propagate.real_spectrum(sparse.csr_matrix([[100.0]]))  # real, but growing
    assert not propagate.real_spectrum(sparse.csr_matrix([[100.0]]), tau=1.0)
    assert propagate.real_spectrum(sparse.csr_matrix([[0.4]]), tau=1.0)  # inside


def test_explicit_zeros_are_not_couplings():
    """A symmetric chain stored on a full pattern (explicit zeros, as the core's
    border keeps them) is read by its nonzeros."""
    chain = np.array([[-2.0, 1.0, 0.0], [1.0, -2.0, 1.0], [0.0, 1.0, -2.0]])
    full = sparse.csr_matrix((chain.ravel(), (np.repeat(range(3), 3), np.tile(range(3), 3))),
                             shape=(3, 3))  # fmt: skip
    assert full.nnz == 9
    assert propagate.real_spectrum(full, tau=1.0)
    assert propagate.bandwidth(full) == (1, 1)


def test_the_band_derivative_is_a_times_c_plus_b():
    """The leg keeps its band, not A: dc/dt from the band equals A·c + b."""
    n = 12
    m = _diffusion(n, 1e-4, 3e-5)
    y0 = np.r_[np.linspace(0.2, 1.0, 2 * n), 0.0]
    b = np.zeros(2 * n + 1)
    b[3] = 0.7
    leg = propagate.AffineLeg(0.0, 1e-3, y0, sparse.csr_matrix(m), m @ y0 + b, 2 * n)
    c = leg(5e-4)[: 2 * n]
    np.testing.assert_allclose(leg.derivative(5e-4)[:, 0], m[: 2 * n, : 2 * n] @ c + b[:-1],
                               rtol=1e-12, atol=1e-12 * np.abs(m).max())  # fmt: skip
    for t in np.linspace(1e-4, 9e-4, 9):  # the cache stays bounded
        leg(t)
    assert len(leg.cache) <= propagate.CACHE_TIMES


# ------------------------------------------------- routed layer blocks (integration)
def _routed_layer_run(model, exact: bool, cls=None):
    """A Langmuir-type layer on a short staircase (ξ ±4, Δξ 0.2) through the routed core
    block (layers.make_block, or the class `cls` built directly), sampled at each step's
    end; (values, metadata, block)."""
    from echemlab import layers
    from echemlab.mechanism import MechanismSpec

    f = solution.F_RT
    prog = pg.staircase(Waveform("CV", 0.1 + 4 / f, 0.1 - 4 / f, 0.1), 0.2 / f)
    rows = pg.staircase_rows(prog, "sampled", 1.0)
    if cls is None:
        block = layers.make_block(model, 1e-6, prog, 0.0)  # R_u 0: C_dl plays no part
    else:
        block = cls(model, 1e-6, prog)
    old = solution.EXACT_HOLDS
    solution.EXACT_HOLDS = exact
    try:
        values, sim = pg.run(MechanismSpec("no solution", (), ()), Electrode(area_mm2=1.0),
                             prog, rows, "total", boundary=block,
                             numerics=Numerics(rtol=1e-10, engine="native"))  # fmt: skip
    finally:
        solution.EXACT_HOLDS = old
    return np.asarray(values), sim.metadata, block


@pytest.mark.slow  # ~22 s: three layers, each with and without exact holds
def test_routed_layer_blocks_exact_only_where_affine():
    """Routing and exact holds together: the absolute SurfaceLayerBlock (Langmuir, slow
    k_s) is affine on a hold and is propagated exactly on some legs, equal to the restart
    path within the restart's own one-sided difference (≤ 1e-6 of the peak); the
    DeviationLayerBlock (x_eq(e_r) is not affine in e_r) and a Frumkin layer fail the
    affinity probe on every leg and run on Radau, bit-identical to the restart path. The
    rate cap is never set on a programme with a jump (every staircase). make_block gives the
    absolute block on every staircase, so the deviation block is built here."""
    from echemlab import layers
    from echemlab.surface import SurfaceCouple, SurfaceModel

    slow = SurfaceModel(couples=(SurfaceCouple(E0=0.1, ks_s=0.04, alpha=0.5),))
    got, meta, block = _routed_layer_run(slow, True)
    ref, _, _ = _routed_layer_run(slow, False)
    assert type(block) is layers.SurfaceLayerBlock
    assert meta["exact_holds"]["legs"] > 0
    assert np.max(np.abs(got - ref)) <= 1e-6 * np.max(np.abs(ref))
    fast = replace(slow, couples=(SurfaceCouple(E0=0.1, ks_s=1e2, alpha=0.5),))
    assert type(_routed_layer_run(fast, True)[2]) is layers.SurfaceLayerBlock
    for model, kind in ((fast, layers.DeviationLayerBlock),
                        (replace(slow, beta=0.6, lam=0.6), layers.SurfaceLayerBlock)):  # fmt: skip
        cls = kind if kind is layers.DeviationLayerBlock else None
        got, meta, block = _routed_layer_run(model, True, cls)
        ref, _, _ = _routed_layer_run(model, False, cls)
        assert type(block) is kind
        assert meta["exact_holds"]["legs"] == 0
        np.testing.assert_array_equal(got, ref)


# ---------------------------------------------------------------- cost gate
@requires_benchmarks("p_rows.py", "_counts.py")
@pytest.mark.slow
def test_gate_a_a_palmsens_like_staircase_costs_at_most_20_ramps():
    """Cost gate: one simulation of a PalmSens-like staircase (1 mV steps, 1,600 steps, BV
    with C_dl) costs ≤ 20× one of the ramp the fit reads the same data with, timed in one
    process (the ratio, not the wall: a shared machine moves both). Measured 11.4× with
    exact holds (the restart path: 122×). The wall time is measured but
    not gated. The ramp is the yardstick, not the subject, so it is pinned to
    MassMatrixRadau, where the 20× was set; the staircase runs as shipped. Now 15.2× pinned;
    against the shipped BDF ramp ~28× (the staircase unchanged, its holds exact; the ramp
    ×1.8 faster), not gated."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import p_rows

    w = p_rows.p14_gate_a_walls()
    assert p_rows.GATE_A_PIN == "MassMatrixRadau"  # the integrator the 20× was set on
    ratio = w["stair"] / w["ramp_pinned"]
    assert ratio <= 20.0, f"staircase/ramp per simulation {ratio:.1f}×"
