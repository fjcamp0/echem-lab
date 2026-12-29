"""The Jacobian's age on a sweep leg (solution.JAC_MAX_AGE_V).

A resolution check found the wide-window CV (n·E = ±1 V, ψ = 10) at Normal off by
6.5 % of i_p for one sample on the reverse sweep. Cause: the Jacobian taken at the vertex
(1 V past E⁰) was kept for 840 mV of the reverse sweep, because neither Radau nor BDF
refreshes J while Newton converges, and on these rows (linear in the state) it converges
under any J. The error estimate, filtered through that far stiffer matrix, stopped seeing
the electrode node: the current drifted, then jumped back when a failed Newton refreshed J.
The fix caps J's age on a sweep: the vendored integrators refresh J at an accepted step once
it is JAC_MAX_AGE_V old (option `jac_max_age`, in MassMatrixRadau and in the vendored BDF);
scipy's Radau, the one upstream integrator left, runs the leg in pieces of JAC_PIECE_V,
each on a fresh J.
"""

import math

import numpy as np
import pytest

from echemlab import bdf, convergence, engine, integrators, solution
from echemlab.params import NUMERICS_PRESETS, Chemistry, Electrode, Numerics, Waveform

F_RT = 96485.33212 / (8.314462618 * 298.15)
# tests/test_numerics.py's wide-window case: n·E = ±1 V, ψ = 10
WIDE_CHEM = Chemistry(
    D_ox_cm2_s=1e-5,
    D_red_cm2_s=1e-5,
    kinetics="butler_volmer",
    k0_cm_s=10 * math.sqrt(math.pi * 1e-5 * F_RT * 1.0),
)
WIDE_WAVE = Waveform(E_start=1.0, E_vertex=-1.0, scan_rate_V_s=1.0)
EL = Electrode(area_mm2=1.0)


def _wide(integrator: str):
    """The wide-window run on `integrator` (simulate's `_integrator`), as check() calls it."""
    spec = engine.as_spec(WIDE_CHEM)
    return lambda n: solution.simulate(spec, EL, WIDE_WAVE, numerics=n, _integrator=integrator)


@pytest.mark.parametrize("integrator", ["auto", "BDF", "MassMatrixRadau", "Radau"])
def test_wide_window_at_normal_passes_every_row_of_the_resolution_check(integrator):
    """The wide-window case: without the cap the whole-curve row moved 6.5 % (BDF, "auto") and 2.1 %
    (MassMatrixRadau, Radau) at refinement; with the cap every row converges (whole curve
    measured ≤ 2e-3 %)."""
    table = convergence.check(_wide(integrator), NUMERICS_PRESETS["Normal"], WIDE_WAVE,
                              "nicholson")  # fmt: skip
    rows = table.set_index("quantity")
    assert rows.loc["Whole curve, max |Δi| / max |i|", "change"] < 0.01  # %
    assert convergence.converged(table)


def test_wide_window_at_normal_is_the_engine_default_run():
    """engine.run (the app's path) gives the same curve as simulate's "auto": the case is
    the one the app's check runs, and it has no kink on the reverse sweep: the largest
    second difference of the current there is the wave's own curvature."""
    sim = engine.run(WIDE_CHEM, EL, WIDE_WAVE, numerics=NUMERICS_PRESETS["Normal"])
    i, t = np.asarray(sim.current), np.asarray(sim.time)
    rev = (t > 2.5) & (t < 3.0)  # the drop sat at t = 2.86 s (E = −0.14 V)
    kink = np.max(np.abs(np.diff(i[rev], 2))) / np.max(np.abs(i))
    assert kink < 1e-3  # 6.6e-5 measured; 0.113 without the cap


def test_age_pieces_cut_each_piece_to_the_age_and_keep_its_limit():
    """_age_pieces: equal sub-pieces of at most `age`, ends and step limits kept."""
    pieces = [(0.0, 1.0, np.inf), (1.0, 1.25, 0.01)]
    out = solution._age_pieces(pieces, 0.3)
    assert [p[2] for p in out] == [np.inf] * 4 + [0.01]
    assert out[0][0] == 0.0 and out[-1][1] == 1.25
    assert all(b - a <= 0.3 + 1e-12 for a, b, _ in out)
    assert all(out[k][1] == out[k + 1][0] for k in range(len(out) - 1))
    # a piece of exactly the age (to round-off) is kept whole
    assert solution._age_pieces([(0.0, 0.3, np.inf)], 0.3) == [(0.0, 0.3, np.inf)]


def test_vendored_integrators_take_the_option_and_scipy_radau_runs_in_pieces(monkeypatch):
    """The cap reaches each integrator its own way: MassMatrixRadau's and the vendored
    BDF's `jac_max_age` (the sweep's age in s), one solve_ivp per leg; scipy's Radau a leg
    cut into pieces; a hold (CA) gets neither."""
    seen = []
    original = solution.solve_ivp

    def spy(fun, t_span, y0, **kw):
        seen.append((kw["method"], t_span, kw.get("jac_max_age")))
        return original(fun, t_span, y0, **kw)

    monkeypatch.setattr(solution, "solve_ivp", spy)
    spec = engine.as_spec(Chemistry(kinetics="butler_volmer", k0_cm_s=0.01))
    wave = Waveform(E_start=0.5, E_vertex=-0.5, scan_rate_V_s=0.1)  # 1 V legs, 10 s each
    solution.simulate(spec, EL, wave, _integrator="MassMatrixRadau")
    ages = [age for _, _, age in seen]
    assert ages == pytest.approx([solution.JAC_MAX_AGE_V / 0.1] * 2)
    assert len(seen) == 2  # one solve_ivp per leg
    seen.clear()
    solution.simulate(spec, EL, wave, _integrator="BDF")
    assert all(m is bdf.BDF for m, _, _ in seen)  # no piece, no upstream BDF
    assert [age for _, _, age in seen] == pytest.approx([solution.JAC_MAX_AGE_V / 0.1] * 2)
    assert len(seen) == 2
    seen.clear()
    solution.simulate(spec, EL, wave, _integrator="Radau")
    assert all(m == "Radau" and age is None for m, _, age in seen)
    spans = [b - a for _, (a, b), _ in seen]
    assert len(seen) == 2 * round(1.0 / solution.JAC_PIECE_V)
    assert max(spans) <= solution.JAC_PIECE_V / 0.1 + 1e-9
    seen.clear()
    solution.simulate(spec, EL, Waveform("CA", E_step=-0.5, duration_s=1.0),
                      _integrator="BDF")  # fmt: skip
    assert all(age is None for _, _, age in seen)
    seen.clear()
    solution.simulate(spec, EL, Waveform("CA", E_step=-0.5, duration_s=1.0),
                      _integrator="MassMatrixRadau")  # fmt: skip
    assert all(age is None for _, _, age in seen)


def _linear_tv(n_iter_jac: list):
    """y' = −k(t)·y with k(t) = 1e6·exp(−20 t): a linear row whose J moves with t, as an
    electrode rate does on a sweep; `n_iter_jac` counts the Jacobian's calls."""

    def fun(t, y):
        return -1e6 * math.exp(-20 * t) * y

    def jac(t, y):
        n_iter_jac.append(t)
        return np.array([[-1e6 * math.exp(-20 * t)]])

    return fun, jac


def test_mm_radau_jac_max_age_refreshes_a_jacobian_that_moves_with_t():
    """Change 10: with `jac_max_age` J is refreshed once an accepted step ends that long
    after J was taken (never older than the cap plus one step); None is upstream's rule."""
    from scipy.integrate import solve_ivp

    calls_off, calls_on = [], []
    fun, jac = _linear_tv(calls_off)
    off = solve_ivp(fun, (0.0, 1.0), [1.0], method=integrators.MassMatrixRadau, jac=jac,
                    rtol=1e-8, atol=1e-12, dense_output=True)  # fmt: skip
    fun, jac = _linear_tv(calls_on)
    on = solve_ivp(fun, (0.0, 1.0), [1.0], method=integrators.MassMatrixRadau, jac=jac,
                   rtol=1e-8, atol=1e-12, dense_output=True, jac_max_age=0.05)  # fmt: skip
    assert off.success and on.success
    assert len(calls_on) > len(calls_off)
    ts = np.asarray(on.sol.ts)
    gaps = np.diff(np.r_[calls_on, 1.0])
    assert np.all(gaps <= 0.05 + np.max(np.diff(ts)) + 1e-12)


@pytest.mark.parametrize("bad", [0.0, -1.0, math.nan])
def test_mm_radau_refuses_a_jac_max_age_not_above_zero(bad):
    """`jac_max_age` must be > 0 or None (NaN refused too)."""
    fun, jac = _linear_tv([])
    with pytest.raises(ValueError, match="jac_max_age"):
        integrators.MassMatrixRadau(fun, 0.0, np.array([1.0]), 1.0, jac=jac, jac_max_age=bad)


def test_mm_radau_without_the_cap_is_unchanged():
    """jac_max_age=None (the default) leaves the step sequence as it was: the same steps
    and counts as a run that does not pass it (the M = I sentinel of test_integrators.py
    compares that run with scipy's Radau)."""
    from scipy.integrate import solve_ivp

    runs = []
    for kw in ({}, {"jac_max_age": None}):
        fun, jac = _linear_tv([])
        runs.append(solve_ivp(fun, (0.0, 1.0), [1.0], method=integrators.MassMatrixRadau,
                              jac=jac, rtol=1e-8, atol=1e-12, **kw))  # fmt: skip
    assert np.array_equal(runs[0].t, runs[1].t) and np.array_equal(runs[0].y, runs[1].y)
    assert (runs[0].nfev, runs[0].njev, runs[0].nlu) == (runs[1].nfev, runs[1].njev,
                                                         runs[1].nlu)  # fmt: skip


class _Failed:
    """A failed solve_ivp result, as _solve_leg returns one (counts zero, no dense output)."""

    success = False
    message = "forced failure (test)"
    nfev = njev = nlu = 0
    sol = None


@pytest.mark.parametrize("integrator", ["BDF", "Radau", "MassMatrixRadau"])
def test_the_retry_in_the_legs_own_time_keeps_the_jacobian_age_cap(integrator, monkeypatch):
    """The retry of a failed leg in τ = t − t0 (_solve_local) ran a scipy leg
    unsplit, so the stale Jacobian came back (7.4 % of i_p on BDF, 5.1 % on Radau). The
    return leg is made to fail once; the retried curve matches the unretried one."""
    run = _wide(integrator)
    normal = NUMERICS_PRESETS["Normal"]
    plain = run(normal)
    original = solution._solve_leg
    failed = []

    def fail_once(rhs, jac, pieces, y, ask, *a, **kw):
        if pieces[0][0] == 2.0 and not failed:  # the return leg's first try, in t
            failed.append(True)
            return _Failed()
        return original(rhs, jac, pieces, y, ask, *a, **kw)

    monkeypatch.setattr(solution, "_solve_leg", fail_once)
    retried = run(normal)
    assert failed and retried.metadata["legs_retried"] == 1
    gap = np.max(np.abs(retried.current - plain.current)) / np.max(np.abs(plain.current))
    assert gap < 1e-4


def test_a_two_electron_couple_over_a_common_window_on_the_default_integrator(monkeypatch):
    """n = 2, ψ = 10, ±0.6 V at 1 V/s (n·|E − E⁰| ≤ 1.2 V): without the cap the default run (BDF,
    class (c)) was 5× i_p off a Strict, mesh ×2 reference at Normal (3.1e-2 at ±0.5 V), and
    MassMatrixRadau 0.8× off BDF's; now the two agree to 7.4e-6 of i_p (each 3.5e-5 from
    the reference, its mesh)."""
    chem = Chemistry(D_ox_cm2_s=1e-5, D_red_cm2_s=1e-5, kinetics="butler_volmer",
                     k0_cm_s=WIDE_CHEM.k0_cm_s, n=2)  # fmt: skip
    wave = Waveform(E_start=0.6, E_vertex=-0.6, scan_rate_V_s=1.0)
    normal = NUMERICS_PRESETS["Normal"]
    sim = engine.run(chem, EL, wave, numerics=normal)
    assert sim.metadata["integrator"]["method"] == "BDF"
    monkeypatch.setattr(solution, "AUTO_INTEGRATOR", dict.fromkeys("abc", "MassMatrixRadau"))
    ref = engine.run(chem, EL, wave, numerics=normal)
    assert ref.metadata["integrator"]["method"] == "MassMatrixRadau"
    gap = np.max(np.abs(sim.current - ref.current)) / np.max(np.abs(ref.current))
    assert gap < 1e-4


def test_a_leg_failing_in_a_later_piece_counts_every_piece_s_accepted_steps(monkeypatch):
    """A leg whose third piece fails kept only that piece's dense output, so _count saw its
    steps alone (17 of 51 in a probe); pieces run on scipy's Radau. The count now adds the
    earlier pieces' steps."""
    real = solution.solve_ivp
    calls = []

    def third_fails(fun, t_span, y0, **kw):
        sol = real(fun, t_span, y0, **kw)
        calls.append(len(sol.sol.ts) - 1)
        if len(calls) == 3:
            sol.success = False
        return sol

    monkeypatch.setattr(solution, "solve_ivp", third_fails)
    pieces = solution._age_pieces([(0.0, 3.0, np.inf)], 1.0)

    def fun(t, y):
        return -(1.0 + 10.0 * t) * y

    def jac(t, y):
        return np.array([[-(1.0 + 10.0 * t)]])

    sol = solution._solve_leg(fun, jac, pieces, np.array([1.0]), np.array([3.0]), (), 1e-8,
                              1e-12, "Radau")  # fmt: skip
    assert not sol.success and len(calls) == 3
    counts = dict.fromkeys(("nfev", "njev", "nlu", "steps"), 0)
    solution._count(counts, sol)
    assert counts["steps"] == sum(calls)


def _n2_gap(E: float, psi: float) -> float:
    """n = 2 BV CV over ±E at 1 V/s, BDF at Normal against MassMatrixRadau at rtol 1e-10 on
    the same mesh (the time error alone), as a fraction of i_p."""
    k0 = psi * math.sqrt(math.pi * 1e-5 * F_RT * 1.0)
    chem = Chemistry(D_ox_cm2_s=1e-5, D_red_cm2_s=1e-5, kinetics="butler_volmer", k0_cm_s=k0,
                     n=2)  # fmt: skip
    spec = engine.as_spec(chem)
    wave = Waveform(E_start=E, E_vertex=-E, scan_rate_V_s=1.0)
    ref = solution.simulate(spec, EL, wave, numerics=Numerics(rtol=1e-10, mesh_refine=1.0),
                            _integrator="MassMatrixRadau")  # fmt: skip
    sim = solution.simulate(spec, EL, wave, numerics=NUMERICS_PRESETS["Normal"],
                            _integrator="BDF")  # fmt: skip
    return float(np.max(np.abs(sim.current - ref.current)) / np.max(np.abs(ref.current)))


def test_bdf_runs_n2_over_one_volt_with_no_restart():
    """n = 2 over ±1 V (ψ 10) stopped on the step-size error on BDF run in pieces
    (manual §12.2); on the vendored BDF with the age cap it runs, within 3e-7 of i_p."""
    assert _n2_gap(1.0, 10.0) < 2e-6


def test_bdf_enters_the_wave_foot_on_a_bounded_step():
    """Without restarts BDF's order-1 steps grew to 0.3 V over the quiet start of the
    sweep, and the step entering the foot missed it (n = 2, ±0.8 V: 1.4e-3 of i_p at one
    sample; running in pieces, which bounded the step, left 3.1e-5 of restart noise at ψ 0.1).
    With BDF_MAX_STEP_V: 2.1e-7."""
    assert _n2_gap(0.8, 0.1) < 2e-6


def test_bdf_sweep_legs_take_the_step_limit_and_holds_do_not(monkeypatch):
    """BDF_MAX_STEP_V reaches a BDF sweep leg as its max_step (|v|-scaled), not a hold."""
    seen = []
    original = solution.solve_ivp

    def spy(fun, t_span, y0, **kw):
        seen.append(kw.get("max_step", np.inf))
        return original(fun, t_span, y0, **kw)

    monkeypatch.setattr(solution, "solve_ivp", spy)
    spec = engine.as_spec(Chemistry(kinetics="butler_volmer", k0_cm_s=0.01))
    solution.simulate(spec, EL, Waveform(E_start=0.5, E_vertex=-0.5, scan_rate_V_s=0.1),
                      _integrator="BDF")  # fmt: skip
    assert seen == pytest.approx([solution.BDF_MAX_STEP_V / 0.1] * 2)
    seen.clear()
    solution.simulate(spec, EL, Waveform("CA", E_step=-0.5, duration_s=1.0), _integrator="BDF")
    assert all(m == np.inf for m in seen)
