"""The algebraic Kirchhoff row's state is the ohmic drop u = E − E_eff.

At C_dl = 0 behind R_u the row used to carry ξ = E_eff − E0, so its current
(E − E_eff)/R_u was the difference of two ~0.3 V numbers: over 0.05 Ω a reversible Frumkin
layer's Newton stalled on that round-off (x86 only), and over 1–3 Ω the gallery's ideal
Langmuir layer at most R_u. The row now carries u itself, weighed as ξ was
(MassMatrixRadau's `y_mag`); the ODE row (C_dl > 0) keeps ξ and its bits.

Here: the cases that failed before (round-off cases, so the "before" is an x86 machine's
outcome; the Frumkin case itself is test_surface_phase's
test_frumkin_behind_r_u_averages_its_faradaic_current), R_p and an R_u law reading θ at
C = 0 against the C → 0⁺ limit (the ODE row, an independent path), the Nernst-row staircase
at 10 mΩ (a known limit: the row may refuse and the default reruns on the root), the y_mag
reading, the leg-start Newton's rounded drop (rhs_rounded) and its failure naming the
class, and the C_dl > 0 runs bit for bit against the ξ row's (frozen; exact only on the
platform and library versions they were frozen with, fixtures/ohmic_u_state/).
"""

from __future__ import annotations

import json
import math
import os
import platform
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import scipy
from test_ru_law_core import EL as LAW_EL
from test_ru_law_core import LAW_CV, LAYER_SPEC, _mixing_block
from test_surface_phase import AREA, _layer

from echemlab import api, engine, integrators, solution, surface
from echemlab.elements import MixingResistance
from echemlab.params import Acquisition, Chemistry, Electrode, Waveform

FROZEN = Path(__file__).parent / "fixtures" / "ohmic_u_state" / "cdl_positive.npz"
GALLERY = Path(__file__).parents[1] / "examples" / "surface_model_gallery" / "models"
EL7 = Electrode(area_mm2=7.0)
EL1 = Electrode(area_mm2=1.0)  # AREA (test_surface_phase), 1 mm²
FRUMKIN_CV = Waveform("CV", -0.3, 0.3, 0.1)


# BLAS/OpenMP thread counts (conftest sets each to 1 unless the caller did): another count
# can change the bits on the frozen machine itself
BLAS_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS")  # fmt: skip


def platform_key() -> dict:
    """What the bits of a run depend on beyond the code: OS, CPU, Python's minor version
    (its libm and math), numpy, scipy and the BLAS thread counts."""
    return {"platform": sys.platform, "machine": platform.machine(),
            "python": ".".join(platform.python_version_tuple()[:2]),
            "numpy": np.__version__, "scipy": scipy.__version__,
            "blas_threads": {v: os.environ.get(v) for v in BLAS_THREAD_VARS}}  # fmt: skip


def _solution(kinetics: str, r_u: float) -> Chemistry:
    """A 1 mM solution couple, D 1e-5 cm²/s, k0 1e-2 cm/s (BV) or Nernst."""
    return Chemistry(kinetics=kinetics, k0_cm_s=1e-2, D_ox_cm2_s=1e-5, D_red_cm2_s=1e-5,
                     Ru_ohm=r_u)  # fmt: skip


def _api_current(model, wave, cdl_uF: float) -> np.ndarray:
    """api.simulate's current on 7 mm²."""
    return np.asarray(api.simulate(model, wave, EL7, Cdl_uF=cdl_uF).current_A, float)


def _frumkin_current(r_u: float, cdl_F: float) -> np.ndarray:
    """The reversible Frumkin layer (g = 1.8) on 121 outputs."""
    model = replace(_layer(1.8, ks=math.inf), Ru_ohm=r_u)
    times = np.linspace(0, surface.duration(FRUMKIN_CV), 121)
    return surface.simulate(model, AREA, FRUMKIN_CV, t_eval=times, Cdl_F=cdl_F).current


# C_dl > 0 behind R_u: the ODE row, untouched by the drop state (frozen by
# fixtures/ohmic_u_state/capture_cdl_positive.py from the ξ row's code)
CASES = {
    "bv_cv_100ohm_1uF": lambda: _api_current(
        _solution("butler_volmer", 100.0), Waveform("CV", 0.3, -0.3, 0.1), 1.0
    ),
    "nernst_cv_50mohm_1uF": lambda: _api_current(
        _solution("nernst", 0.05), Waveform("CV", 0.3, -0.3, 0.1), 1.0
    ),
    "frumkin_layer_50mohm_10nF": lambda: _frumkin_current(0.05, 1e-8),
}


def test_cdl_positive_runs_keep_their_bits():
    """C_dl > 0 behind R_u is the ODE row, whose state stayed ξ: its runs are the ξ code's
    bit for bit where they were frozen (platform_key: OS, CPU, Python, numpy, scipy, BLAS
    threads); elsewhere within 1e-5 of i_p, since bits differ by OS and BLAS. The bound is
    a margin, not a measured cross-OS difference: on the frozen machine, round-off moved by
    hand (R_u and C scaled by 1 + 1e-15 to 1 + 1e-9) moves the three runs by ≤ 1.7e-11 of
    i_p, and a step sequence taken differently moves a run by up to
    the solver's error (~1e-6 of i_p at rtol 1e-8). A failure prints the
    difference on another machine; the exact branch, which proves C_dl > 0 untouched,
    needs only the freezing machine."""
    frozen = np.load(FROZEN)
    here = json.loads(str(frozen["key"])) == platform_key()
    for name, run in CASES.items():
        got, want = run(), frozen[name]
        if here:
            assert np.array_equal(got, want), name
        else:
            dev = np.max(np.abs(got - want)) / np.max(np.abs(want))
            assert dev <= 1e-5, (name, dev)


# 1.00–1.50 mΩ in steps of 0.05 mΩ, the Frumkin layer through api.simulate (1 mm²). Which
# values run depends on the processor's round-off: on x86
# 10 of 11 ran (1.50 stopped at t = 6 s, naming the class; 1.212 ran too); on
# an Apple M2 1.00 stops and 1.212 runs.
FRUMKIN_R_U = tuple(round(1e-3 + 5e-5 * k, 5) for k in range(11))
# floor against wholesale breakage, not a regression guard (11 of 11 run with rhs_rounded;
# 6 of 11 without it)
FRUMKIN_MIN_RAN = 6  # over half: 4 under the 10 measured on x86


@pytest.mark.slow
def test_frumkin_layer_behind_milliohms_runs_or_names_its_class():
    """A behaviour check, not a regression guard. The reversible Frumkin layer behind
    1.212 mΩ failed on the ξ row (x86: step size, first leg); on
    the drop row it runs at most mΩ values once the leg-start Newton reads the drop through
    the rounded E_eff (rhs_rounded; the vertex's multipliers cycled, 600 atol per ulp of
    E_eff). Not negligible here (the surface code sends it to the core). Each R_u either
    runs within 1e-6 of i_p of R_u = 0 (measured 4.7e-7 at 1.00 to 7.1e-7 at 1.50 mΩ on x86:
    the ohmic shift itself, linear in R_u) or refuses through the api naming the C = 0 row's
    class, never a bare RuntimeError. No single value is pinned (an Apple M2 stops at 1 mΩ,
    x86 at 1.5 mΩ). The count only guards against wholesale breakage (the ξ row runs 11 of
    11 here and so passes; so does the branch without `rhs_rounded`, 6 of 11). The guards are
    `test_leg_start_newton_reads_the_rounded_drop` (`rhs_rounded`) and test_surface_phase's
    `test_frumkin_behind_r_u_averages_its_faradaic_current[reversible]` (the drop state)."""
    plain = np.asarray(
        api.simulate(_layer(1.8, ks=math.inf), FRUMKIN_CV, EL1, Cdl_uF=0.0).current_A
    )
    ran = 0
    for r_u in FRUMKIN_R_U:
        model = replace(_layer(1.8, ks=math.inf), Ru_ohm=r_u)
        assert not surface.ohmic_negligible(model, AREA, FRUMKIN_CV, 0.0)
        try:
            got = api.simulate(model, FRUMKIN_CV, EL1, Cdl_uF=0.0)
        except api.SimulationError as err:
            assert solution.ALG_ROW_FAILURE_HINT in str(err), (r_u, str(err))
            continue
        dev = np.max(np.abs(np.asarray(got.current_A) - plain)) / np.max(np.abs(plain))
        assert dev <= 1e-6, (r_u, dev)
        ran += 1
    assert ran >= FRUMKIN_MIN_RAN, ran


def test_index1_newton_failure_names_the_class(monkeypatch):
    """A leg-start Newton that does not converge on the C = 0 row behind R_u (forced here:
    no iteration allowed) refuses naming the row's class: through api.simulate a
    SimulationError carrying ALG_ROW_FAILURE_HINT, through the library a RuntimeError
    carrying it. The message was once the bare "did not converge" (a Frumkin layer at 1 mΩ),
    so a caller could not tell the class nor the remedy. A current
    function (a solution couple) falls back to the root as designed and says why."""
    monkeypatch.setattr(solution, "INDEX1_MAX_ITER", 0)
    model = replace(_layer(1.8, ks=math.inf), Ru_ohm=1e-3)
    with pytest.raises(api.SimulationError) as err:
        api.simulate(model, FRUMKIN_CV, EL1, Cdl_uF=0.0)
    assert "Newton on the index-1 rows" in str(err.value)
    assert solution.ALG_ROW_FAILURE_HINT in str(err.value)
    with pytest.raises(RuntimeError) as err:
        surface.simulate(model, AREA, FRUMKIN_CV, Cdl_F=0.0)
    assert solution.ALG_ROW_FAILURE_HINT in str(err.value)
    res = engine.run(_solution("butler_volmer", 100.0), EL7, Waveform("CV", 0.3, -0.3, 0.1))
    assert res.metadata["kirchhoff"] == "root"
    assert solution.ALG_ROW_FAILURE_HINT in res.metadata["kirchhoff_fallback"]


def test_index1_singular_jacobian_names_the_class(monkeypatch):
    """A singular index-1 Jacobian at a leg start on the C = 0 row behind R_u (forced on every
    platform: the leg-start Newton's linear solve raises LinAlgError) refuses naming the row's
    class like a non-converging Newton: through api.simulate a SimulationError carrying
    ALG_ROW_FAILURE_HINT; a current function falls back to the root and says why. It was once
    a bare, unmarked RuntimeError, and engine.run raised it instead of falling back."""
    solve = np.linalg.solve

    def singular(a, b):
        """LinAlgError from _newton_index1 only; every other caller solves as usual."""
        if sys._getframe(1).f_code.co_name == "_newton_index1":
            raise np.linalg.LinAlgError("Singular matrix (forced by the test)")
        return solve(a, b)

    monkeypatch.setattr(np.linalg, "solve", singular)
    model = replace(_layer(1.8, ks=math.inf), Ru_ohm=1e-3)
    with pytest.raises(api.SimulationError) as err:
        api.simulate(model, FRUMKIN_CV, EL1, Cdl_uF=0.0)
    assert "the index-1 rows are singular" in str(err.value)
    assert solution.ALG_ROW_FAILURE_HINT in str(err.value)
    res = engine.run(_solution("butler_volmer", 100.0), EL7, Waveform("CV", 0.3, -0.3, 0.1))
    assert res.metadata["kirchhoff"] == "root"
    assert "the index-1 rows are singular" in res.metadata["kirchhoff_fallback"]
    assert solution.ALG_ROW_FAILURE_HINT in res.metadata["kirchhoff_fallback"]


def test_rounded_drop_reads_u_through_e_eff():
    """_drop_through_rounded_eeff (rhs_rounded's reading) on built inputs: u becomes
    E − fl(E − u), the other rows and y itself untouched; a drop below half an ulp of E
    reads 0."""
    e_app = 0.3
    u = 0.1 + 2.0**-56  # one ulp of 0.1, half the ulp of E − u ≈ 0.2 (2⁻⁵⁵): rounded off
    y = np.array([7.0, u, -3.0])
    got = solution._drop_through_rounded_eeff(y, 1, e_app)
    assert got[1] == e_app - (e_app - u) and got[1] != u
    assert got[0] == 7.0 and got[2] == -3.0 and y[1] == u
    assert solution._drop_through_rounded_eeff(np.array([1e-17]), 0, e_app)[0] == 0.0


def test_leg_start_newton_reads_the_rounded_drop(monkeypatch):
    """The leg-start Newton on the C = 0 row behind R_u evaluates its residual through
    _drop_through_rounded_eeff (rhs_rounded), on every leg; a C_dl > 0 run (the ODE row)
    never does. Processor-independent guard: the mΩ layer that needed it runs or stops by
    round-off, so only this test sees rhs_rounded lost."""
    seen = []
    rounded = solution._drop_through_rounded_eeff

    def spy(y, ie, e_app):
        """Record the call, then read the drop as usual."""
        seen.append(e_app)
        return rounded(y, ie, e_app)

    monkeypatch.setattr(solution, "_drop_through_rounded_eeff", spy)
    chem = _solution("butler_volmer", 100.0)
    wave = Waveform("CV", 0.3, -0.3, 0.1)
    row = engine.run(chem, EL7, wave)
    assert row.metadata["kirchhoff"] == "algebraic"
    assert {0.3, -0.3} <= set(seen)  # both legs' starts, at their own E
    seen.clear()
    ode = engine.run(chem, EL7, wave, Cdl_F=1e-6)
    assert ode.metadata.get("kirchhoff") != "algebraic"
    assert not seen


# 1–3 Ω in steps of 0.1 Ω on the gallery's own 7.07 mm² (fit.yaml). Measured on x86:
# the drop row ran 14 of 21 (stopped at 1.0–1.3, 1.9, 2.1, 2.6 Ω), the ξ row
# 2 of 21 (2.3 and 3.0 Ω); on 7.0 mm² 14 and 3 of 21.
LANGMUIR_R_U = tuple(round(1.0 + 0.1 * k, 1) for k in range(21))
LANGMUIR_MIN_RAN = 7  # a third: 7 under the 14 measured, 5 over the ξ row's 2


@pytest.mark.slow
def test_gallery_langmuir_layer_behind_ohms_runs_or_names_its_class():
    """The gallery's ideal Langmuir layer (01_ideal_layer, CV −0.1 → 0.5 V, its own 7.07 mm²)
    at C_dl = 0 behind 1–3 Ω: each R_u either meets the C → 0⁺ limit (C_dl 1 pF, the ODE row)
    within 5e-5 of i_p (measured ≤ 5.9e-6) or refuses naming the C = 0 row's class. Which
    R_u stop depends on the processor's round-off, so no
    single value is pinned; the regression guard is the count: at least a third run (14 of
    21 on the drop row on x86, 2 of 21 on the ξ row)."""
    base = api.load_model(path=str(GALLERY / "01_ideal_layer" / "fit.yaml")).model
    wave = Waveform("CV", -0.1, 0.5, 0.1)
    el = Electrode(area_mm2=7.07)
    ran = 0
    for r_u in LANGMUIR_R_U:
        model = replace(base, Ru_ohm=r_u)
        try:
            got = np.asarray(api.simulate(model, wave, el, Cdl_uF=0.0).current_A, float)
        except api.SimulationError as err:
            assert solution.ALG_ROW_FAILURE_HINT in str(err), (r_u, str(err))
            continue
        small_c = np.asarray(api.simulate(model, wave, el, Cdl_uF=1e-6).current_A, float)
        assert np.max(np.abs(got - small_c)) <= 5e-5 * np.max(np.abs(small_c)), r_u
        ran += 1
    assert ran >= LANGMUIR_MIN_RAN, ran


def test_r_p_at_c0_meets_the_small_c_limit():
    """R_p at C = 0 behind R_u on the drop row (a current function: the root seeds u, the
    R_p current reads E − u) against C_dl 1 pF: within 5e-6 of i_p after t = 0 (measured
    3.6e-7; t = 0 is a convention that differs by path, i_p(0) against 0)."""
    chem = _solution("butler_volmer", 100.0)
    wave = Waveform("CV", 0.3, -0.3, 0.1)
    el = Electrode(area_mm2=7.07)
    row = engine.run(chem, el, wave, R_p_ohm=1e4)
    small_c = engine.run(chem, el, wave, R_p_ohm=1e4, Cdl_F=1e-12)
    assert row.metadata["kirchhoff"] == "algebraic"
    ip = np.max(np.abs(small_c.current))
    assert np.max(np.abs(row.current - small_c.current)[1:]) <= 5e-6 * ip


@pytest.mark.slow
def test_r_u_law_reading_theta_at_c0_meets_the_small_c_limit():
    """The mixing law 300 → 150 Ω (reads θ) at C = 0 on the drop row, by default (its
    Jacobian's θ column reads the drop u from the state), against C_dl 1 pF: within 1e-5
    of i_p (measured 6.7e-8)."""
    t = np.linspace(0.0, surface.duration(LAW_CV), 401)[1:]
    kw = dict(
        t_eval=t, boundary=_mixing_block(0.0), resistance=MixingResistance(300.0, 150.0, "S1")
    )
    row = solution.simulate(LAYER_SPEC, LAW_EL, LAW_CV, Cdl_F=0.0, **kw)
    small_c = solution.simulate(LAYER_SPEC, LAW_EL, LAW_CV, Cdl_F=1e-12, **kw)
    assert row.metadata["kirchhoff"] == "algebraic"
    assert np.max(np.abs(row.current - small_c.current)) <= 1e-5 * np.abs(small_c.current).max()


@pytest.mark.slow
def test_nernst_row_staircase_at_10_milliohms_is_a_known_limit(monkeypatch):
    """Known limit (manual §12.2): a Nernst-row couple on a 5 mV staircase behind 1–10 mΩ
    at C = 0 may fail on the row (the current's transients after each step at mΩ); the
    default then reruns on the root and records why. At 10 mΩ the ξ row ran and the drop
    row falls back (x86; 5.5e-6 of i_p between the two). Either outcome, the result meets
    the root's own run within 1e-5 of i_p."""
    acq = Acquisition(mode="staircase", sampling="sampled", step_V=0.005, gamma=1.0)
    wave = Waveform("CV", 0.3, -0.3, 0.1, acquisition=acq)
    model = _solution("nernst", 0.01)
    res = api.simulate(model, wave, EL7, Cdl_uF=0.0)
    if res.metadata.get("kirchhoff") == "root":
        assert "refused class" in res.metadata["kirchhoff_fallback"]
    got = np.asarray(res.current_A, float)
    monkeypatch.setattr(solution, "KIRCHHOFF_ROW", "root")
    root = _api_current(model, wave, 0.0)
    assert np.max(np.abs(got - root)) <= 1e-5 * np.max(np.abs(root))


def test_drop_row_weight_reads_the_row_as_xi():
    """The u row's error weight is |ξ| = |E(t) − u − E0|, the other rows' |y|."""
    mag = solution._drop_row_mag(1, 0.3, 2.0, 0.1)
    y = np.array([-2.0, 0.05, 3.0])
    m = mag(3.0, y)
    assert m[0] == 2.0 and m[2] == 3.0
    assert m[1] == pytest.approx(abs(0.3 + 0.1 * 1.0 - 0.05 - 0.3), rel=1e-15)
    assert y[0] == -2.0  # y itself untouched


def test_drop_row_legs_pass_the_xi_weight(monkeypatch):
    """Every MassMatrixRadau leg of a C = 0 run behind R_u gets `y_mag` (the |ξ| weight on the
    drop row; its effect on the suite's cases is below their
    tolerances, so only this test sees it lost); a C_dl > 0 run (the ODE row) gets none."""
    seen = []
    init = integrators.MassMatrixRadau.__init__

    def spy(self, *args, y_mag=None, **kw):
        """Record the option, then build the solver as usual."""
        seen.append(y_mag)
        init(self, *args, y_mag=y_mag, **kw)

    monkeypatch.setattr(integrators.MassMatrixRadau, "__init__", spy)
    chem = _solution("butler_volmer", 100.0)
    wave = Waveform("CV", 0.3, -0.3, 0.1)
    row = engine.run(chem, EL7, wave)
    assert row.metadata["kirchhoff"] == "algebraic"
    assert seen and all(callable(m) for m in seen)
    seen.clear()
    ode = engine.run(chem, EL7, wave, Cdl_F=1e-6)
    assert ode.metadata.get("kirchhoff") != "algebraic"  # the ODE row: no drop row to weigh
    assert all(m is None for m in seen)  # scipy's Radau or the vendored one without it


def test_drop_row_retry_passes_the_xi_weight(monkeypatch):
    """The τ retry of a failed leg (t0 > 0) on the C = 0 row behind R_u gets `y_mag` too, in
    the leg's own time (no run of the suite retries, so it is forced here by
    reporting the second leg's first solve as failed)."""
    solve_leg, solve_local, drop_mag = (
        solution._solve_leg,
        solution._solve_local,
        solution._drop_row_mag,
    )
    retried, t0_of = [], {}

    def spy_mag(ie, e0, t0, slope):
        """The weight as usual, remembering the start time it was built for."""
        mag = drop_mag(ie, e0, t0, slope)
        t0_of[id(mag)] = t0
        return mag

    def failing_leg(*args, **kw):
        """The real leg, reported failed once on a leg past t = 0."""
        sol = solve_leg(*args, **kw)
        if args[5][1] > 0 and not retried:  # args (e0, t0, slope)
            sol.success, sol.message = False, "forced by the test"
        return sol

    def spy_local(*args, **kw):
        """Record the retry's weight, then solve as usual."""
        retried.append(kw.get("y_mag"))
        return solve_local(*args, **kw)

    monkeypatch.setattr(solution, "_solve_leg", failing_leg)
    monkeypatch.setattr(solution, "_solve_local", spy_local)
    monkeypatch.setattr(solution, "_drop_row_mag", spy_mag)
    row = engine.run(_solution("butler_volmer", 100.0), EL7, Waveform("CV", 0.3, -0.3, 0.1))
    assert row.metadata["kirchhoff"] == "algebraic"
    # the τ frame's own weight (t0 = 0), not the leg's in t carried over in its options
    assert len(retried) == 1 and t0_of.get(id(retried[0])) == 0.0
