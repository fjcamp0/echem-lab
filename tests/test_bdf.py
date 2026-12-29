"""Tests of echemlab.bdf.BDF, the vendored SciPy BDF with a Jacobian age cap.

Inputs: the small ODE systems of test_integrators.py (Robertson, a 1-D diffusion-reaction
with dense, sparse, finite-difference and constant Jacobians) plus a complex and a
time-varying linear problem, with the installed upstream ``scipy.integrate.BDF`` as the
reference. Outputs: pass/fail. The sentinel (cap off against upstream, step for step)
fails loudly when upstream changes the method: read the upstream bdf.py diff and port it
by hand (module docstring of echemlab/bdf.py).
"""

import ast
import io
import math
import re
import tokenize
import warnings
from pathlib import Path

import numpy as np
import pytest
import scipy
from scipy.integrate import BDF as UpstreamBDF
from scipy.integrate import solve_ivp
from scipy.sparse import csc_array
from test_integrators import (
    DIFF_LIN_JAC,
    DIFF_PATTERN,
    N_DIFF,
    NEWER_THAN_1_11,
    STRUCTURE,
    _capped,
    diffusion_jac,
    diffusion_linear,
    diffusion_reaction,
    diffusion_reaction_vec,
    robertson,
    robertson_jac,
    source_fingerprints,
)

from echemlab import bdf
from echemlab.bdf import BDF

SENTINEL_HINT = (
    f"upstream scipy.integrate.BDF (SciPy {scipy.__version__}) no longer matches the "
    f"vendored copy of SciPy {bdf.SCIPY_VERSION}: read the upstream bdf.py diff and port "
    "the change by hand into echemlab/bdf.py (never re-copy over the local changes)."
)


def complex_rotation(t, y):
    """A damped rotation in the complex plane (BDF supports complex states)."""
    return np.array([(-1.0 + 20.0j) * y[0] + np.cos(t), -50.0 * (y[1] - y[0])])


def complex_rotation_jac(t, y):
    """Exact Jacobian of complex_rotation."""
    return np.array([[-1.0 + 20.0j, 0.0], [50.0, -50.0]])


def linear_tv(t, y):
    """y' = −k(t)·y, k(t) = 1e6·exp(−20 t): linear, J moving with t (a sweep's rate)."""
    return -1e6 * math.exp(-20 * t) * y


def linear_tv_jac(t, y):
    """Exact Jacobian of linear_tv."""
    return np.array([[-1e6 * math.exp(-20 * t)]])


def _run(method, fun, t_span, y0, **kw):
    """solve_ivp with dense output and a cap on RHS calls."""
    return solve_ivp(_capped(fun), t_span, y0, method=method, dense_output=True, **kw)


def _assert_same_run(up, ours):
    """Step-for-step equality of two solve_ivp runs, with the sentinel's message."""
    assert up.success and ours.success
    assert (up.nfev, up.njev, up.nlu) == (ours.nfev, ours.njev, ours.nlu), SENTINEL_HINT
    np.testing.assert_array_equal(ours.t, up.t, err_msg=SENTINEL_HINT)
    np.testing.assert_array_equal(ours.y, up.y, err_msg=SENTINEL_HINT)
    t_mid = 0.5 * (up.t[:-1] + up.t[1:])
    np.testing.assert_array_equal(ours.sol(t_mid), up.sol(t_mid), err_msg=SENTINEL_HINT)


# --- sentinel: the cap off equals upstream BDF -----------------------------------------

SENTINEL_CASES = {
    "robertson_dense_jac": dict(
        fun=robertson, t_span=(0.0, 40.0), y0=[1.0, 0.0, 0.0],
        kw=dict(rtol=1e-6, atol=[1e-8, 1e-12, 1e-8], jac=robertson_jac),
    ),
    "robertson_numjac": dict(
        fun=robertson, t_span=(0.0, 40.0), y0=[1.0, 0.0, 0.0],
        kw=dict(rtol=1e-6, atol=[1e-8, 1e-12, 1e-8]),
    ),
    "diffusion_sparse_jac_matrix": dict(
        fun=diffusion_reaction, t_span=(0.0, 2.0), y0=np.zeros(N_DIFF),
        kw=dict(rtol=1e-7, atol=1e-10, jac=diffusion_jac),
    ),
    "diffusion_sparse_jac_array": dict(
        fun=diffusion_reaction, t_span=(0.0, 2.0), y0=np.zeros(N_DIFF),
        kw=dict(rtol=1e-7, atol=1e-10, jac=lambda t, y: csc_array(diffusion_jac(t, y))),
    ),
    "diffusion_numjac_sparsity": dict(
        fun=diffusion_reaction_vec, t_span=(0.0, 2.0), y0=np.zeros(N_DIFF),
        kw=dict(rtol=1e-7, atol=1e-10, jac_sparsity=DIFF_PATTERN, vectorized=True),
    ),
    "diffusion_numjac_dense_pattern": dict(
        fun=diffusion_reaction, t_span=(0.0, 2.0), y0=np.zeros(N_DIFF),
        kw=dict(rtol=1e-7, atol=1e-10, jac_sparsity=DIFF_PATTERN.toarray()),
    ),
    "diffusion_constant_sparse_jac_matrix": dict(
        fun=diffusion_linear, t_span=(0.0, 2.0), y0=np.zeros(N_DIFF),
        kw=dict(rtol=1e-7, atol=1e-10, jac=DIFF_LIN_JAC),
    ),
    "diffusion_constant_dense_jac": dict(
        fun=diffusion_linear, t_span=(0.0, 2.0), y0=np.zeros(N_DIFF),
        kw=dict(rtol=1e-7, atol=1e-10, jac=DIFF_LIN_JAC.toarray()),
    ),
    "backwards_max_step_first_step": dict(
        fun=robertson, t_span=(1.0, 0.0), y0=[0.9, 1e-5, 0.1],
        kw=dict(rtol=1e-5, atol=1e-10, jac=robertson_jac, max_step=0.05, first_step=1e-4),
    ),
    "complex_dense_jac": dict(
        fun=complex_rotation, t_span=(0.0, 3.0), y0=np.array([1.0 + 0.0j, 0.0j]),
        kw=dict(rtol=1e-7, atol=1e-10, jac=complex_rotation_jac),
    ),
    "linear_time_varying": dict(
        fun=linear_tv, t_span=(0.0, 1.0), y0=[1.0],
        kw=dict(rtol=1e-8, atol=1e-12, jac=linear_tv_jac),
    ),
}  # fmt: skip


@pytest.mark.parametrize("case", sorted(SENTINEL_CASES))
@pytest.mark.parametrize("cap", ["absent", "none", "beyond_the_span"])
def test_sentinel_cap_off_equals_upstream_bdf(case, cap):
    """With no cap (not passed, None, or longer than the whole span) the vendored copy is
    upstream BDF step for step: counts, step times, y and the dense output, bit for bit."""
    c = SENTINEL_CASES[case]
    extra = {"absent": {}, "none": {"jac_max_age": None}}.get(cap, {"jac_max_age": 1e3})
    up = _run(UpstreamBDF, c["fun"], c["t_span"], c["y0"], **c["kw"])
    ours = _run(BDF, c["fun"], c["t_span"], c["y0"], **c["kw"], **extra)
    assert len(up.t) > 20  # a real integration, not a couple of steps
    _assert_same_run(up, ours)


def test_sentinel_solver_state_after_each_step():
    """Upstream and vendored solvers hold the same h, order, differences and J each step;
    Robertson's run refreshes J after failed Newton iterations, so that branch is in."""
    up = UpstreamBDF(robertson, 0.0, [1.0, 0.0, 0.0], 40.0, rtol=1e-6, atol=1e-10,
                     jac=robertson_jac)  # fmt: skip
    ours = BDF(robertson, 0.0, [1.0, 0.0, 0.0], 40.0, rtol=1e-6, atol=1e-10, jac=robertson_jac)
    assert ours.newton_tol == up.newton_tol and ours.h_abs == up.h_abs, SENTINEL_HINT
    while up.status == "running":
        up.step()
        ours.step()
        assert ours.status == up.status
        assert (ours.t, ours.h_abs, ours.order, ours.n_equal_steps) == (
            up.t, up.h_abs, up.order, up.n_equal_steps), SENTINEL_HINT  # fmt: skip
        # rows 0..order + 1 carry the state; the rest are upstream's np.empty (zeros here:
        # change 3 of bdf.py's list), written before they are read, so they are not compared
        k = ours.order + 2
        np.testing.assert_array_equal(ours.D[:k], up.D[:k], err_msg=SENTINEL_HINT)
        np.testing.assert_array_equal(ours.J, up.J, err_msg=SENTINEL_HINT)
    assert up.njev > 1  # J was refreshed on the way (a failed Newton)


# --- the cap (change 2) -------------------------------------------------------------


def _tv_calls(**kw):
    """linear_tv on the vendored BDF; (result, times of each Jacobian call)."""
    calls = []

    def jac(t, y):
        calls.append(t)
        return linear_tv_jac(t, y)

    sol = solve_ivp(linear_tv, (0.0, 1.0), [1.0], method=BDF, jac=jac, rtol=1e-8, atol=1e-12,
                    dense_output=True, **kw)  # fmt: skip
    return sol, calls


def test_jac_max_age_refreshes_a_jacobian_that_moves_with_t():
    """With `jac_max_age` J is refreshed once an accepted step ends that long after J was
    taken: no J is older than the cap plus one step, and the solution stays accurate."""
    off, calls_off = _tv_calls()
    on, calls_on = _tv_calls(jac_max_age=0.05)
    assert off.success and on.success
    assert len(calls_on) > len(calls_off) and on.njev == len(calls_on)
    steps = np.diff(np.asarray(on.sol.ts))
    gaps = np.diff(np.r_[calls_on, 1.0])
    assert np.all(gaps <= 0.05 + np.max(steps) + 1e-12)
    exact = math.exp(-1e6 / 20 * (1 - math.exp(-20.0)))
    assert abs(on.y[0, -1] - exact) < 1e-8


def test_jac_max_age_refreshes_at_the_accepted_state():
    """The refresh is taken at an accepted step's (t, y): each capped call's time is one
    of the solver's step times (a failed-Newton refresh is at a predictor instead)."""
    on, calls = _tv_calls(jac_max_age=0.01)
    ts = set(np.asarray(on.sol.ts).tolist())
    assert len(calls) >= 5  # 1 without the cap (the initial J only)
    assert all(t in ts for t in calls[1:])  # no Newton fails on this linear row


def test_jac_max_age_is_ignored_with_a_constant_jacobian():
    """A constant J (no callable) is never refreshed; the cap then changes nothing."""
    c = SENTINEL_CASES["diffusion_constant_dense_jac"]
    up = _run(UpstreamBDF, c["fun"], c["t_span"], c["y0"], **c["kw"])
    ours = _run(BDF, c["fun"], c["t_span"], c["y0"], **c["kw"], jac_max_age=1e-3)
    _assert_same_run(up, ours)


def test_jac_max_age_with_finite_difference_jacobians():
    """The cap applies to the finite-difference Jacobian too (njev counts each)."""
    c = SENTINEL_CASES["robertson_numjac"]
    off = _run(BDF, c["fun"], c["t_span"], c["y0"], **c["kw"])
    on = _run(BDF, c["fun"], c["t_span"], c["y0"], **c["kw"], jac_max_age=1.0)
    assert on.success and on.njev > off.njev
    np.testing.assert_allclose(on.y[:, -1], off.y[:, -1], rtol=1e-4, atol=1e-9)


def _stepped(fun, jac_fn, y0, t_end, **kw):
    """Step a vendored BDF by hand; per step, (solver t, y, t_jac, the Jacobian calls (t, y)
    made during that step)."""
    calls = []

    def jac(t, y):
        calls.append((t, np.array(y, copy=True)))
        return jac_fn(t, y)

    solver = BDF(fun, 0.0, np.atleast_1d(np.asarray(y0, float)), t_end, jac=jac, **kw)
    out = []
    while solver.status == "running":
        k = len(calls)
        solver.step()
        out.append((solver.t, solver.y.copy(), solver.t_jac, calls[k:]))
    assert solver.status == "finished"
    return out, calls


def _cubic_tv(t, y):
    """linear_tv plus a cubic sink: J depends on y as well as t."""
    return -1e6 * math.exp(-20 * t) * y - 0.1 * y**3


def _cubic_tv_jac(t, y):
    """Exact Jacobian of _cubic_tv."""
    return np.array([[-1e6 * math.exp(-20 * t) - 0.3 * y[0] ** 2]])


def test_t_jac_is_the_time_of_the_jacobian_in_use():
    """t_jac is the time of the latest Jacobian call after every step, both on a
    problem with failed-Newton refreshes at a predictor (Robertson) and on one refreshed by
    the cap; and the cap never refreshes early (a mutant that never updated t_jac once passed)."""
    for fun, jac_fn, y0, t_end, cap in ((robertson, robertson_jac, [1.0, 0.0, 0.0], 40.0, 5.0),
                                        (_cubic_tv, _cubic_tv_jac, [1.0], 1.0, 0.01)):  # fmt: skip
        steps, calls = _stepped(fun, jac_fn, y0, t_end, rtol=1e-6, atol=1e-10, jac_max_age=cap)
        assert len(calls) > 3
        last = calls[0][0]
        for _t, _y, t_jac, made in steps:
            if made:
                last = made[-1][0]
            assert t_jac == last
    # on the cubic row Newton never fails: every refresh is the cap's, none early
    steps, calls = _stepped(_cubic_tv, _cubic_tv_jac, [1.0], 1.0, rtol=1e-8, atol=1e-12,
                            jac_max_age=0.01)  # fmt: skip
    times = [t for t, _ in calls]
    assert len(times) >= 5 and np.all(np.diff(times) >= 0.01)


def test_the_cap_refresh_reads_the_accepted_state():
    """The cap's J is taken at the accepted (t, y), not at the predictor; a J
    that depends on y tells them apart (a mutant passing y_predict passed before)."""
    steps, _ = _stepped(_cubic_tv, _cubic_tv_jac, [1.0], 1.0, rtol=1e-8, atol=1e-12,
                        jac_max_age=0.01)  # fmt: skip
    refreshed = [(t, y, made[-1]) for t, y, _, made in steps if made]
    assert len(refreshed) >= 4
    for t, y, (tc, yc) in refreshed:
        assert tc == t
        np.testing.assert_array_equal(yc, y)


@pytest.mark.parametrize("kind", [csc_array, lambda a: a.tocsc()])
def test_sparse_identity_takes_the_jacobian_s_class(kind):
    """Change 1: the identity is built in J's own sparse class (csc_array or csc_matrix),
    as upstream's eye_array plus J's class would combine (a plain identity once passed
    every other test)."""
    solver = BDF(diffusion_reaction, 0.0, np.zeros(N_DIFF), 1.0,
                 jac=lambda t, y: kind(diffusion_jac(t, y)))  # fmt: skip
    assert type(solver.I) is type(solver.J)


@pytest.mark.parametrize("bad", [0.0, -1.0, math.nan])
def test_refuses_a_jac_max_age_not_above_zero(bad):
    """`jac_max_age` must be > 0 or None (NaN refused too)."""
    with pytest.raises(ValueError, match="jac_max_age"):
        BDF(linear_tv, 0.0, np.array([1.0]), 1.0, jac=linear_tv_jac, jac_max_age=bad)


# --- the vendored module: pin, API floor, verbatim units --------------------------------


def test_pin_is_recorded():
    """The pinned release and commit are in the module and its docstring."""
    assert bdf.SCIPY_VERSION == "1.18.1"
    assert re.fullmatch(r"[0-9a-f]{40}", bdf.SCIPY_COMMIT)
    assert bdf.SCIPY_VERSION in bdf.__doc__ and bdf.SCIPY_COMMIT in bdf.__doc__


def test_vendored_module_imports_no_private_or_new_scipy_name():
    """bdf.py imports only public SciPy names that exist in SciPy 1.11 (N-2), and its
    private helpers only from echemlab.integrators."""
    source = Path(bdf.__file__).read_text(encoding="utf-8")
    scipy_imports = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            assert node.level == 0, "relative import in the vendored module"
            assert module.split(".")[0] in ("scipy", "numpy", "echemlab", "contextvars"), module
            if module.split(".")[0] == "scipy":
                scipy_imports += [(module, a.name) for a in node.names]
        elif isinstance(node, ast.Import):
            assert all(a.name == "numpy" for a in node.names)
    assert scipy_imports
    for module, name in scipy_imports:
        assert not any(part.startswith("_") for part in module.split(".")), module
        assert not name.startswith("_"), f"{module}.{name}"
        assert name not in NEWER_THAN_1_11, f"{module}.{name} is newer than SciPy 1.11"
    code = " ".join(
        tok.string
        for tok in tokenize.generate_tokens(io.StringIO(source).readline)
        if tok.type not in (tokenize.STRING, tokenize.COMMENT)
    )
    assert not re.search(r"\bscipy\b", code.replace("from scipy", "")), "scipy used by name"
    used = {
        getattr(node, "attr", None) or getattr(node, "id", None)
        for node in ast.walk(ast.parse(source))
        if isinstance(node, (ast.Attribute, ast.Name))
    }
    assert not used & NEWER_THAN_1_11, used & NEWER_THAN_1_11


# Upstream SciPy bdf.py units, by release. 1.15.3 and 1.17.1 (the other locked releases)
# differ from 1.18.1 in API only: identity by eye(), csc_matrix everywhere, no index cast.
UPSTREAM_BDF_1_18_1 = {
    "MAX_ORDER": "3662c3ac30ec",
    "NEWTON_MAXITER": "e83e131e267b",
    "MIN_FACTOR": "c391a45d55eb",
    "MAX_FACTOR": "e9791c343679",
    "compute_R": "a69468da1eef",
    "change_D": "143b48dc848b",
    "solve_bdf_system": "0eb4c072f2e7",
    "BDF.__init__": "d031dfe64066",
    "BDF._validate_jac": "9fd1f9795bd3",
    "BDF._step_impl": "ead6f848d434",
    "BDF._dense_output_impl": "7d47fb17c428",
    "BdfDenseOutput.__init__": "42f865ad6606",
    "BdfDenseOutput._call_impl": "09ab26a8f105",
    STRUCTURE: "f4d31448b2b0",
}
UPSTREAM_BDF_OLDER = {  # reviewed releases: (first, last) -> units that differ from 1.18.1
    ("1.15.3", "1.17.1"): {
        "BDF.__init__": "c925e883f427",  # eye(), not eye_array()
        "BDF._validate_jac": "0c9276af138c",  # csc_matrix everywhere, no index cast
        STRUCTURE: "db728fd30ba1",  # imports csc_matrix, eye
    },
}
REVIEWED_BDF_RELEASES = ("1.15.3", "1.17.1", "1.18.1")
# The units of bdf.py the changes touch (module docstring); every other is verbatim.
MODIFIED_UNITS = {"BDF.__init__", "BDF._validate_jac", "BDF._step_impl", STRUCTURE}


def _version(v):
    """(major, minor, micro) of a release string."""
    return tuple(int(x) for x in v.split(".")[:3])


def test_installed_upstream_bdf_source_is_a_reviewed_release():
    """Upstream bdf.py hashes to a reviewed release's fingerprints; a release not reviewed
    (a lock bump) passes only if no vendored unit changed against 1.18.1."""
    from scipy.integrate._ivp import bdf as up_bdf

    found = source_fingerprints(Path(up_bdf.__file__).read_text(encoding="utf-8"))
    expected = dict(UPSTREAM_BDF_1_18_1)
    if scipy.__version__ in REVIEWED_BDF_RELEASES:
        for (first, last), units in UPSTREAM_BDF_OLDER.items():
            if _version(first) <= _version(scipy.__version__) <= _version(last):
                expected.update(units)
    changed = sorted(u for u in expected.keys() | found.keys() if expected.get(u) != found.get(u))
    assert not changed, f"vendored units changed upstream: {changed}. {SENTINEL_HINT}"


def test_vendored_units_are_upstream_1_18_1_verbatim():
    """Every unit of bdf.py outside the change list is SciPy 1.18.1's code, unedited."""
    ours = source_fingerprints(Path(bdf.__file__).read_text(encoding="utf-8"))
    assert MODIFIED_UNITS <= ours.keys()
    verbatim = {u: f for u, f in UPSTREAM_BDF_1_18_1.items() if u not in MODIFIED_UNITS}
    edited = sorted(u for u, f in verbatim.items() if ours.get(u) != f)
    assert not edited, f"vendored units differ from SciPy 1.18.1 outside changes 1–3: {edited}"
    added = {"SCIPY_VERSION", "SCIPY_COMMIT", "_AT_ACCEPTED", "at_accepted_state"}
    assert set(ours) - set(UPSTREAM_BDF_1_18_1) == added


def test_differences_array_starts_defined(monkeypatch):
    """D's rows past the state start defined (change 3): np.empty's stale bits, a signalling
    NaN among them, raised "invalid value encountered in subtract" at the first step's
    D[order + 2] = d - D[order + 1] in a fit pool worker on Windows."""
    real_empty = np.empty

    def stale(shape, dtype=float, *a, **k):
        out = real_empty(shape, dtype, *a, **k)
        if out.dtype == np.float64:
            out.view(np.uint64)[...] = 0x7FF0000000000001  # a signalling NaN in every word
        return out

    monkeypatch.setattr(np, "empty", stale)
    solver = BDF(robertson, 0.0, [1.0, 0.0, 0.0], 40.0, rtol=1e-6, atol=1e-10, jac=robertson_jac)
    monkeypatch.undo()
    assert np.isfinite(solver.D).all(), "D starts with undefined rows"
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        while solver.status == "running":
            solver.step()
    assert solver.status == "finished"
