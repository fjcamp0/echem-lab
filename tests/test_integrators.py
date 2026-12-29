"""Tests of echemlab.integrators.MassMatrixRadau, the vendored SciPy Radau with a mass matrix.

Inputs: small ODE systems with closed-form solutions or with upstream SciPy ``Radau`` as
the reference. Outputs: pass/fail. The sentinel (M = I against the installed upstream
``scipy.integrate.Radau``, step for step) fails loudly when upstream changes the method:
read the upstream diff and port it by hand (module docstring of echemlab/integrators.py).
The guard on the vendored dense output sits beside the upstream one in
test_upstream_sentinels.py.
"""

import ast
import copy
import hashlib
import io
import re
import tokenize
from pathlib import Path

import _sens_models as sm
import numpy as np
import pytest
import scipy
from scipy.integrate import Radau, solve_ivp
from scipy.sparse import csc_array, csc_matrix, diags

from echemlab import integrators
from echemlab.integrators import MassMatrixRadau, SensitivityHook

SENTINEL_HINT = (
    f"upstream scipy.integrate.Radau (SciPy {scipy.__version__}) no longer matches the "
    f"vendored copy of SciPy {integrators.SCIPY_VERSION}: read the upstream radau.py diff "
    "and port the change by hand into echemlab/integrators.py (never re-copy over the "
    "M0e changes)."
)


# --- problems ---------------------------------------------------------------------------


def robertson(t, y):
    """Robertson's stiff chemical kinetics (Hairer & Wanner II, IV.1 eq. 1.4)."""
    a, b, c = y
    return np.array([-0.04 * a + 1e4 * b * c, 0.04 * a - 1e4 * b * c - 3e7 * b * b, 3e7 * b * b])


def robertson_jac(t, y):
    """Exact Jacobian of robertson."""
    a, b, c = y
    return np.array(
        [
            [-0.04, 1e4 * c, 1e4 * b],
            [0.04, -1e4 * c - 6e7 * b, -1e4 * b],
            [0.0, 6e7 * b, 0.0],
        ]
    )


N_DIFF = 40


def diffusion_reaction(t, y):
    """1-D diffusion with a cubic sink and a sinusoidal boundary (tridiagonal Jacobian)."""
    lap = np.empty_like(y)
    lap[1:-1] = y[:-2] - 2 * y[1:-1] + y[2:]
    lap[0] = np.sin(5 * t) - 2 * y[0] + y[1]
    lap[-1] = y[-2] - y[-1]
    return 400.0 * lap - y**3


def diffusion_reaction_vec(t, y):
    """Vectorized diffusion_reaction: y of shape (n,) or (n, k)."""
    if y.ndim == 1:
        return diffusion_reaction(t, y)
    return np.stack([diffusion_reaction(t, y[:, k]) for k in range(y.shape[1])], axis=1)


def diffusion_jac(t, y):
    """Exact Jacobian of diffusion_reaction (sparse, csc_matrix)."""
    main = -800.0 * np.ones(N_DIFF) - 3 * y**2
    main[-1] = -400.0 - 3 * y[-1] ** 2
    off = 400.0 * np.ones(N_DIFF - 1)
    return diags([off, main, off], [-1, 0, 1], format="csc")


DIFF_PATTERN = diags(
    [np.ones(N_DIFF - 1), np.ones(N_DIFF), np.ones(N_DIFF - 1)], [-1, 0, 1], format="csc"
)


def diffusion_linear(t, y):
    """diffusion_reaction without the cubic sink: linear, so its Jacobian is constant."""
    return diffusion_reaction(t, y) + y**3


# Constant Jacobian of diffusion_linear (csc_matrix). Passed as a value, not a callable, it
# takes Radau._validate_jac's constant-Jacobian branch (a mutant of that
# branch passed every test before these cases).
DIFF_LIN_JAC = diffusion_jac(0.0, np.zeros(N_DIFF))


NFEV_CAP = 200_000  # far above any run here (< 2000); a broken M change stalls, not fails


def _capped(fun):
    """fun that raises after NFEV_CAP calls, so a broken method fails instead of hanging.

    Measured on mutants: undoing M in the Newton residual or in the error estimate makes
    the step size collapse and the run crawl for minutes rather than fail.
    """
    calls = [0]

    def wrapped(t, y):
        calls[0] += 1
        if calls[0] > NFEV_CAP:
            raise RuntimeError(f"more than {NFEV_CAP} RHS calls: the integrator stalled")
        return fun(t, y)

    return wrapped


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


# --- sentinel: M = I equals upstream Radau ---------------------------------------------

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
    "diffusion_constant_sparse_jac_array": dict(
        fun=diffusion_linear, t_span=(0.0, 2.0), y0=np.zeros(N_DIFF),
        kw=dict(rtol=1e-7, atol=1e-10, jac=csc_array(DIFF_LIN_JAC)),
    ),
    "diffusion_constant_dense_jac": dict(
        fun=diffusion_linear, t_span=(0.0, 2.0), y0=np.zeros(N_DIFF),
        kw=dict(rtol=1e-7, atol=1e-10, jac=DIFF_LIN_JAC.toarray()),
    ),
    "diffusion_constant_dense_jac_list": dict(
        fun=diffusion_linear, t_span=(0.0, 2.0), y0=np.zeros(N_DIFF),
        kw=dict(rtol=1e-7, atol=1e-10, jac=DIFF_LIN_JAC.toarray().tolist()),
    ),
    "backwards_max_step_first_step": dict(
        fun=robertson, t_span=(1.0, 0.0), y0=[0.9, 1e-5, 0.1],
        kw=dict(rtol=1e-5, atol=1e-10, jac=robertson_jac, max_step=0.05, first_step=1e-4),
    ),
}  # fmt: skip


@pytest.mark.parametrize("case", sorted(SENTINEL_CASES))
@pytest.mark.parametrize("mass", ["none", "ones", "ones_index0"])
def test_sentinel_identity_mass_equals_upstream_radau(case, mass):
    """With M = I (None, all ones, or ones with an all-0 DAE index) the vendored
    copy is upstream Radau step for step."""
    c = SENTINEL_CASES[case]
    n = len(np.atleast_1d(c["y0"]))
    extra = {"none": {}, "ones": {"mass": np.ones(n)}}.get(
        mass, {"mass": np.ones(n), "index": np.zeros(n, int)}
    )
    up = _run(Radau, c["fun"], c["t_span"], c["y0"], **c["kw"])
    ours = _run(MassMatrixRadau, c["fun"], c["t_span"], c["y0"], **c["kw"], **extra)
    assert len(up.t) > 20  # a real integration, not a couple of steps
    _assert_same_run(up, ours)


def test_sentinel_solver_state_after_each_step():
    """Upstream and vendored solvers hold the same h, error memory and Newton data each step."""
    up = Radau(robertson, 0.0, [1.0, 0.0, 0.0], 40.0, rtol=1e-6, atol=1e-10, jac=robertson_jac)
    ours = MassMatrixRadau(
        robertson, 0.0, [1.0, 0.0, 0.0], 40.0, rtol=1e-6, atol=1e-10, jac=robertson_jac
    )
    assert ours.newton_tol == up.newton_tol and ours.h_abs == up.h_abs, SENTINEL_HINT
    while up.status == "running":
        up.step()
        ours.step()
        assert ours.status == up.status
        assert (ours.t, ours.h_abs, ours.h_abs_old) == (up.t, up.h_abs, up.h_abs_old)
        assert ours.error_norm_old == up.error_norm_old, SENTINEL_HINT
        np.testing.assert_array_equal(ours.Z, up.Z, err_msg=SENTINEL_HINT)
        np.testing.assert_array_equal(ours.sol.Q, up.sol.Q, err_msg=SENTINEL_HINT)


# --- the vendored module stays inside the SciPy >= 1.11 public API (N-2) ---------------

# Public SciPy names newer than 1.11 that upstream radau.py uses or might grow into.
NEWER_THAN_1_11 = {"eye_array", "safely_cast_index_arrays", "diags_array", "random_array"}


def test_vendored_module_imports_no_private_or_new_scipy_name():
    """integrators.py imports only public SciPy names that exist in SciPy 1.11."""
    source = Path(integrators.__file__).read_text(encoding="utf-8")
    scipy_imports = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            assert node.level == 0, "relative import in the vendored module"
            if module.split(".")[0] == "scipy":
                scipy_imports += [(module, a.name) for a in node.names]
        elif isinstance(node, ast.Import):
            for a in node.names:
                assert a.name.split(".")[0] != "scipy" or a.name == "scipy", a.name
    assert scipy_imports, "the grep found no SciPy import at all"
    for module, name in scipy_imports:
        assert not any(part.startswith("_") for part in module.split(".")), module
        assert not name.startswith("_"), f"{module}.{name}"
        assert name not in NEWER_THAN_1_11, f"{module}.{name} is newer than SciPy 1.11"
    # No attribute access into a private SciPy module either (e.g. scipy.optimize._numdiff).
    code = " ".join(
        tok.string
        for tok in tokenize.generate_tokens(io.StringIO(source).readline)
        if tok.type not in (tokenize.STRING, tokenize.COMMENT)
    )
    assert not re.search(r"\bscipy\b", code.replace("from scipy", "")), "scipy used by name"
    assert "__import__" not in code and "importlib" not in code
    # Nor a newer name reached as an attribute (scipy.sparse.eye_array) or a bare name.
    used = {
        getattr(node, "attr", None) or getattr(node, "id", None)
        for node in ast.walk(ast.parse(source))
        if isinstance(node, (ast.Attribute, ast.Name))
    }
    assert not used & NEWER_THAN_1_11, used & NEWER_THAN_1_11


def test_pin_is_recorded():
    """The module records the SciPy version and commit it was copied from."""
    assert integrators.SCIPY_VERSION == "1.18.1"
    assert re.fullmatch(r"[0-9a-f]{40}", integrators.SCIPY_COMMIT)
    doc = integrators.__doc__
    assert integrators.SCIPY_VERSION in doc and integrators.SCIPY_COMMIT in doc
    assert "Redistribution and use in source and binary forms" in doc  # BSD terms kept


# --- source drift: AST fingerprints of the vendored units -----------
#
# The sentinels above catch upstream changes only on the paths they exercise. These two
# tests catch any change of source: every vendored unit (top-level function, method or
# constant of upstream radau.py, and the common.py helpers copied here) is hashed from its
# AST with docstrings dropped, so a comment, docstring or formatting change does not count
# and any change of code does. Reviewed: every SciPy release from 1.11.0 to 1.18.1 (the
# tagged radau.py and common.py, each read); the variants older than the vendored
# 1.18.1 are listed below with what changed. A failure means upstream changed: read the
# diff, port what matters by hand (SENTINEL_HINT), then record the new fingerprints here.
# Of the older variants, two change behaviour against the vendored code: before 1.14 the
# automatic first step is not clamped to the interval and max_step, and before 1.18 a
# sparse Jacobian comes back as csc_matrix whatever its input class; the step-for-step
# sentinels can therefore differ there. The lock pins 1.18.1.

VENDORED_COMMON = (
    "EPS", "validate_first_step", "validate_max_step", "warn_extraneous", "validate_tol",
    "norm", "select_initial_step", "NUM_JAC_DIFF_REJECT", "NUM_JAC_DIFF_SMALL",
    "NUM_JAC_DIFF_BIG", "NUM_JAC_MIN_FACTOR", "NUM_JAC_FACTOR_INCREASE",
    "NUM_JAC_FACTOR_DECREASE", "num_jac", "_dense_num_jac", "_sparse_num_jac",
)  # fmt: skip

STRUCTURE = "<module structure>"  # imports, class headers, other executable statements


# Units of integrators.py that are upstream's with the mass-matrix changes (module docstring,
# the first five changes): fingerprinted upstream only, tested behaviourally here.
MODIFIED_UNITS = {
    "Radau.__init__", "Radau._validate_jac", "Radau._step_impl", "solve_collocation_system",
    "validate_tol", STRUCTURE,  # STRUCTURE: the imports differ (API floor, module docstring)
}  # fmt: skip


def _ast_key(node):
    """AST serialisation, the same on Python 3.10–3.14 (checked): empty fields, None skipped."""
    if isinstance(node, ast.AST):
        if isinstance(node, (ast.Load, ast.Store, ast.Del)):
            return type(node).__name__
        fields = []
        for name, value in ast.iter_fields(node):
            if value is None or value == [] or name == "type_comment":
                continue
            fields.append(f"{name}={_ast_key(value)}")
        return f"{type(node).__name__}({','.join(fields)})"
    if isinstance(node, list):
        return "[" + ",".join(_ast_key(n) for n in node) + "]"
    return repr(node)


def _drop_docstring(node):
    """The node, with a leading docstring dropped from its body in place."""
    body = getattr(node, "body", None)  # a lambda's body is an expression, not a list
    if (
        isinstance(body, list)
        and body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        node.body = body[1:] or [ast.Pass()]
    return node


def source_fingerprints(source, keep=None):
    """{unit name: 12-hex SHA-256 of its docstring-free AST} for a module's source.

    Units: top-level functions, methods, and simple assignments by name. With keep=None
    (a whole module) one more unit, STRUCTURE, hashes everything else that executes:
    imports, other top-level statements (C *= 2, if-blocks, ...), and each class's header
    (bases, keywords, decorators) and non-method body. With keep (a subset of a larger
    module, common.py) only the named units are covered.
    """
    out, rest = {}, []
    for stmt in ast.parse(source).body:
        if isinstance(stmt, ast.FunctionDef):
            units = [(stmt.name, stmt)]
        elif isinstance(stmt, ast.ClassDef):
            units = [
                (f"{stmt.name}.{m.name}", m) for m in stmt.body if isinstance(m, ast.FunctionDef)
            ]
            header = copy.deepcopy(_drop_docstring(stmt))
            header.body = [m for m in header.body if not isinstance(m, ast.FunctionDef)]
            rest.append(header)
        elif isinstance(stmt, ast.Assign) and all(isinstance(t, ast.Name) for t in stmt.targets):
            units = [(t.id, stmt) for t in stmt.targets]
        else:
            rest.append(stmt)
            continue
        for name, node in units:
            if keep is None or name.split(".")[0] in keep:
                for sub in ast.walk(node):
                    _drop_docstring(sub)
                out[name] = hashlib.sha256(_ast_key(node).encode()).hexdigest()[:12]
    if keep is None:
        out[STRUCTURE] = hashlib.sha256(_ast_key(rest).encode()).hexdigest()[:12]
    return out


# Upstream SciPy 1.18.1 (the vendored release), radau.py units then common.py helpers.
UPSTREAM_1_18_1 = {
    "S6": "e74532288f65",
    "C": "911e86f0742c",
    "E": "182995578b84",
    "MU_REAL": "bebcf556c9bf",
    "MU_COMPLEX": "8482c4758628",
    "T": "5f675f7ae436",
    "TI": "734defff6985",
    "TI_REAL": "df19de43b05e",
    "TI_COMPLEX": "8774af9f71ed",
    "P": "d2cbde69a442",
    "NEWTON_MAXITER": "9918c8685954",
    "MIN_FACTOR": "c391a45d55eb",
    "MAX_FACTOR": "e9791c343679",
    "solve_collocation_system": "758f54e30d1b",
    "predict_factor": "9f73e4020ce4",
    "Radau.__init__": "66d22d822f88",
    "Radau._validate_jac": "cd8eb5a06c77",
    "Radau._step_impl": "e9714ab3ff9a",
    "Radau._compute_dense_output": "0dc78246191b",
    "Radau._dense_output_impl": "b1ad9ff123f0",
    "RadauDenseOutput.__init__": "414467c0d367",
    "RadauDenseOutput._call_impl": "5eb881396296",
    "EPS": "f3bd4558239c",
    "validate_first_step": "8d8f4384c91f",
    "validate_max_step": "35169c5f03a4",
    "warn_extraneous": "66e31dbf2304",
    "validate_tol": "1a276d115b42",
    "norm": "52c6b601e95f",
    "select_initial_step": "5c245d8ec77e",
    "NUM_JAC_DIFF_REJECT": "80b46c8db6e6",
    "NUM_JAC_DIFF_SMALL": "e772e94df1df",
    "NUM_JAC_DIFF_BIG": "d882f1718123",
    "NUM_JAC_MIN_FACTOR": "8fef9f2c7cb8",
    "NUM_JAC_FACTOR_INCREASE": "b6e746cecd6d",
    "NUM_JAC_FACTOR_DECREASE": "f84d510a68c5",
    "num_jac": "98d128d0d954",
    "_dense_num_jac": "edc499495472",
    "_sparse_num_jac": "0ca455dc3c81",
    STRUCTURE: "2d905e60349a",  # radau.py only
}

# Releases reviewed whose source differs from 1.18.1 in a vendored unit:
# unit -> [(first, last release, fingerprint, what differs from 1.18.1)].
UPSTREAM_OLDER = {
    "Radau.__init__": [
        ("1.11.0", "1.13.1", "29cdeefce253", "select_initial_step without t_bound, max_step"),
        ("1.14.0", "1.17.1", "2b658f747262", "sparse identity by eye(), not eye_array()"),
    ],
    "Radau._validate_jac": [
        ("1.11.0", "1.14.1", "40d808496d30", "csc_matrix everywhere; str.format messages"),
        ("1.15.0", "1.17.1", "1f383154bb6c", "csc_matrix everywhere (1.18 keeps the input class)"),
    ],
    "warn_extraneous": [
        ("1.11.0", "1.11.4", "d789ccf9621a", "warning without stacklevel"),
        ("1.12.0", "1.14.1", "6b5f8896c025", "str.format message"),
    ],
    "validate_tol": [("1.11.0", "1.11.4", "0cd514097b34", "warning without stacklevel")],
    "select_initial_step": [
        ("1.11.0", "1.13.1", "f687391c1c1c", "no clamp of h0 to the interval and max_step"),
    ],
    "_sparse_num_jac": [
        ("1.11.0", "1.17.1", "dc7f93658e6f", "coo_matrix→csc; float h_vecs; returns csc_matrix"),
    ],
    STRUCTURE: [("1.11.0", "1.17.1", "1c77bb0e3698", "imports csc_matrix, eye; no eye_array")],
}  # fmt: skip

REVIEWED_RELEASES = (
    "1.11.0", "1.11.1", "1.11.2", "1.11.3", "1.11.4", "1.12.0", "1.13.0", "1.13.1", "1.14.0",
    "1.14.1", "1.15.0", "1.15.1", "1.15.2", "1.15.3", "1.16.0", "1.16.1", "1.16.2", "1.16.3",
    "1.17.0", "1.17.1", "1.18.0", "1.18.1",
)  # fmt: skip


def _release(version):
    """(major, minor, micro) of a SciPy version string, None for a pre-release or dev."""
    m = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)", version)
    return tuple(int(x) for x in m.groups()) if m else None


def expected_upstream_fingerprints(version):
    """Reviewed fingerprints for a SciPy release; 1.18.1's for one not reviewed."""
    out = dict(UPSTREAM_1_18_1)
    v = _release(version)
    if version not in REVIEWED_RELEASES:
        return out
    for unit, variants in UPSTREAM_OLDER.items():
        for first, last, fingerprint, _why in variants:
            if _release(first) <= v <= _release(last):
                out[unit] = fingerprint
    return out


def test_installed_upstream_radau_source_is_a_reviewed_release():
    """Upstream radau.py and common.py hash to a reviewed release's fingerprints.

    An unreviewed release (1.19 or later, a dev build) passes only if no vendored unit
    changed against 1.18.1.
    """
    from scipy.integrate._ivp import common as up_common
    from scipy.integrate._ivp import radau as up_radau

    found = source_fingerprints(Path(up_radau.__file__).read_text(encoding="utf-8"))
    found.update(
        source_fingerprints(
            Path(up_common.__file__).read_text(encoding="utf-8"), keep=VENDORED_COMMON
        )
    )
    expected = expected_upstream_fingerprints(scipy.__version__)
    changed = sorted(u for u in expected.keys() | found.keys() if expected.get(u) != found.get(u))
    assert not changed, f"vendored units changed upstream: {changed}. {SENTINEL_HINT}"


def test_vendored_units_are_upstream_1_18_1_verbatim():
    """Every vendored unit outside the list of changes is SciPy 1.18.1's code, unedited."""
    source = Path(integrators.__file__).read_text(encoding="utf-8")
    ours = source_fingerprints(source.replace("MassMatrixRadau", "Radau"))
    assert MODIFIED_UNITS <= ours.keys()
    verbatim = {u: f for u, f in UPSTREAM_1_18_1.items() if u not in MODIFIED_UNITS}
    edited = sorted(u for u, f in verbatim.items() if ours.get(u) != f)
    assert not edited, f"vendored units differ from SciPy 1.18.1 outside changes 1–5: {edited}"


@pytest.mark.parametrize("density", [0.05, 0.2, 0.6])
@pytest.mark.parametrize("kind", ["dense", "csc_matrix", "csc_array"])
def test_vendored_group_columns_matches_scipy(density, kind):
    """Same groups as SciPy's compiled group_columns (test-only import of the private one)."""
    from scipy.optimize._numdiff import group_columns as scipy_group_columns

    rng = np.random.default_rng(7)
    a = (rng.random((60, 45)) < density).astype(float)
    a[3, :] = 0.0  # an empty row
    a[:, 5] = 0.0  # an empty column
    pattern = {"dense": a, "csc_matrix": csc_matrix(a), "csc_array": csc_array(a)}[kind]
    for order in (0, 3, None, np.arange(45)[::-1]):
        if order is None:
            continue  # a fresh random permutation each call: nothing to compare
        expected = scipy_group_columns(pattern, order)
        np.testing.assert_array_equal(integrators.group_columns(pattern, order), expected)


# --- mass matrix c > 0 against the ODE divided through by c ----------------------------


def _assert_same_path(mm, div):
    """Mass-matrix run equals the divided-ODE run: same steps, same solution to 1e-12.

    The two are the same method in exact arithmetic (M·W against W, M·ZE against ZE), so the
    step count must match. The step *times* agree only to ~1e-7 relative: the controller
    scales h by error_norm^(-1/4), and the error estimate is a near-cancelling f + ZE whose
    rounding differs between the two forms (measured 3.4e-8 at rtol 1e-8). The solution,
    compared where both are defined at the same t (end point, dense output), agrees to
    ≤ 5e-15 (a prototype gave equal steps, |Δy_end| ≤ 3e-15). The criterion is
    "same steps and ≤ 1e-12": same step count, y ≤ 1e-12 at common times, step times to
    5e-7 relative.

    The step-time limit is 5e-7 because the rounding of the two forms
    differs between x86/OpenBLAS and ARM/Accelerate, and it accumulates over ~270 steps
    (measured 3.4e-8 on an Apple M2, 1.54e-7 on Windows x86). The y checks stay at 1e-12.
    """
    assert mm.success and div.success
    assert len(mm.t) == len(div.t) > 20
    np.testing.assert_allclose(mm.t, div.t, rtol=5e-7, atol=0)
    assert np.max(np.abs(mm.y[:, -1] - div.y[:, -1])) <= 1e-12
    t = np.linspace(mm.t[0], mm.t[-1], 1001)
    assert np.max(np.abs(mm.sol(t) - div.sol(t))) <= 1e-12


K1, K2, Q, C = 1.0, 1.0, 1.0, 1e-3  # a' = -K1 a ; C b' = -K2 b + Q a  (λ = K2/C = 1000)
Y0 = np.array([1.0, 0.3])


def mm_rhs(t, y):
    """Right-hand side f of M y' = f with M = diag(1, C)."""
    return np.array([-K1 * y[0], -K2 * y[1] + Q * y[0]])


def mm_jac(t, y):
    """Exact Jacobian of mm_rhs."""
    return np.array([[-K1, 0.0], [Q, -K2]])


def divided_rhs(t, y):
    """The same system divided through by M: y' = M⁻¹ f."""
    return mm_rhs(t, y) / np.array([1.0, C])


def divided_jac(t, y):
    """Exact Jacobian of divided_rhs."""
    return mm_jac(t, y) / np.array([1.0, C])[:, None]


def mm_exact(t):
    """Closed form: a = e^{-K1 t}, b = b0 e^{-λt} + β (e^{-K1 t} - e^{-λ t})/(λ - K1)."""
    lam, beta = K2 / C, Q / C
    a = Y0[0] * np.exp(-K1 * t)
    b = Y0[1] * np.exp(-lam * t) + beta * Y0[0] * (np.exp(-K1 * t) - np.exp(-lam * t)) / (lam - K1)
    return np.array([a, b])


@pytest.mark.parametrize("jac", ["exact", "numjac"])
def test_mass_given_first_step_equals_divided_ode(jac):
    """M = diag(1, c), given first step: same steps as y' = M⁻¹f and |Δy| ≤ 1e-12."""
    kw = dict(rtol=1e-8, atol=1e-12, first_step=1e-6)
    mm = _run(
        MassMatrixRadau, mm_rhs, (0.0, 5.0), Y0, mass=[1.0, C],
        jac=mm_jac if jac == "exact" else None, **kw,
    )  # fmt: skip
    div = _run(
        Radau, divided_rhs, (0.0, 5.0), Y0, jac=divided_jac if jac == "exact" else None, **kw
    )
    assert mm.success and div.success
    _assert_same_path(mm, div)
    # And both against the closed form (the absolute floor is atol-sized).
    err = np.max(np.abs(mm.y - mm_exact(mm.t)), axis=1)
    assert err[0] < 1e-8 and err[1] < 1e-8 * np.max(np.abs(mm_exact(mm.t)[1]))


def test_mass_matrix_closed_form_with_scaled_component():
    """Closed form of the scaled linear system through solve_ivp's dense output."""
    sol = _run(MassMatrixRadau, mm_rhs, (0.0, 5.0), Y0, mass=[1.0, C], rtol=1e-10, atol=1e-13)
    assert sol.success
    t = np.linspace(0.0, 5.0, 501)
    exact = mm_exact(t)
    assert np.max(np.abs(sol.sol(t) - exact)) < 1e-8 * np.max(np.abs(exact))


# --- convergence order under step refinement -----------------------
#
# Manufactured slow/fast problem M y' = J y + g(t), M = diag(1, c), c = C = 1e-3, with g
# chosen so that y*(t) = (1 + sin 2ωt, cos 3ωt) is the exact solution from y*(0). J is
# constant and f linear, so with the exact J one Newton iteration solves the collocation
# system and the second confirms it: the errors measured are the method's, not Newton's.
# Fixed steps h, h/2, h/4 (dyadic, so no ragged last step): first_step = max_step = h and
# tolerances loose enough that no step is rejected or shortened. The error estimate and
# step controller are not under test here; the collocation with M is.
#
# Expected rates (Hairer & Wanner II, 2nd ed.: Radau IIA s = 3, order 5, IV.5 Table 5.6,
# p. 74; stiff components VI.3 Table 3.1, p. 403): with hλ ≪ 1 (λ ≈ 1/c) the classical order
# 2s − 1 = 5 at the end point for both components; with hλ ≫ 1 the stiff regime, where the
# slow y has O(h⁵) + O(c²h³) (Table 3.1; with c = 1e-3 the h⁵ term dominates) and the fast z
# drops to the stage order, O(h⁵) + O(c h³), an order reduction the test allows instead of
# demanding 5. The dense output is the collocation polynomial of degree s, order s + 1 = 4
# in both regimes. Measured on SciPy 1.18.1: resolved rates 4.84–4.99 (end) and 3.92–4.04
# (dense); stiff 4.5–4.8 (slow end), 3.01–3.14 (fast end), 3.96–4.00 (dense).

CONV_J = np.array([[-1.0, 0.5], [1.0, -1.0]])
CONV_M = np.array([1.0, C])


def _convergence_errors(omega, t_end, h):
    """Fixed-step errors (slow end, fast end, slow dense, fast dense) of the manufactured run."""

    def y_star(t):
        return np.array([1.0 + np.sin(2 * omega * t), np.cos(3 * omega * t)])

    def dy_star(t):
        return np.array([2 * omega * np.cos(2 * omega * t), -3 * omega * np.sin(3 * omega * t)])

    def rhs(t, y):
        return CONV_J @ y + (CONV_M * dy_star(t) - CONV_J @ y_star(t))

    sol = _run(
        MassMatrixRadau, rhs, (0.0, t_end), y_star(0.0), mass=CONV_M, jac=CONV_J,
        first_step=h, max_step=h, rtol=1e3, atol=1e3,
    )  # fmt: skip
    assert sol.success
    np.testing.assert_array_equal(np.diff(sol.t), h)  # truly fixed steps
    t = np.linspace(0.0, t_end, 4097)
    t = t[np.abs(t / h - np.round(t / h)) > 1e-6]  # between nodes: the polynomial, not y_n
    end = np.abs(sol.y[:, -1] - y_star(t_end))
    dense = np.max(np.abs(sol.sol(t) - y_star(t)), axis=1)
    return np.concatenate([end, dense])


@pytest.mark.parametrize(
    "regime, omega, t_end, h, min_rates",
    [
        # hλ = 0.49, 0.24, 0.12: classical order 5 at the end point, 4 in between.
        ("resolved", 300.0, 2.0**-4, 2.0**-11, (4.6, 4.6, 3.7, 3.7)),
        # hλ = 125, 62, 31: slow ≥ 4, fast reduced to the stage order 3, dense 4.
        ("stiff", 1.0, 2.0, 2.0**-3, (4.2, 2.8, 3.7, 3.7)),
    ],
)
def test_mass_matrix_convergence_order(regime, omega, t_end, h, min_rates):
    """h, h/2, h/4 on the c = 1e-3 slow/fast problem: observed orders in each regime."""
    errors = np.array([_convergence_errors(omega, t_end, h / k) for k in (1, 2, 4)])
    assert np.all(errors[-1] > 1e3 * np.finfo(float).eps), errors  # above round-off
    rates = np.log2(errors[:-1] / errors[1:])  # two successive halvings
    assert np.all(rates >= np.array(min_rates)), f"{regime}: rates {rates}"
    if regime == "stiff":
        # The fast end-point error is the O(c h³) term the reduction predicts, not O(h³).
        fast_end = errors[:, 1]
        hs = h / np.array([1, 2, 4])
        assert np.all(fast_end < 3 * C * hs**3) and np.all(fast_end > 0.3 * C * hs**3)


def test_mass_matrix_is_not_ignored():
    """Mutant check: the same f integrated with M = I gives a different (wrong) b."""
    right = _run(MassMatrixRadau, mm_rhs, (0.0, 1.0), Y0, mass=[1.0, C], rtol=1e-8, atol=1e-12)
    wrong = _run(MassMatrixRadau, mm_rhs, (0.0, 1.0), Y0, rtol=1e-8, atol=1e-12)
    exact = mm_exact(np.array([1.0]))[:, 0]
    assert abs(right.y[1, -1] - exact[1]) < 1e-9
    assert abs(wrong.y[1, -1] - exact[1]) > 1e-2


def test_mass_automatic_first_step_uses_minv_f():
    """Automatic first step: the M⁻¹f rule, i.e. the divided ODE's, not upstream's f rule."""
    mm = MassMatrixRadau(mm_rhs, 0.0, Y0, 5.0, mass=[1.0, C], rtol=1e-6, atol=1e-10)
    div = Radau(divided_rhs, 0.0, Y0, 5.0, rtol=1e-6, atol=1e-10)
    assert mm.h_abs == div.h_abs
    f_rule = integrators.select_initial_step(
        mm_rhs, 0.0, Y0, 5.0, np.inf, mm_rhs(0.0, Y0), 1.0, 3, 1e-6, 1e-10
    )
    assert f_rule != pytest.approx(mm.h_abs, rel=1e-3)  # the mass-matrix form's rule matters here
    # Same steps as the divided ODE from there on (equal start, equal arithmetic up to
    # the M·W vs W rounding).
    a = _run(MassMatrixRadau, mm_rhs, (0, 5), Y0, mass=[1.0, C], rtol=1e-6, atol=1e-10)
    b = _run(Radau, divided_rhs, (0, 5), Y0, rtol=1e-6, atol=1e-10)
    _assert_same_path(a, b)


# --- y_mag in the tolerance scales (the core's drop row) ---------


def test_y_mag_of_abs_y_is_the_default_run():
    """y_mag(t, y) = |y| is the default scale (None, upstream's |y|) step for step."""
    kw = dict(mass=[1.0, C], rtol=1e-6, atol=1e-10)
    a = _run(MassMatrixRadau, mm_rhs, (0.0, 5.0), Y0, **kw)
    b = _run(MassMatrixRadau, mm_rhs, (0.0, 5.0), Y0, y_mag=lambda t, y: np.abs(y), **kw)
    _assert_same_run(a, b)


def test_y_mag_weighs_the_error():
    """A larger magnitude on a row loosens its relative tolerance (fewer steps, a larger
    error), read at (t, y) of the step's start and end; the result stays converged."""
    seen = set()

    def mag(t, y):
        """|y| with b weighed as if 1e3 times larger."""
        seen.add(float(t))
        m = np.abs(y)
        m[1] *= 1e3
        return m

    kw = dict(mass=[1.0, C], rtol=1e-8, atol=1e-14)
    a = _run(MassMatrixRadau, mm_rhs, (0.0, 1.0), Y0, **kw)
    b = _run(MassMatrixRadau, mm_rhs, (0.0, 1.0), Y0, y_mag=mag, **kw)
    exact = mm_exact(np.array([1.0]))[:, 0]
    assert b.nfev < a.nfev
    assert len(seen) > 2
    assert abs(b.y[1, -1] - exact[1]) > abs(a.y[1, -1] - exact[1])
    assert abs(b.y[1, -1] - exact[1]) < 1e-4 * abs(exact[1])


def test_y_mag_must_be_callable():
    """A y_mag that is not callable is refused at construction."""
    with pytest.raises(ValueError, match="y_mag"):
        MassMatrixRadau(mm_rhs, 0.0, Y0, 1.0, mass=[1.0, C], y_mag=1.0)


# --- the re-estimate after a rejected step (second half of the error-estimate change) ----------

# A first step of 1.0 on the λ = 1000 system is far too large: the controller rejects it,
# and the next trial (still error_norm > 1) takes the re-estimate f(t, y + err) + M·ZE.
# Measured: 5 re-estimates in 89 steps, the same in the mass-matrix and divided runs.
REEST_KW = dict(rtol=1e-6, atol=1e-12, first_step=1.0)


def _stepped_with_reestimates(cls, fun, y0, **kw):
    """Step a solver to the end; return (solver, accepted steps, re-estimates taken).

    With an exact Jacobian, the only RHS call at the step's own start time t during step()
    is the rejected-step re-estimate: Newton evaluates at t + c_i h (c_i > 0) and the new
    f at t + h.
    """
    state = {"solver": None, "inside": False, "hits": 0}

    def counted(t, y):
        s = state["solver"]
        if state["inside"] and t == s.t:
            state["hits"] += 1
        return fun(t, y)

    s = cls(_capped(counted), 0.0, y0, 5.0, **kw)
    state["solver"] = s
    steps = 0
    while s.status == "running":
        state["inside"] = True
        s.step()
        state["inside"] = False
        steps += 1
    assert s.status == "finished"
    return s, steps, state["hits"]


@pytest.mark.parametrize("mass", ["none", "ones"])
def test_sentinel_rejected_step_reestimate_equals_upstream_radau(mass):
    """M = I through the rejected-step re-estimate: the branch runs, and step for step upstream."""
    extra = {} if mass == "none" else {"mass": np.ones(2)}
    _, n_up, hits_up = _stepped_with_reestimates(
        Radau, divided_rhs, Y0, jac=divided_jac, **REEST_KW
    )
    _, n_ours, hits_ours = _stepped_with_reestimates(
        MassMatrixRadau, divided_rhs, Y0, jac=divided_jac, **REEST_KW, **extra
    )
    assert hits_up >= 3 and (n_ours, hits_ours) == (n_up, hits_up), SENTINEL_HINT
    up = _run(Radau, divided_rhs, (0.0, 5.0), Y0, jac=divided_jac, **REEST_KW)
    ours = _run(MassMatrixRadau, divided_rhs, (0.0, 5.0), Y0, jac=divided_jac, **REEST_KW, **extra)
    _assert_same_run(up, ours)


def test_mass_rejected_step_reestimate_equals_divided_ode():
    """M = diag(1, c) through the re-estimate: M·ZE there too gives the divided ODE's path."""
    _, n_mm, hits_mm = _stepped_with_reestimates(
        MassMatrixRadau, mm_rhs, Y0, mass=[1.0, C], jac=mm_jac, **REEST_KW
    )
    _, n_div, hits_div = _stepped_with_reestimates(
        Radau, divided_rhs, Y0, jac=divided_jac, **REEST_KW
    )
    assert hits_mm >= 3 and (n_mm, hits_mm) == (n_div, hits_div)
    mm = _run(MassMatrixRadau, mm_rhs, (0.0, 5.0), Y0, mass=[1.0, C], jac=mm_jac, **REEST_KW)
    div = _run(Radau, divided_rhs, (0.0, 5.0), Y0, jac=divided_jac, **REEST_KW)
    _assert_same_path(mm, div)


@pytest.mark.parametrize("kind", ["dense", "list", "csc_matrix", "csc_array"])
def test_mass_constant_jacobian_equals_divided_ode(kind):
    """A constant Jacobian (a value, not a callable) carries M too: the divided ODE's path."""
    as_kind = {
        "dense": np.asarray, "list": lambda a: np.asarray(a).tolist(),
        "csc_matrix": csc_matrix, "csc_array": csc_array,
    }[kind]  # fmt: skip
    kw = dict(rtol=1e-8, atol=1e-12, first_step=1e-6)
    mm = _run(
        MassMatrixRadau, mm_rhs, (0.0, 5.0), Y0, mass=[1.0, C],
        jac=as_kind(mm_jac(0.0, Y0)), **kw,
    )  # fmt: skip
    div = _run(Radau, divided_rhs, (0.0, 5.0), Y0, jac=as_kind(divided_jac(0.0, Y0)), **kw)
    _assert_same_path(mm, div)
    assert mm.njev == 0  # a constant Jacobian is never re-evaluated


def test_scalar_mass_and_sparse_jacobian():
    """A scalar mass broadcasts to every row; the sparse iteration matrix carries M."""
    c = 2.5
    sol = _run(
        MassMatrixRadau, lambda t, y: c * diffusion_reaction(t, y), (0.0, 1.0),
        np.zeros(N_DIFF), mass=c, jac=lambda t, y: c * diffusion_jac(t, y),
        rtol=1e-7, atol=1e-10, first_step=1e-4,
    )  # fmt: skip
    ref = _run(
        Radau, diffusion_reaction, (0.0, 1.0), np.zeros(N_DIFF), jac=diffusion_jac,
        rtol=1e-7, atol=1e-10, first_step=1e-4,
    )  # fmt: skip
    _assert_same_path(sol, ref)


@pytest.mark.parametrize(
    "mass",
    [[1.0, 0.0], [1.0, -1e-3], [1.0, np.nan], [1.0, np.inf], [1.0, 1.0, 1.0], [[1.0, 1.0]]],
)
def test_mass_validation(mass):
    """c = 0 without `index`, negative, non-finite or misshapen M is refused."""
    with pytest.raises(ValueError, match="mass"):
        MassMatrixRadau(mm_rhs, 0.0, Y0, 1.0, mass=mass)


# --- vector rtol ------------------------------------------------------------------


def two_blocks(t, y):
    """Block A (row 0): y' = -2y + 3cos 3t; block B (row 1): y' = -50 (y - sin t)."""
    return np.array([-2 * y[0] + 3 * np.cos(3 * t), -50.0 * (y[1] - np.sin(t))])


def block_a_exact(t):
    """Closed form of block A with y(0) = 0."""
    return (6 * np.cos(3 * t) + 9 * np.sin(3 * t) - 6 * np.exp(-2 * t)) / 13


def test_vector_rtol_block_matches_global_run():
    """One block at rtol 1e-9, the other at 1e-3: that block's rows match a global 1e-9 run."""
    kw = dict(atol=1e-14, dense_output=True)
    vec = solve_ivp(two_blocks, (0, 4), [0.0, 0.0], method=MassMatrixRadau,
                    rtol=[1e-9, 1e-3], **kw)  # fmt: skip
    tight = solve_ivp(two_blocks, (0, 4), [0.0, 0.0], method=MassMatrixRadau, rtol=1e-9, **kw)
    loose = solve_ivp(two_blocks, (0, 4), [0.0, 0.0], method=MassMatrixRadau, rtol=1e-3, **kw)
    t = np.linspace(0, 4, 801)
    exact = block_a_exact(t)
    err_vec = np.max(np.abs(vec.sol(t)[0] - exact))
    err_tight = np.max(np.abs(tight.sol(t)[0] - exact))
    err_loose = np.max(np.abs(loose.sol(t)[0] - exact))
    assert err_vec < 5e-8 and err_tight < 5e-8
    assert np.max(np.abs(vec.sol(t)[0] - tight.sol(t)[0])) < 5e-8
    assert err_loose > 100 * err_vec  # the vector entry, not luck, gives the accuracy
    assert vec.nfev < tight.nfev  # the loose block does not pay for the tight one


def test_vector_rtol_newton_tolerance_from_smallest_entry():
    """The Newton tolerance comes from the smallest rtol entry (module docstring, change 5)."""
    s = MassMatrixRadau(two_blocks, 0.0, [0.0, 0.0], 1.0, rtol=[1e-9, 1e-3])
    ref = Radau(two_blocks, 0.0, [0.0, 0.0], 1.0, rtol=1e-9)
    assert s.newton_tol == ref.newton_tol
    np.testing.assert_array_equal(s.rtol, [1e-9, 1e-3])


def test_vector_rtol_uniform_equals_scalar():
    """A vector rtol with every entry equal is the scalar run step for step."""
    a = solve_ivp(two_blocks, (0, 4), [0.0, 0.0], method=MassMatrixRadau, rtol=[1e-7, 1e-7])
    b = solve_ivp(two_blocks, (0, 4), [0.0, 0.0], method="Radau", rtol=1e-7)
    np.testing.assert_array_equal(a.t, b.t)
    np.testing.assert_array_equal(a.y, b.y)


def test_vector_rtol_validation():
    """A wrong-shape rtol is refused; a too-small entry is raised to 100·eps with a warning."""
    with pytest.raises(ValueError, match="rtol"):
        MassMatrixRadau(two_blocks, 0.0, [0.0, 0.0], 1.0, rtol=[1e-6, 1e-6, 1e-6])
    with pytest.warns(UserWarning, match="rtol"):
        s = MassMatrixRadau(two_blocks, 0.0, [0.0, 0.0], 1.0, rtol=[1e-20, 1e-3])
    assert s.rtol[0] == 100 * np.finfo(float).eps and s.rtol[1] == 1e-3


# --- singular M: algebraic rows of DAE index 1 and 2 ------------------

# Index 1: y' = cos t · e^{-z}, 0 = e^z − 3 − sin t (nonlinear constraint), y(0) = 0.
# Closed form: z = ln(3 + sin t), y = z − ln 3. (z stays ≥ ln 2: with z crossing 0 the
# finite-difference Jacobian fails on the algebraic row, module docstring change 7.)
Z1_0 = np.log(3.0)


def dae1_rhs(t, u):
    """f of M u' = f with M = diag(c, 0): row 1 is the constraint g."""
    y, z = u
    return np.array([np.cos(t) * np.exp(-z), np.exp(z) - 3.0 - np.sin(t)])


def dae1_jac(t, u):
    """Exact Jacobian of dae1_rhs."""
    _, z = u
    return np.array([[0.0, -np.cos(t) * np.exp(-z)], [0.0, np.exp(z)]])


def dae1_exact(t):
    """Closed form of the index-1 DAE."""
    z = np.log(3.0 + np.sin(t))
    return np.array([z - Z1_0, z])


# Index 2 (Hessenberg, like route (i)'s node-0 Nernst multiplier: the multiplier carries
# the flux, the constraint holds node-0 content): x1' = −x1 + λ, x2' = −x2 − λ,
# 0 = x1 − sin t. Closed form with x1(0) = 0, x2(0) = 1: x1 = sin t,
# λ = cos t + sin t, x2 = −sin t + e^{−t}.
J_DAE2 = np.array([[-1.0, 0.0, 1.0], [0.0, -1.0, -1.0], [1.0, 0.0, 0.0]])


def dae2_rhs(t, u):
    """f of M u' = f with M = diag(1, 1, 0): row 2 is the constraint, λ its multiplier."""
    x1, x2, lam = u
    return np.array([-x1 + lam, -x2 - lam, x1 - np.sin(t)])


def dae2_exact(t):
    """Closed form of the index-2 DAE."""
    return np.array([np.sin(t), -np.sin(t) + np.exp(-t), np.cos(t) + np.sin(t)])


DAE2_KW = dict(mass=[1.0, 1.0, 0.0], index=[0, 0, 2], atol=1e-12)


@pytest.mark.parametrize("c", [1.0, 1e-3])
@pytest.mark.parametrize("jac", ["exact", "numjac", "sparse"])
def test_index1_dae_closed_form(c, jac):
    """Index-1 algebraic row (c = 0) beside a differential row of mass c: closed form."""
    rhs = lambda t, u: dae1_rhs(t, u) * np.array([c, 1.0])  # noqa: E731
    jacs = {
        "exact": lambda t, u: dae1_jac(t, u) * np.array([[c], [1.0]]),
        "numjac": None,
        "sparse": lambda t, u: csc_matrix(dae1_jac(t, u) * np.array([[c], [1.0]])),
    }
    sol = _run(
        MassMatrixRadau, rhs, (0.0, 10.0), [0.0, Z1_0], mass=[c, 0.0], index=[0, 1],
        rtol=1e-8, atol=1e-12, jac=jacs[jac],
    )  # fmt: skip
    assert sol.success and len(sol.t) > 50
    t = np.linspace(0.0, 10.0, 1001)
    err = np.max(np.abs(sol.sol(t) - dae1_exact(t)), axis=1)
    assert np.all(err < 2e-8), err  # measured 9.5e-10 (y), 7.7e-10 (z)


@pytest.mark.parametrize("jac", ["dense", "sparse"])
def test_index2_dae_closed_form(jac):
    """Linear index-2 DAE from a consistent start: x to rtol, λ to O(h³) (HW VII Table 4.1)."""
    J = J_DAE2 if jac == "dense" else csc_matrix(J_DAE2)
    sol = _run(MassMatrixRadau, dae2_rhs, (0.0, 10.0), [0.0, 1.0, 1.0], rtol=1e-8, jac=J, **DAE2_KW)
    assert sol.success and len(sol.t) > 50
    t = np.linspace(0.0, 10.0, 1001)
    err = np.max(np.abs(sol.sol(t) - dae2_exact(t)), axis=1)
    # measured 1.1e-9, 1.9e-9, 4.4e-7: the index-2 variable is one order of h behind
    assert err[0] < 1e-8 and err[1] < 1e-8 and err[2] < 4e-6, err
    assert np.max(np.abs(sol.y[:, -1] - dae2_exact(10.0))) < 1e-7  # 2.1e-9 measured


@pytest.mark.parametrize("lam0", [0.0, 1000.0])
def test_index2_inconsistent_multiplier_survives(lam0):
    """An inconsistent initial multiplier (0, or 1000× its value) runs to the same solution.

    The constraint x1 = sin t holds at t0; λ(0) is wrong. Radau's first step puts λ back on
    the hidden constraint, and the h-scaled index-2 error estimate lets that step pass.
    """
    sol = _run(
        MassMatrixRadau, dae2_rhs, (0.0, 10.0), [0.0, 1.0, lam0], rtol=1e-8, jac=J_DAE2,
        **DAE2_KW,
    )  # fmt: skip
    assert sol.success
    t = np.linspace(0.1, 10.0, 1001)
    err = np.max(np.abs(sol.sol(t) - dae2_exact(t)), axis=1)
    assert err[0] < 1e-8 and err[1] < 1e-8 and err[2] < 4e-6, err  # ≤ 2.5e-9, 4.5e-7 measured


def test_index2_scaling_acts():
    """Change 7b matters: the same DAE declared index 1 (no h scaling) needs ~3× the steps.

    Measured at rtol 1e-8: 366 steps as index 2, 1069 as index 1 (the unscaled λ error
    holds the step to λ's O(h³) accuracy).
    """
    kw = dict(rtol=1e-8, atol=1e-12, jac=J_DAE2, mass=[1.0, 1.0, 0.0])
    two = _run(MassMatrixRadau, dae2_rhs, (0.0, 10.0), [0.0, 1.0, 1.0], index=[0, 0, 2], **kw)
    one = _run(MassMatrixRadau, dae2_rhs, (0.0, 10.0), [0.0, 1.0, 1.0], index=[0, 0, 1], **kw)
    assert two.success and one.success
    assert len(two.t) < 0.5 * len(one.t), (len(two.t), len(one.t))


def test_singular_first_step_ignores_algebraic_rows():
    """Change 7d: the automatic first step sees M⁻¹f on c > 0 rows and 0 on algebraic rows.

    Scaling the constraint g by 10¹² (or starting off it) leaves h₀ unchanged, and h₀ is
    the rule applied to the differential rows with the algebraic rows' f set to 0. (Mutant
    with g kept in the rule's second evaluation: 1.1e-5 s at 10¹² against 3.0e-4 s.)
    """

    def scaled(k, dz=0.0):
        return lambda t, u: dae1_rhs(t, u + np.array([0.0, dz])) * np.array([1.0, k])

    kw = dict(mass=[1.0, 0.0], index=[0, 1], rtol=1e-6, atol=1e-10)
    h = [MassMatrixRadau(scaled(k, dz), 0.0, [0.0, Z1_0], 5.0, **kw).h_abs
         for k, dz in [(1.0, 0.0), (1e12, 0.0), (1.0, 0.3)]]  # fmt: skip
    assert h[0] == h[1]

    def diff_only(t, u):
        return dae1_rhs(t, u) * np.array([1.0, 0.0])

    u0 = np.array([0.0, Z1_0])
    expected = integrators.select_initial_step(
        diff_only, 0.0, u0, 5.0, np.inf, diff_only(0.0, u0), 1.0, 3, 1e-6, 1e-10
    )
    assert h[0] == expected
    # an inconsistent start changes y' = cos t e^{-z} itself (z enters it), not through g
    off = integrators.select_initial_step(
        lambda t, u: diff_only(t, u + np.array([0.0, 0.3])), 0.0, u0, 5.0, np.inf,
        diff_only(0.0, u0 + np.array([0.0, 0.3])), 1.0, 3, 1e-6, 1e-10,
    )  # fmt: skip
    assert h[2] == off


def steady_rhs(t, u):
    """A steady state whose constraint leaves a rounding residue: g(0.1 + 0.2) = 5.6e-17."""
    y, z = u
    return np.array([1.0 - y, z - 0.3])


def test_singular_residual_check_skips_algebraic_rows():
    """Change 7c: at the rounding floor, an algebraic row's residual is g, not g / c.

    From y = 1, z = 0.1 + 0.2 every Newton increment is at the floor (change 6), so the
    residual check decides each step. Divided by c = 0, the g residue 5.6e-17 becomes inf
    and every step fails (mutant: "step size less than spacing"); as g it passes.
    """
    s = MassMatrixRadau(steady_rhs, 0.0, [1.0, 0.1 + 0.2], 1.0, mass=[1.0, 0.0], index=[0, 1])
    np.testing.assert_array_equal(s.res_mass, [1.0, 1.0])
    assert steady_rhs(0.0, [1.0, 0.1 + 0.2])[1] != 0.0  # the residue the check must accept
    sol = _run(MassMatrixRadau, steady_rhs, (0.0, 1.0), [1.0, 0.1 + 0.2], mass=[1.0, 0.0],
               index=[0, 1], jac=lambda t, u: np.array([[-1.0, 0.0], [0.0, 1.0]]),
               rtol=1e-3, atol=1.0)  # fmt: skip
    assert sol.success
    np.testing.assert_allclose(sol.y[:, -1], [1.0, 0.3], rtol=0, atol=1e-15)


def test_index_given_with_positive_mass_is_the_plain_path():
    """An all-0 index with c > 0 is the run without algebraic rows bit for bit (the
    singular-M code is bypassed)."""
    a = _run(MassMatrixRadau, mm_rhs, (0.0, 5.0), Y0, mass=[1.0, C], rtol=1e-8, atol=1e-12)
    b = _run(MassMatrixRadau, mm_rhs, (0.0, 5.0), Y0, mass=[1.0, C], index=[0, 0],
             rtol=1e-8, atol=1e-12)  # fmt: skip
    assert (a.nfev, a.njev, a.nlu) == (b.nfev, b.njev, b.nlu)
    np.testing.assert_array_equal(a.t, b.t)
    np.testing.assert_array_equal(a.y, b.y)
    s = MassMatrixRadau(mm_rhs, 0.0, Y0, 1.0, mass=[1.0, C], index=[0, 0])
    assert s.algebraic is None and s.index2 is None and s.res_mass is None


@pytest.mark.parametrize(
    "mass, index, match",
    [
        ([1.0, 0.0], None, "give `index`"),
        (0.0, None, "give `index`"),
        ([1.0, 0.0], [0, 0], "exactly on the rows"),
        ([1.0, 1.0], [0, 1], "exactly on the rows"),
        (None, [0, 1], "exactly on the rows"),
        ([1.0, 0.0], [0, 3], "0, 1 or 2"),
        ([1.0, 0.0], [0, -1], "0, 1 or 2"),
        ([1.0, 0.0], [0, 1.5], "integers"),
        ([1.0, 0.0], ["0", "1"], "integers"),
        ([1.0, 0.0], [0, 1, 0], "shape"),
    ],
)
def test_index_validation(mass, index, match):
    """c = 0 needs an index; the index is > 0 exactly on c = 0 rows, integer, 0–2."""
    with pytest.raises(ValueError, match=match):
        MassMatrixRadau(dae1_rhs, 0.0, [0.0, Z1_0], 1.0, mass=mass, index=index)


def test_index_float_integers_accepted():
    """An index given as floats with integer values (e.g. from a NumPy mask sum) is taken."""
    s = MassMatrixRadau(dae1_rhs, 0.0, [0.0, Z1_0], 1.0, mass=[1.0, 0.0], index=[0.0, 1.0])
    np.testing.assert_array_equal(s.index, [0, 1])
    np.testing.assert_array_equal(s.algebraic, [False, True])


def test_index2_no_sliver_last_step(monkeypatch):
    """Change 7e: the run to t_bound ends without a sliver step, λ(t_bound) is right.

    Steps of max_step = 0.01 to t_bound = 1 + 10⁻¹³ leave a 10⁻¹³ s remainder. Stretching
    would pass max_step, so the last full step halves the rest: two steps of 0.005, λ(t_end)
    within 1.3e-9. Mutant (stretch off): a 10⁻¹³ s last step and λ off by 4.9e-3 (rounding
    / h). (A rounding sliver of 1.8e-15 s, from upstream's clipping with a sparse
    Jacobian, had put λ off by 2.9.)
    """
    t_end = 1.0 + 1e-13
    kw = dict(first_step=0.01, max_step=0.01, rtol=1e-3, jac=J_DAE2, **DAE2_KW)
    sol = _run(MassMatrixRadau, dae2_rhs, (0.0, t_end), [0.0, 1.0, 1.0], **kw)
    assert sol.success and sol.t[-1] == t_end
    assert np.min(np.diff(sol.t)) > 4e-3
    assert abs(sol.y[2, -1] - dae2_exact(t_end)[2]) < 1e-7
    monkeypatch.setattr(integrators, "LAST_STEP_STRETCH", 0.0)
    bad = _run(MassMatrixRadau, dae2_rhs, (0.0, t_end), [0.0, 1.0, 1.0], **kw)
    assert np.diff(bad.t)[-1] < 1e-12 and abs(bad.y[2, -1] - dae2_exact(t_end)[2]) > 1e-4


def test_index2_stretch_to_t_bound(monkeypatch):
    """Change 7e, stretch branch: a step that would stop 0.5 % short of t_bound ends there.

    y0' = y1, 0 = y0 − t (index 2; Radau is exact on it), first_step 1 on [0, 1.005]: one
    step of 1.005. Mutant (stretch off): a step of 1 and a second of 0.005.
    """

    def rhs(t, y):
        return np.array([y[1], y[0] - t])

    kw = dict(mass=[1.0, 0.0], index=[0, 2], first_step=1.0, rtol=1e-6, atol=1e-10)
    sol = _run(MassMatrixRadau, rhs, (0.0, 1.005), [0.0, 1.0], **kw)
    assert sol.success and list(sol.t) == [0.0, 1.005]
    monkeypatch.setattr(integrators, "LAST_STEP_STRETCH", 0.0)
    bad = _run(MassMatrixRadau, rhs, (0.0, 1.005), [0.0, 1.0], **kw)
    assert len(bad.t) == 3


def dae2n_rhs(t, u):
    """Nonlinear index 2: x1' = −x1 + λ e^{x2/4}, x2' = −x2 − λ, 0 = x1 − sin t."""
    x1, x2, lam = u
    return np.array([-x1 + lam * np.exp(0.25 * x2), -x2 - lam, x1 - np.sin(t)])


def dae2n_jac(t, u):
    """Exact Jacobian of dae2n_rhs."""
    _, x2, lam = u
    e = np.exp(0.25 * x2)
    return np.array([[-1.0, 0.25 * lam * e, e], [0.0, -1.0, -1.0], [1.0, 0.0, 0.0]])


def test_index2_newton_scaling_saves_jacobians():
    """Change 7b in the Newton norm too (HW VII.7 p. 540: it secures simplified Newton).

    Nonlinear index-2 DAE: x1 = sin t and the hidden constraint λ e^{x2/4} = cos t + sin t
    hold (measured 4.3e-10, 2.4e-7). Jacobians/LUs: 124/302 with the Newton scale ÷ h,
    372/756 without it (error-norm scaling kept): unscaled, Newton on λ fails ~3× as often.
    """
    sol = _run(
        MassMatrixRadau, dae2n_rhs, (0.0, 10.0), [0.0, 1.0, np.exp(-0.25)], mass=[1.0, 1.0, 0.0],
        index=[0, 0, 2], rtol=1e-8, atol=1e-10, jac=dae2n_jac,
    )  # fmt: skip
    assert sol.success
    t = np.linspace(0.0, 10.0, 1001)
    x1, x2, lam = sol.sol(t)
    assert np.max(np.abs(x1 - np.sin(t))) < 1e-8
    assert np.max(np.abs(lam * np.exp(0.25 * x2) - np.cos(t) - np.sin(t))) < 4e-6
    assert sol.njev < 200 and sol.nlu < 450, (sol.njev, sol.nlu)


@pytest.mark.parametrize("direction", [1, -1])
def test_index2_stretch_respects_max_step(direction):
    """The last-step stretch never goes past max_step.

    y0' = y1, 0 = y0 − t (index 2), on [0, ±1.005] with first_step = max_step = 1: a step
    to ±1 would leave a sliver and stretching would pass max_step, so it halves the rest
    (two steps of 0.5025); before the fix the stretch made one step of 1.005.
    """

    def rhs(t, y):
        return np.array([y[1], y[0] - t])

    t_end = direction * 1.005
    sol = _run(
        MassMatrixRadau, rhs, (0.0, t_end), [0.0, 1.0], mass=[1.0, 0.0],
        index=[0, 2], first_step=1.0, max_step=1.0, rtol=1e-6, atol=1e-10,
    )  # fmt: skip
    assert sol.success
    assert np.max(np.abs(np.diff(sol.t))) <= 1.0
    assert sol.t[-1] == t_end


# --- forward sensitivities ----------------------------------------------
# Closed forms of s = ∂y/∂p. Each run also checks the off-path identity: with a hook the
# steps, counts and y are bit-identical to the run without one (sensitivities stay out of
# step-size control).


def _sens_run(fun, t_span, y0, hook, **kw):
    """solve_ivp with and without the hook; asserts the runs are bit-identical."""
    plain = _run(MassMatrixRadau, fun, t_span, y0, **kw)
    sol = _run(MassMatrixRadau, fun, t_span, y0, sens=hook, **kw)
    assert sol.success and plain.success
    assert (sol.nfev, sol.njev, sol.nlu) == (plain.nfev, plain.njev, plain.nlu)
    np.testing.assert_array_equal(sol.t, plain.t)
    np.testing.assert_array_equal(sol.y, plain.y)
    assert hook.n_steps == sol.t.size - 1 and hook.n_fail == 0
    return sol


def _rel_err(S, exact):
    """max |S − exact| over time / max |exact| per column (column 1 where exact ≡ 0)."""
    scale = np.max(np.abs(exact), axis=-1)
    return np.max(np.abs(S - exact), axis=-1) / np.where(scale > 0, scale, 1.0)


@pytest.mark.parametrize("mass", [None, 0.5])
@pytest.mark.parametrize("direction", [1, -1])
def test_sens_linear_ode_closed_form(mass, direction):
    """c·y' = −k·y, p = (k, y0): s_k = −(t/c)·y, s_y0 = e^{−kt/c} (≤ 1e-8 rel at rtol 1e-10).

    Measured 8.6e-11 and 8.1e-12 (c = 0.5, forward).
    """
    k, y0 = 2.0, 1.5
    c = 1.0 if mass is None else mass
    t_end = direction * 3.0
    hook = SensitivityHook([[0.0, 1.0]], fp=lambda t, y: np.array([[-y[0], 0.0]]))
    kw = dict(mass=None if mass is None else [mass], rtol=1e-10, atol=1e-14)
    _sens_run(lambda t, y: -k * y, (0.0, t_end), [y0], hook, jac=lambda t, y: [[-k]], **kw)
    t = np.linspace(0.0, t_end, 301)
    y = y0 * np.exp(-k * t / c)
    exact = np.array([[-(t / c) * y, y / y0]])
    assert np.all(_rel_err(hook.dense_output()(t), exact) < 1e-8)
    np.testing.assert_allclose(hook.s, exact[:, :, -1], rtol=1e-8)


@pytest.mark.parametrize("jac", ["dense", "sparse"])
def test_sens_nonlinear_ode_stage_jacobians(jac):
    """y' = −p·y², y(0) = 1: y = 1/(1 + pt), s = −t/(1 + pt)²; J varies inside a step."""
    p = 3.0
    jacs = {
        "dense": lambda t, y: [[-2 * p * y[0]]],
        "sparse": lambda t, y: csc_matrix([[-2 * p * y[0]]]),
    }
    hook = SensitivityHook([[0.0]], fp=lambda t, y: np.array([[-(y[0] ** 2)]]))
    _sens_run(lambda t, y: -p * y**2, (0.0, 5.0), [1.0], hook, jac=jacs[jac], rtol=1e-10,
              atol=1e-14)  # fmt: skip
    t = np.linspace(0.0, 5.0, 501)
    exact = np.array([[-t / (1 + p * t) ** 2]])
    assert np.all(_rel_err(hook.dense_output()(t), exact) < 1e-8)  # 6.7e-11 measured
    assert hook.n_iter / hook.n_steps < 4


@pytest.mark.parametrize("jac", ["dense", "sparse"])
def test_sens_index1_dae_closed_form(jac):
    """y1' = −k·y1 + y2, 0 = y2 − a·y1, p = (a, k): y1 = e^{(a−k)t}, y2 = a·y1.

    s_a = (t·y1, y1 + a·t·y1), s_k = (−t·y1, −a·t·y1); consistent s0 (g_y·s + g_p = 0).
    """
    a, k = 0.5, 1.5
    J = np.array([[-k, 1.0], [-a, 1.0]])
    hook = SensitivityHook(
        [[0.0, 0.0], [1.0, 0.0]], fp=lambda t, u: np.array([[0.0, -u[0]], [-u[0], 0.0]])
    )
    _sens_run(
        lambda t, u: J @ u, (0.0, 5.0), [1.0, a], hook, mass=[1.0, 0.0], index=[0, 1],
        jac=(lambda t, u: J) if jac == "dense" else (lambda t, u: csc_matrix(J)),
        rtol=1e-10, atol=1e-14,
    )  # fmt: skip
    t = np.linspace(0.0, 5.0, 501)
    y1 = np.exp((a - k) * t)
    exact = np.array([[t * y1, -t * y1], [y1 + a * t * y1, -a * t * y1]])
    assert np.all(_rel_err(hook.dense_output()(t), exact) < 1e-8)  # 9.3e-11 measured


def _decay_forced(t, A, B, u0):
    """Solution of u' = −u − (A cos t + B sin t), u(0) = u0."""
    c1, c2 = (B - A) / 2, -(A + B) / 2
    return c1 * np.cos(t) + c2 * np.sin(t) + (u0 - c1) * np.exp(-t)


@pytest.mark.parametrize("s_lam0", [0.0, 1.0])
def test_sens_index2_dae_closed_form(s_lam0):
    """x1' = −k·x1 + λ, x2' = −x2 − λ, 0 = x1 − a·sin t (index 2), p = (a, k).

    x1 = a·sin t, λ = a(cos t + k sin t), x2 from x2' = −x2 − λ. s_a = (sin t, ·, cos t +
    k sin t), s_k = (0, ·, a sin t); s_λ(0) = 1 is consistent, 0 is not and is absorbed in
    the first step like an inconsistent multiplier. rtol 1e-11: λ's s is one order of h
    behind, like λ (measured 1.8e-9; x rows ≤ 2e-12).
    """
    a, k = 1.3, 0.7
    J = np.array([[-k, 0.0, 1.0], [0.0, -1.0, -1.0], [1.0, 0.0, 0.0]])
    hook = SensitivityHook(
        [[0.0, 0.0], [0.0, 0.0], [s_lam0, 0.0]],
        fp=lambda t, u: np.array([[0.0, -u[0]], [0.0, 0.0], [-np.sin(t), 0.0]]),
    )
    rhs = lambda t, u: J @ u - np.array([0.0, 0.0, a * np.sin(t)])  # noqa: E731
    _sens_run(rhs, (0.0, 10.0), [0.0, 1.0, a], hook, jac=J, mass=[1.0, 1.0, 0.0],
              index=[0, 0, 2], rtol=1e-11, atol=1e-12)  # fmt: skip
    t = np.linspace(0.1, 10.0, 1001)
    exact = np.array(
        [
            [np.sin(t), 0 * t],
            [_decay_forced(t, 1.0, k, 0.0), _decay_forced(t, 0.0, a, 0.0)],
            [np.cos(t) + k * np.sin(t), a * np.sin(t)],
        ]
    )
    err = _rel_err(hook.dense_output()(t), exact)
    assert np.all(err < 1e-8), err


def test_sens_off_path_equals_upstream_with_and_without_hook():
    """M = I, scalar rtol: the run with a hook still equals upstream Radau step for step."""
    up = _run(Radau, diffusion_reaction, (0.0, 1.0), np.zeros(N_DIFF), rtol=1e-6,
              jac=diffusion_jac)  # fmt: skip
    hook = SensitivityHook(np.zeros((N_DIFF, 1)), fp=lambda t, y: -(y**3)[:, None])
    ours = _run(MassMatrixRadau, diffusion_reaction, (0.0, 1.0), np.zeros(N_DIFF), rtol=1e-6,
                jac=diffusion_jac, sens=hook)  # fmt: skip
    _assert_same_run(up, ours)
    assert hook.n_steps == ours.t.size - 1


def test_sens_hook_jac_with_numerical_solver_jacobian():
    """A solver on finite differences takes the hook's own analytic stage Jacobian."""
    p = 3.0
    fp = lambda t, y: np.array([[-(y[0] ** 2)]])  # noqa: E731
    with pytest.raises(ValueError, match="analytic stage Jacobian"):
        _run(MassMatrixRadau, lambda t, y: -p * y**2, (0.0, 1.0), [1.0],
             sens=SensitivityHook([[0.0]], fp))  # fmt: skip
    hook = SensitivityHook([[0.0]], fp, jac=lambda t, y: [[-2 * p * y[0]]])
    _sens_run(lambda t, y: -p * y**2, (0.0, 5.0), [1.0], hook, rtol=1e-10, atol=1e-14)
    t = np.linspace(0.0, 5.0, 101)
    exact = np.array([[-t / (1 + p * t) ** 2]])
    assert np.all(_rel_err(hook.dense_output()(t), exact) < 1e-8)


def test_sens_stage_jacobian_calls_do_not_count():
    """The stage Jacobians (3 a step) go to the hook's counters, not the solver's njev."""
    calls = [0]

    def jac(t, y):
        calls[0] += 1
        return [[-2.0]]

    hook = SensitivityHook([[0.0]], fp=lambda t, y: np.array([[-y[0]]]))
    sol = _sens_run(lambda t, y: -2.0 * y, (0.0, 1.0), [1.0], hook, jac=jac, rtol=1e-8)
    assert hook.n_jac == hook.n_fp == 3 * hook.n_steps
    assert calls[0] == 2 * sol.njev + hook.n_jac  # both runs' solver calls plus the stages


def test_sens_hook_carries_s_across_runs():
    """One hook over two legs: the second run starts from the first's final s."""
    k = 2.0
    fun, jac = (lambda t, y: -k * y), (lambda t, y: [[-k]])
    hook = SensitivityHook([[0.0]], fp=lambda t, y: np.array([[-y[0]]]))
    first = _run(MassMatrixRadau, fun, (0.0, 1.0), [1.0], jac=jac, rtol=1e-10, atol=1e-14,
                 sens=hook)  # fmt: skip
    steps = hook.n_steps
    _run(MassMatrixRadau, fun, (1.0, 2.0), first.y[:, -1], jac=jac, rtol=1e-10, atol=1e-14,
         sens=hook)  # fmt: skip
    assert hook.n_steps > steps and hook.ts[0] == 1.0  # a new record per run
    t = np.linspace(1.0, 2.0, 51)
    exact = np.array([[-t * np.exp(-k * t)]])
    assert np.all(_rel_err(hook.dense_output()(t), exact) < 1e-8)


def test_sens_solver_dense_output_and_step_end():
    """Stepping by hand: the solver's dense s matches the hook's and ends on hook.s."""
    hook = SensitivityHook([[0.0]], fp=lambda t, y: np.array([[-(y[0] ** 2)]]))
    solver = MassMatrixRadau(lambda t, y: -3.0 * y**2, 0.0, [1.0], 2.0,
                             jac=lambda t, y: [[-6.0 * y[0]]], rtol=1e-8, sens=hook)  # fmt: skip
    with pytest.raises(RuntimeError, match="no sensitivity step"):
        solver.sens_dense_output()
    for _ in range(5):
        solver.step()
    dense = solver.sens_dense_output()
    np.testing.assert_allclose(dense(solver.t), hook.s, rtol=1e-12, atol=0)
    tq = np.linspace(solver.t_old, solver.t, 7)
    np.testing.assert_allclose(dense(tq), hook.dense_output()(tq), rtol=1e-12, atol=1e-300)
    assert dense(tq).shape == (1, 1, 7) and dense(solver.t).shape == (1, 1)


def test_sens_iteration_failure_is_counted_not_raised(monkeypatch):
    """A linear iteration that cannot converge counts a failure; the steps are untouched."""
    monkeypatch.setattr(integrators, "SENS_MAXITER", 1)
    hook = SensitivityHook([[0.0]], fp=lambda t, y: np.array([[-(y[0] ** 2)]]))
    _run_kw = dict(jac=lambda t, y: [[-6.0 * y[0]]], rtol=1e-8)
    plain = _run(MassMatrixRadau, lambda t, y: -3.0 * y**2, (0.0, 5.0), [1.0], **_run_kw)
    sol = _run(MassMatrixRadau, lambda t, y: -3.0 * y**2, (0.0, 5.0), [1.0], sens=hook,
               **_run_kw)  # fmt: skip
    np.testing.assert_array_equal(sol.t, plain.t)
    # one iteration with the solver's LU, one with the private retry pair: both stop
    assert hook.n_fail == hook.n_retry == hook.n_steps and hook.n_iter == 2 * hook.n_steps


def test_sens_stale_stiff_lu_is_not_false_convergence():
    """A stale, far stiffer LU (small increments, large residual) is retried, not accepted.

    y′ = a(t)·y + p, a = −10¹²·e^{−t/10⁻⁸}, y(0) = 0, p = 0: y ≡ 0, so Newton converges at
    once and the first step of 0.1 runs on J(0) = −10¹². s′ = a·s + 1 gives
    s ≈ t once the 10⁻⁸ s transient is over. A corrector that stops after one increment
    of 10⁻¹² would give s(0.1) = 10⁻¹² instead of 0.1.
    """
    a = lambda t: -1e12 * np.exp(-t / 1e-8)  # noqa: E731
    hook = SensitivityHook([[0.0]], fp=lambda t, y: np.array([[1.0]]))
    _sens_run(lambda t, y: a(t) * y, (0.0, 0.3), [0.0], hook, jac=lambda t, y: [[a(t)]],
              first_step=0.1, max_step=0.1, rtol=1e-8)  # fmt: skip
    assert hook.n_retry >= 1 and hook.n_fail == 0  # the first step (J(0) is stale)
    np.testing.assert_allclose(hook.dense_output()(np.array([0.1, 0.2, 0.3]))[0, 0],
                               [0.1, 0.2, 0.3], rtol=1e-6)  # fmt: skip


def test_sens_underflowing_increment_is_not_convergence():
    """An increment whose norm underflows to 0 under a stiff LU still needs a small residual.

    As the test above with a = −10¹⁷⁰·e^{−t/10⁻⁸}: the first increment's norm is 0 by
    underflow; a corrector that trusts that norm
    gives s(0.1) = 5·10⁻¹⁷⁰ with no failure.
    """
    a = lambda t: -1e170 * np.exp(-t / 1e-8)  # noqa: E731
    hook = SensitivityHook([[0.0]], fp=lambda t, y: np.array([[1.0]]))
    _sens_run(lambda t, y: a(t) * y, (0.0, 0.1), [0.0], hook, jac=lambda t, y: [[a(t)]],
              first_step=0.1, rtol=1e-8)  # fmt: skip
    assert hook.n_retry == 1
    assert hook.s[0, 0] == pytest.approx(0.1, rel=1e-6)


@pytest.mark.parametrize("kind", ["dense", "sparse"])
def test_sens_singular_private_lu_counts_a_failure(kind):
    """A singular retry pair (μ/h·M = J at the step end) is a counted failure, not a crash.

    a(t) = −10¹²·e^{−t/10⁻⁸} + (μ_real/h)·t/h: the solver's stale LU stalls, and the private
    pair from J(t + h) = μ_real/h is exactly singular (splu would raise and stop the
    state run).
    """
    h = 0.1
    a = lambda t: -1e12 * np.exp(-t / 1e-8) + integrators.MU_REAL / h * t / h  # noqa: E731
    jac = (lambda t, y: [[a(t)]]) if kind == "dense" else (lambda t, y: csc_matrix([[a(t)]]))
    kw = dict(jac=jac, first_step=h, rtol=1e-8)
    plain = _run(MassMatrixRadau, lambda t, y: a(t) * y, (0.0, h), [0.0], **kw)
    hook = SensitivityHook([[0.0]], fp=lambda t, y: np.array([[1.0]]))
    sol = _run(MassMatrixRadau, lambda t, y: a(t) * y, (0.0, h), [0.0], sens=hook, **kw)
    np.testing.assert_array_equal(sol.t, plain.t)
    assert hook.n_retry == hook.n_fail == 1 and hook.n_steps == 1


def test_sens_singular_complex_retry_lu_counts_a_failure():
    """A singular complex retry factor (dense) gives NaN: a counted failure, no crash.

    J(t) = −10¹²·e^{−t/10⁻⁸}·I + t·J₁ with J₁'s eigenvalues μ_complex and its conjugate, h = 1:
    μ_complex·I − J(1) is singular. If Python's max() hides the
    NaN, the next lu_solve raises "array must not contain infs or NaNs".
    """
    mu = integrators.MU_COMPLEX
    J1 = np.array([[mu.real, -mu.imag], [mu.imag, mu.real]])
    J = lambda t: -1e12 * np.exp(-t / 1e-8) * np.eye(2) + t * J1  # noqa: E731
    kw = dict(jac=lambda t, y: J(t), first_step=1.0, rtol=1e-8)
    plain = _run(MassMatrixRadau, lambda t, y: J(t) @ y, (0.0, 1.0), [0.0, 0.0], **kw)
    hook = SensitivityHook(np.zeros((2, 1)), fp=lambda t, y: np.ones((2, 1)))
    sol = _run(MassMatrixRadau, lambda t, y: J(t) @ y, (0.0, 1.0), [0.0, 0.0], sens=hook, **kw)
    np.testing.assert_array_equal(sol.t, plain.t)
    assert hook.n_retry == hook.n_fail == 1


def test_sens_overflowing_rhs_counts_a_failure():
    """A finite fp whose transformed right-hand side overflows: counted failures, no crash.

    (With fp = 10³⁰⁸, lu_solve would raise and stop the state run.)
    """
    kw = dict(jac=[[-1.0]], first_step=1.0, rtol=1e-6)
    plain = _run(MassMatrixRadau, lambda t, y: -y, (0.0, 1.0), [0.0], **kw)
    hook = SensitivityHook([[0.0]], fp=lambda t, y: np.array([[1e308]]))
    sol = _run(MassMatrixRadau, lambda t, y: -y, (0.0, 1.0), [0.0], sens=hook, **kw)
    np.testing.assert_array_equal(sol.t, plain.t)
    assert hook.n_fail == hook.n_steps >= 1


def test_sens_buffer_reusing_callbacks():
    """Callbacks that refill one buffer: the y-run stays bit-identical, stages are copied.

    A Jacobian buffer that the solver keeps as J must not be
    overwritten by the stage calls; an fp buffer must not make the three stages equal.
    """
    buf = np.zeros((1, 1))

    def jac(t, y):
        buf[0, 0] = -6.0 * y[0]
        return buf

    hook = SensitivityHook([[0.0]], fp=lambda t, y: np.array([[-(y[0] ** 2)]]))
    _sens_run(lambda t, y: -3.0 * y**2, (0.0, 5.0), [1.0], hook, jac=jac, rtol=1e-8)
    t = np.linspace(0.0, 5.0, 101)
    exact = np.array([[-t / (1 + 3.0 * t) ** 2]])
    assert np.all(_rel_err(hook.dense_output()(t), exact) < 1e-6)

    fbuf = np.zeros((1, 1))

    def fp(t, y):
        fbuf[0, 0] = t  # s′ = t: s = t²/2
        return fbuf

    hook = SensitivityHook([[0.0]], fp=fp)
    _sens_run(lambda t, y: 0 * y, (0.0, 0.1), [0.0], hook, jac=[[0.0]], first_step=0.1)
    assert hook.s[0, 0] == pytest.approx(0.005, rel=1e-12)  # 0.01 with the last stage's fp


def test_sens_clipped_last_step_reuses_lu_of_another_h():
    """The last step clipped to t_bound runs on an LU built for the previous h: still exact.

    y′ = −k·y, steps of 0.1 to 0.29 (the last is 0.09 on the 0.1 pair, upstream's reuse);
    the iteration's fixed point does not depend on the LU.
    """
    k = 1.0
    hook = SensitivityHook([[0.0]], fp=lambda t, y: np.array([[-y[0]]]))
    _sens_run(lambda t, y: -k * y, (0.0, 0.29), [1.0], hook, jac=[[-k]], first_step=0.1,
              max_step=0.1, rtol=1e-3)  # fmt: skip
    np.testing.assert_allclose(hook.ts, [0.0, 0.1, 0.2, 0.29])
    np.testing.assert_allclose(hook.s[0, 0], -0.29 * np.exp(-0.29), rtol=1e-7)  # 6.8e-9 measured


@pytest.mark.parametrize(
    "kwargs, err, match",
    [
        (dict(s0=[1.0, 2.0]), ValueError, "shape \\(n, p\\)"),
        (dict(s0=np.zeros((2, 0))), ValueError, "p >= 1"),
        (dict(s0=[[np.nan], [0.0]]), ValueError, "finite"),
        (dict(fp="no"), TypeError, "callables"),
        (dict(jac=1.0), TypeError, "callables"),
    ],
)
def test_sens_hook_validation(kwargs, err, match):
    """SensitivityHook refuses a malformed s0, fp or jac."""
    args = dict(s0=np.zeros((2, 1)), fp=lambda t, y: np.zeros((2, 1)))
    args.update(kwargs)
    with pytest.raises(err, match=match):
        SensitivityHook(**args)


def test_sens_solver_validation():
    """The solver refuses a non-hook, a hook of the wrong n, and an fp of the wrong shape."""
    fun, jac = (lambda t, y: -y), (lambda t, y: -np.eye(2))
    with pytest.raises(TypeError, match="SensitivityHook"):
        MassMatrixRadau(fun, 0.0, [1.0, 1.0], 1.0, jac=jac, sens={"s0": 0})
    with pytest.raises(ValueError, match="shape \\(2, p\\)"):
        MassMatrixRadau(fun, 0.0, [1.0, 1.0], 1.0, jac=jac,
                        sens=SensitivityHook(np.zeros((3, 1)), lambda t, y: 0))  # fmt: skip
    solver = MassMatrixRadau(fun, 0.0, [1.0, 1.0], 1.0, jac=jac,
                             sens=SensitivityHook(np.zeros((2, 1)),
                                                  lambda t, y: np.zeros((2, 2))))  # fmt: skip
    with pytest.raises(ValueError, match="`fp` must return shape"):
        solver.step()
    with pytest.raises(ValueError, match="stage Jacobian must be finite with shape"):
        MassMatrixRadau(fun, 0.0, [1.0, 1.0], 1.0, jac=jac,
                        sens=SensitivityHook(np.zeros((2, 1)), lambda t, y: np.zeros((2, 1)),
                                             jac=lambda t, y: -np.ones(2))).step()  # fmt: skip
    # a non-finite stage Jacobian raises (a broken callback), with the solver's J restored
    J_solver = np.array([[-1.0, 0.0], [0.0, -1.0]])
    bad = SensitivityHook(np.zeros((2, 1)), lambda t, y: np.zeros((2, 1)),
                          jac=lambda t, y: np.full((2, 2), np.nan))  # fmt: skip
    solver = MassMatrixRadau(fun, 0.0, [1.0, 1.0], 1.0, jac=lambda t, y: J_solver, sens=bad)
    J_before = solver.J
    with pytest.raises(ValueError, match="stage Jacobian must be finite"):
        solver.step()
    assert solver.J is not J_before and np.array_equal(solver.J, J_before)
    hook = SensitivityHook(np.zeros((2, 1)), lambda t, y: np.zeros((2, 1)))
    hook.s = np.array([[np.nan], [0.0]])  # a caller's reset between runs is checked too
    with pytest.raises(ValueError, match="must be finite with shape \\(2, p\\)"):
        MassMatrixRadau(fun, 0.0, [1.0, 1.0], 1.0, jac=jac, sens=hook)
    with pytest.raises(RuntimeError, match="record=False"):
        SensitivityHook(np.zeros((2, 1)), lambda t, y: 0, record=False).dense_output()


# The current's sensitivities at rtol 1e-8 against central differences of whole runs at
# rtol 1e-11 (δ = 1e-5), ≤ 1e-4 of each column's maximum (the sensitivities stay out of
# step-size control). One test per (case, key) so the reference runs spread over the
# workers. Measured: bv 1.5e-6, 3.9e-6, 1.5e-5, 9.1e-7;
# nernst 1.4e-6, 9.5e-7; layer_ru 5.9e-7, 3.7e-5, 6.5e-5, 4.7e-6; layer_ru_stair 5.0e-8,
# 5.8e-8, 2.6e-7, 5.1e-9. A reference at rtol 1e-10 is too noisy (layer_ru 1.5e-4).
SENS_PROTO_KEYS = [(c, k) for c, (mk, _) in sm.CASES.items() for k in mk().keys]


@pytest.fixture(scope="module")
def _sens_proto_runs():
    """Per case: the sensitivity run at rtol 1e-8 and the plain run's counts."""
    cache = {}

    def get(case):
        if case not in cache:
            make, p = sm.CASES[case]
            model = make()
            t_out = sm.output_times(model)
            i_sens, di, counts = sm.simulate(model, p, t_out, 1e-8, sens=True)
            i_plain, _, plain = sm.simulate(make(), p, t_out, 1e-8)
            np.testing.assert_array_equal(i_sens, i_plain)  # the same run, bit for bit
            cache[case] = (di, counts, plain)
        return cache[case]

    return get


@pytest.mark.slow
@pytest.mark.parametrize("case, key", SENS_PROTO_KEYS)
def test_sens_reproduces_prototype_cases(case, key, _sens_proto_runs):
    """sens_proto's cases reproduced through SensitivityHook: ≤ 1e-4 of the column max."""
    di, counts, plain = _sens_proto_runs(case)
    make, p = sm.CASES[case]
    model = make()
    t_out = sm.output_times(model)
    r = model.keys.index(key)
    d = 1e-5 if key == "E0" else 1e-5 * max(1.0, abs(p[key]))
    pp, pm = dict(p), dict(p)
    pp[key] += d
    pm[key] -= d
    ref = sm.simulate(model, pp, t_out, 1e-11)[0] - sm.simulate(model, pm, t_out, 1e-11)[0]
    ref /= 2 * d
    err = np.max(np.abs(di[r] - ref)) / np.max(np.abs(ref))
    assert err < 1e-4, err
    assert counts["n_fail"] == 0 and counts["n_retry"] == 0
    same = ("nfev", "njev", "nlu", "steps")
    assert [counts[c] for c in same] == [plain[c] for c in same]  # sensitivities on: same steps
