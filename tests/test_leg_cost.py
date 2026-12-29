"""Leg cost in pure NumPy, without changing a bit of the run.

Checked here: the vendored Radau's iteration matrix μ/h·M − J, filled on a fixed CSC
pattern, equals scipy.sparse's ``mu_h * I - J`` entry for entry
and pattern for pattern (real and complex μ, M = I, a diagonal M, a singular M, explicit
zeros, an entry that cancels, a pattern that changes, a non-canonical J); an LU taken from
the refilled matrix is not disturbed by the next fill; a sparse run does no scipy.sparse
arithmetic in its steps (the saving itself); the rounding-floor rule's residual check reads the
residual as it was before an overwriting solve; and the core skips the volume chemistry when the
network has no volume reaction, still calling it when there is one.
"""

import numpy as np
import pytest
from scipy.integrate import Radau, solve_ivp
from scipy.sparse import csc_array, csc_matrix, diags, random

from echemlab import engine, integrators, network, solution
from echemlab.integrators import MU_COMPLEX, MU_REAL, MassMatrixRadau
from echemlab.params import Chemistry, Electrode, Numerics, Waveform

N = 30


def _rhs(t, y):
    """A linear test problem whose Jacobian is the matrix given to the solver."""
    return -y


def _solver(J, mass=None, index=None):
    """A MassMatrixRadau on y' = -y with J as its (constant) Jacobian, for its helpers."""
    return MassMatrixRadau(_rhs, 0.0, np.ones(J.shape[0]), 1.0, jac=J, mass=mass, index=index)


def _assert_same_matrix(got, want):
    """Same class, pattern and bits as scipy.sparse's result."""
    assert type(got) is type(want)
    assert got.format == want.format == "csc"
    np.testing.assert_array_equal(got.indptr, want.indptr)
    np.testing.assert_array_equal(got.indices, want.indices)
    assert got.data.dtype == want.data.dtype
    # bits, signs of zero included
    np.testing.assert_array_equal(got.data.view(np.uint8), want.data.view(np.uint8))


def _random_jac(seed, kind=csc_matrix, density=0.15):
    """A canonical random sparse J with a full diagonal and explicit zeros off it."""
    rng = np.random.default_rng(seed)
    J = random(N, N, density=density, format="csc", random_state=rng) * 10.0
    J = J + diags(rng.normal(size=N), format="csc")
    J = csc_matrix(J)
    J.data[::7] = 0.0  # explicit zeros stay in J's pattern (scipy drops them from μ/h·M − J)
    J.data[3::11] *= -1.0
    assert J.has_canonical_format
    return kind(J)


MASSES = {
    "identity": (None, None),
    "diagonal": (np.linspace(0.5, 2.0, N), None),
    "singular": (np.where(np.arange(N) % 5 == 0, 0.0, 1.0), np.where(np.arange(N) % 5 == 0, 1, 0)),
}


@pytest.mark.parametrize("mass", sorted(MASSES))
@pytest.mark.parametrize("kind", [csc_matrix, csc_array])
@pytest.mark.parametrize("mu", [MU_REAL, MU_COMPLEX])
def test_iteration_matrix_equals_scipy_sparse_arithmetic(mass, kind, mu):
    """Every fill equals ``mu/h * I - J`` bit for bit, over several h and Jacobians."""
    m, index = MASSES[mass]
    J0 = _random_jac(0, kind)
    s = _solver(J0, mass=m, index=index)
    for k, h in enumerate([1e-3, 0.37, 2.5e-9, 1e4]):
        J = _random_jac(0, kind)  # same pattern, new values
        J.data[:] = J.data * (1.0 + 0.1 * k)
        _assert_same_matrix(s._iteration_matrix(mu / h, J), mu / h * s.I - J)


def test_iteration_matrix_drops_an_entry_that_cancels():
    """An entry with μ/h·m = J_ii exactly comes out 0 and is dropped, as scipy drops it."""
    J = _random_jac(1)
    s = _solver(J)
    h = 0.5
    J.data[J.indptr[4] : J.indptr[5]][J.indices[J.indptr[4] : J.indptr[5]] == 4] = MU_REAL / h
    want = MU_REAL / h * s.I - J
    got = s._iteration_matrix(MU_REAL / h, J)
    assert want.nnz < s._pattern[2].size  # the union pattern has the entry, scipy drops it
    _assert_same_matrix(got, want)
    # the next fill, without a cancellation, is back on the full pattern
    _assert_same_matrix(s._iteration_matrix(MU_REAL / 0.25, J), MU_REAL / 0.25 * s.I - J)


def test_iteration_matrix_follows_a_pattern_change():
    """A J of another pattern rebuilds the union pattern; the result is still scipy's."""
    J1, J2 = _random_jac(2), _random_jac(3)
    s = _solver(J1)
    _assert_same_matrix(s._iteration_matrix(MU_REAL, J1), MU_REAL * s.I - J1)
    _assert_same_matrix(s._iteration_matrix(MU_COMPLEX, J2), MU_COMPLEX * s.I - J2)
    _assert_same_matrix(s._iteration_matrix(MU_REAL, J1), MU_REAL * s.I - J1)


def test_iteration_matrix_non_canonical_jacobian_takes_scipy_arithmetic():
    """Unsorted indices in J: scipy's own arithmetic, unchanged."""
    J = _random_jac(4)
    s = _solver(J)
    col = slice(J.indptr[2], J.indptr[3])
    assert J.indptr[3] - J.indptr[2] >= 2
    rev = csc_matrix((J.data.copy(), J.indices.copy(), J.indptr.copy()), shape=J.shape)
    rev.indices[col] = rev.indices[col][::-1]
    rev.data[col] = rev.data[col][::-1]
    rev.has_sorted_indices = False
    assert not rev.has_canonical_format
    _assert_same_matrix(s._iteration_matrix(MU_REAL, rev), MU_REAL * s.I - rev)
    assert s._pattern is None  # the fixed pattern was not built from it


def test_refilled_matrix_leaves_an_earlier_lu_intact():
    """splu copies the matrix: the next fill of the same storage cannot move its factors."""
    J = _random_jac(5)
    J.data[J.data == 0.0] = 1.0  # no exact 0 in the result: the refilled storage is used
    s = _solver(J)
    A1 = s._iteration_matrix(MU_REAL / 0.1, J)
    lu1 = s.lu(A1)
    dense1 = A1.toarray()
    A2 = s._iteration_matrix(MU_REAL / 7.0, J)
    assert A2 is A1  # the one real matrix, refilled
    b = np.arange(1.0, N + 1)
    np.testing.assert_allclose(dense1 @ lu1.solve(b), b, rtol=1e-12)


def _diffusion(t, y):
    """Stiff 1-D diffusion with a cubic sink and a sinusoidal boundary."""
    lap = np.empty_like(y)
    lap[1:-1] = y[:-2] - 2 * y[1:-1] + y[2:]
    lap[0] = np.sin(5 * t) - 2 * y[0] + y[1]
    lap[-1] = y[-2] - y[-1]
    return 400.0 * lap - y**3


def _diffusion_jac(t, y):
    """Exact sparse Jacobian of _diffusion."""
    main = -800.0 * np.ones(y.size) - 3 * y**2
    main[-1] = -400.0 - 3 * y[-1] ** 2
    off = 400.0 * np.ones(y.size - 1)
    return diags([off, main, off], [-1, 0, 1], format="csc")


@pytest.mark.parametrize("mass", [None, "ones"])
def test_sparse_steps_do_no_scipy_sparse_arithmetic(monkeypatch, mass):
    """The iteration matrices of a sparse run are filled, not computed by scipy.sparse
    (the saving: otherwise each LU costs a scalar product and a subtraction of sparse
    matrices), and the run is still upstream Radau's step for step."""
    y0 = np.zeros(40)
    kw = dict(rtol=1e-7, atol=1e-10, jac=_diffusion_jac, dense_output=True)
    up = solve_ivp(_diffusion, (0.0, 2.0), y0, method=Radau, **kw)
    extra = {} if mass is None else {"mass": np.ones(40)}

    def refuse(*a, **k):
        raise AssertionError("scipy.sparse arithmetic in a step")

    for cls in (csc_matrix, csc_array):
        monkeypatch.setattr(cls, "__rmul__", refuse)
        monkeypatch.setattr(cls, "__sub__", refuse)
    ours = solve_ivp(_diffusion, (0.0, 2.0), y0, method=MassMatrixRadau, **kw, **extra)
    monkeypatch.undo()
    assert len(up.t) > 20 and ours.success
    assert (up.nfev, up.njev, up.nlu) == (ours.nfev, ours.njev, ours.nlu)
    np.testing.assert_array_equal(ours.t, up.t)
    np.testing.assert_array_equal(ours.y, up.y)


def test_floor_residual_is_read_before_an_overwriting_solve():
    """Change 6's residual check, now computed only at the floor, still reads the residual
    as it was before solve_lu (the dense solve overwrites its argument): a tiny increment
    under a far stiffer matrix with a large residual is not converged."""
    n = 3
    y = np.zeros(n)
    big = np.full(n, 1e3)  # a large residual: f = 1e3 everywhere

    def overwriting(LU, b):
        # an increment at the floor, and the argument overwritten with zeros (a residual
        # read after this call would be 0 and pass)
        out = np.full_like(b, 1e-300)
        b[...] = 0.0
        return out

    converged, n_iter, _, _, floor = integrators.solve_collocation_system(
        lambda t, yy: big, 0.0, y, 0.1, np.zeros((3, n)), np.ones(n), 1e-3, None, None,
        overwriting,
    )  # fmt: skip
    assert not converged and not floor and n_iter == 1


EL = Electrode(area_mm2=1.0)
NATIVE = Numerics(engine="native")
CV = Waveform("CV", 0.5, -0.6, 0.1)


def _count_volume_source(monkeypatch):
    """Count Compiled.volume_source calls (a spy that calls through)."""
    calls = [0]
    real = network.Compiled.volume_source

    def spy(self, c):
        calls[0] += 1
        return real(self, c)

    monkeypatch.setattr(network.Compiled, "volume_source", spy)
    return calls


def test_no_volume_reaction_skips_the_chemistry_call(monkeypatch):
    """An E mechanism has no volume reaction: its RHS no longer calls volume_source (~6 %
    of an SWV's wall otherwise; it adds +0 in its place, the bits of the empty source)."""
    spec = engine.as_spec(Chemistry(D_ox_cm2_s=1e-5, D_red_cm2_s=1e-5))
    calls = _count_volume_source(monkeypatch)
    sim = solution.simulate(spec, EL, CV, numerics=NATIVE)
    assert sim.metadata["integrator"]["nfev"] > 100
    assert calls[0] <= 2  # only the outputs' flux reading, never the RHS


def test_volume_reaction_still_calls_the_chemistry(monkeypatch):
    """An EC mechanism keeps its volume source in every RHS."""
    spec = engine.as_spec(Chemistry(D_ox_cm2_s=1e-5, D_red_cm2_s=1e-5, mechanism="EC",
                                    k_chem_s=1.0))  # fmt: skip
    calls = _count_volume_source(monkeypatch)
    sim = solution.simulate(spec, EL, CV, numerics=NATIVE)
    assert calls[0] >= sim.metadata["integrator"]["nfev"]


def test_iteration_matrix_does_not_trust_a_stale_canonical_flag():
    """Indices edited after scipy cached has_canonical_format (a duplicate
    now) take scipy's arithmetic, which sums the duplicate (the fill lost it)."""
    J = csc_matrix(([1.0, 2.0, 3.0], ([0, 1, 1], [0, 0, 1])), shape=(2, 2))
    s = _solver(J)
    assert J.has_canonical_format  # cached True
    J.indices[1] = 0  # a duplicate (0, 0); the cached flag stays True
    assert J.has_canonical_format
    want = MU_REAL * s.I - J
    got = s._iteration_matrix(MU_REAL, J)
    np.testing.assert_array_equal(got.toarray(), want.toarray())
    assert got.toarray()[0, 0] == MU_REAL - 3.0


def test_iteration_matrix_keeps_scipy_index_dtype():
    """int64 index arrays in J give an int64 result, as scipy gives, also
    when they replace int32 ones of the same values after a pattern was cached (and back).
    csc_array only: a csc_matrix's constructor may downcast by reading unused buffer
    slots, so its dtype is not a stable oracle."""
    J = _random_jac(6, csc_array)
    s = _solver(J)
    for wide in (False, True, False):
        dt = np.int64 if wide else np.int32
        J.indices, J.indptr = J.indices.astype(dt), J.indptr.astype(dt)
        for mu in (MU_REAL, MU_COMPLEX):
            got, want = s._iteration_matrix(mu, J), mu * s.I - J
            if wide:
                assert want.indices.dtype == np.int64
            assert got.indices.dtype == want.indices.dtype
            assert got.indptr.dtype == want.indptr.dtype
            _assert_same_matrix(got, want)
