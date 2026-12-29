"""Exact propagation of an affine leg, y' = A·y + b with A and b constant.

Purpose: a staircase holds the applied potential on each step, and a solution model at
R_u = 0 (diffusion, first-order chemistry, Butler–Volmer, Marcus or capped Nernst
kinetics) is then affine in its state on the whole step. Radau must resolve the transient
after every jump (35-90 steps per step at rtol 1e-8, ~12-21 ms), while the
affine leg has the closed form

    c(τ) = e^{τA} c0 + ∫₀^τ e^{sA} b ds,   q(τ) = q0 + ∫₀^τ (C·c + d).

The matrix exponential is evaluated on the
fixed Talbot contour by the trapezoid rule (Trefethen, Weideman & Schmelzer 2006, BIT 46,
653, "Talbot quadratures and rational approximations": z(θ) = N(0.5017 θ cot(0.6407 θ)
− 0.6122 + 0.2645 i θ), error ~3.89⁻ᴺ for a spectrum on the negative real axis), so one
banded complex solve of (z_k I − τA) per node gives all three at once. A real A pairs the
nodes in conjugates: N/2 solves. Diffusion with reversible kinetics satisfies detailed
balance, so its spectrum is real and ≤ 0; a spectrum off that axis (irreversible cycles)
is caught by evaluating with two N and comparing (`AffineLeg.check`), and the caller then
runs Radau. The matrix functions are those of the augmented system Y = (c, q, 1),
M = [[A, 0, b], [C, 0, d], [0, 0, 0]], e^{τM}: its zero eigenvalues lie on the axis
the rule approximates, so the integrals ride on the same solves without φ-functions
(whose 1/z tail the truncated contour does not integrate: 3e-3 errors in q, tried).

Inputs: A (sparse, the concentration block of the core's analytic Jacobian), b, the state
at the leg's start; rows of the charges q' = C·c + d ride along without entering A.
Outputs: the state and the charges at any time in the leg (`AffineLeg.__call__`), a
callable with the dense-output shape solution.py reads. `ReducedLeg` is the same
leg on a state whose index-2 multipliers were eliminated, read back with them inserted.
"""

from __future__ import annotations

import functools

import numpy as np
from scipy import sparse
from scipy.linalg import cholesky_banded
from scipy.linalg.lapack import zgbsv
from scipy.sparse import csgraph, linalg  # noqa: F401 (sparse.linalg)

TALBOT_N = 24  # nodes of every evaluation: 3.89^-24 ≈ 7e-15 (round-off ~1e-13 seen)
TALBOT_CHECK_N = 18  # nodes of the check at the leg's end: 3.89^-18 ≈ 2e-11
# Largest disagreement between the two evaluations, relative to the state's scale, that
# still reads the leg as propagated exactly: far above round-off (~1e-13 seen), far below
# rtol 1e-8 (the integrator it replaces)
CHECK_TOL = 1e-10
# States a leg keeps (its ends and the latest other times): the ChargeReader holds legs
CACHE_TIMES = 4
# Largest eigenvalue the guard admits, as τλ: well inside the contour (it crosses the
# real axis at 0.17·N ≈ 4), where the two-rule check still reads the rule's error
POSITIVE_TAU = 0.5
# Cycle condition of `real_spectrum` in ln(rate ratio): round-off of the rates' logs
SYMMETRY_TOL = 1e-9


@functools.cache
def talbot(n: int) -> tuple[np.ndarray, np.ndarray]:
    """(z_k, w_k) of the upper half of the N-point Talbot rule, f(τA)v ≈ 2 Re Σ w_k f(z_k)
    (z_k I − τA)⁻¹ v for real A and v (the lower half are their conjugates)."""
    theta = -np.pi + (np.arange(n) + 0.5) * 2 * np.pi / n
    theta = theta[theta > 0]
    a = 0.6407 * theta
    z = n * (0.5017 * theta / np.tan(a) - 0.6122 + 0.2645j * theta)
    dz = n * (0.5017 / np.tan(a) - 0.5017 * a / np.sin(a) ** 2 + 0.2645j)
    return z, dz / (1j * n)  # dθ = 2π/N and the 1/(2πi) of Cauchy's formula


def banded(A: sparse.spmatrix) -> tuple[tuple[int, int], np.ndarray]:
    """((l, u), ab) of A in LAPACK's banded storage, row u the main diagonal."""
    coo = sparse.coo_matrix(A)
    keep = coo.data != 0
    r, c, v = coo.row[keep], coo.col[keep], coo.data[keep]
    n = A.shape[0]
    lo = int(max(0, (r - c).max(initial=0)))
    up = int(max(0, (c - r).max(initial=0)))
    ab = np.zeros((lo + up + 1, n))
    np.add.at(ab, (up + r - c, c), v)
    return (lo, up), ab


class SpectrumGuard:
    """Whether A is, within each strongly connected block, diagonally similar to a
    symmetric matrix, so its spectrum is real (the Talbot rule's premise). A coupling
    between blocks (an irreversible step to a product nothing returns from, EC) leaves the
    matrix block-triangular: the spectrum is the blocks'. Inside a block every coupling
    must run both ways with one sign and close every cycle (Kolmogorov's criterion,
    detailed balance): diffusion, reversible steps and an electrode couple do; an
    irreversible cycle (EC′) does not, and the caller runs the integrator. The two-rule
    check of `AffineLeg.check` cannot see an eigenvalue far off the axis (both rules read
    ~0 there), hence this test.

    The analysis of the sparsity pattern (blocks, a spanning tree, its factorised
    incidence) is kept between calls while the pattern stays (every leg of a run); a leg
    then costs one triangular-size solve: g = ln d along the tree, every coupling checked
    against (d_j/d_i)² = A_ji/A_ij."""

    def __init__(self, tol: float = SYMMETRY_TOL):
        """`tol`: the cycle condition's tolerance in ln(rate ratio)."""
        self.tol = tol
        self.key = None

    def _analyse(self, A: sparse.csr_matrix) -> None:
        """Blocks, couplings inside them (positions in A.data, both ways) and the tree."""
        n = A.shape[0]
        row = np.repeat(np.arange(n), np.diff(A.indptr))
        col = A.indices
        pos = np.flatnonzero(row != col)
        r, c = row[pos], col[pos]
        graph = sparse.csr_matrix((np.ones(r.size), (r, c)), shape=(n, n))
        _, label = csgraph.connected_components(graph, directed=True, connection="strong")
        inside = label[r] == label[c]
        pos, r, c = pos[inside], r[inside], c[inside]
        where = {(a, b): k for k, (a, b) in enumerate(zip(r.tolist(), c.tolist()))}
        rev = np.array([where.get((b, a), -1) for a, b in zip(r.tolist(), c.tolist())], int)
        self.pairs_ok = bool(np.all(rev >= 0))
        self.pos, self.r, self.c = pos, r, c
        self.rev = np.where(rev >= 0, rev, 0)
        if not self.pairs_ok or r.size == 0:
            return
        tree = csgraph.minimum_spanning_tree(graph.multiply(graph.T).tocsr())
        tree = (tree + tree.T).tocsr()
        rows_i, rows_j, roots = [], [], []
        seen = np.zeros(n, bool)
        for root in range(n):
            if seen[root]:
                continue
            order, pred = csgraph.breadth_first_order(tree, root, directed=False)
            seen[order] = True
            roots.append(root)
            rows_i += pred[order[1:]].tolist()
            rows_j += order[1:].tolist()
        e = len(rows_i)
        # equations g_j − g_i = h_(i,j) on the tree edges, g_root = 0 per component
        data = np.r_[-np.ones(e), np.ones(e), np.ones(len(roots))]
        ii = np.r_[np.arange(e), np.arange(e), e + np.arange(len(roots))]
        jj = np.r_[rows_i, rows_j, roots]
        self.lu = sparse.linalg.splu(sparse.csc_matrix((data, (ii, jj)), shape=(n, n)))
        self.tree_k = np.array([where[(a, b)] for a, b in zip(rows_i, rows_j)], int)
        self.n_roots = len(roots)

    def __call__(self, A: sparse.spmatrix, tau: float | None = None) -> bool:
        """True when A's spectrum is real by the criterion above and, with `tau`, also
        ≤ POSITIVE_TAU/τ: a growing mode past the contour (τλ > 4) reads ~0 in both
        rules (y' = 100 y gave −7e-16 for e^100). Explicit
        zeros are not couplings."""
        A = sparse.csr_matrix(A, copy=True)
        A.eliminate_zeros()
        A.sort_indices()
        key = (A.shape, A.indptr.tobytes(), A.indices.tobytes())
        if key != self.key:
            self._analyse(A)
            self.key = key
        if not self.pairs_ok:
            return False
        diag = A.diagonal()
        v = A.data[self.pos]
        if v.size == 0:
            g = half = np.zeros(0)
        else:
            back = v[self.rev]
            if np.any(back * v <= 0):
                return False
            half = 0.5 * (np.log(np.abs(back)) - np.log(np.abs(v)))
            g = self.lu.solve(np.r_[half[self.tree_k], np.zeros(self.n_roots)])
            if not np.all(np.abs(g[self.c] - g[self.r] - half) <= self.tol * (1.0 + np.abs(half))):
                return False
        return tau is None or self._nonpositive(diag, v, g, tau)

    def _nonpositive(self, diag, v, g, tau: float) -> bool:
        """Every eigenvalue ≤ POSITIVE_TAU/τ: the symmetrised blocks (couplings between
        blocks dropped: the block-diagonal part, whose spectrum is A's) shifted by that
        bound are negative definite (a banded Cholesky)."""
        n = diag.size
        shift = POSITIVE_TAU / tau
        upper = self.r < self.c if v.size else np.zeros(0, bool)
        r, c = self.r[upper], self.c[upper]
        s_rc = v[upper] * np.exp(g[c] - g[r]) if v.size else np.zeros(0)
        up = int((c - r).max(initial=0))
        ab = np.zeros((up + 1, n))
        ab[up] = shift - diag  # −(S − shift·I), upper storage, row `up` the diagonal
        ab[up + r - c, c] = -s_rc
        try:
            cholesky_banded(ab, lower=False, check_finite=False)
        except np.linalg.LinAlgError:
            return False
        return True


def real_spectrum(A: sparse.spmatrix, tau: float | None = None, tol: float = SYMMETRY_TOL) -> bool:
    """`SpectrumGuard` once, for a single matrix (with `tau`: also no eigenvalue past
    POSITIVE_TAU/τ)."""
    return SpectrumGuard(tol)(A, tau)


def bandwidth(A: sparse.spmatrix) -> tuple[int, int]:
    """(lower, upper) bandwidth of A's nonzeros, without allocating its band (a block
    coupled far from node 0 asked for a quadratic band first)."""
    coo = sparse.coo_matrix(A)
    keep = coo.data != 0
    d = coo.row[keep].astype(np.int64) - coo.col[keep]
    return int(max(0, d.max(initial=0))), int(max(0, (-d).max(initial=0)))


class AffineLeg:
    """One leg y' = A·y + b, A and b constant, from y0 at t0: the concentrations c (the
    first n_c rows) by the Talbot rule, the rows after them (charges, q' = C·c + d, no
    row reads them) by the integral of c."""

    def __init__(self, t0: float, t1: float, y0: np.ndarray, A: sparse.spmatrix,
                 f0: np.ndarray, n_c: int):  # fmt: skip
        """`A` the Jacobian (n_y × n_y), `f0` = y'(t0); rows past n_c must have zero
        columns in A (nothing reads them)."""
        A = sparse.csr_matrix(A)
        self.t0, self.t1 = float(t0), float(t1)
        self.n_c = n_c
        self.y0 = np.array(y0, float)
        c0 = self.y0[:n_c]
        acc = A[:n_c, :n_c]
        self.C = A[n_c:, :n_c].toarray()  # the charge rows: a few, dense
        self.b = f0[:n_c] - acc @ c0
        self.d = f0[n_c:] - self.C @ c0
        self.bands, self.ab = banded(acc)  # the leg keeps the band only, not A
        self.cache = {self.t0: self.y0}
        self.solves = 0

    def _at(self, tau: float, n: int) -> np.ndarray:
        """y at t0 + τ with the n-point rule."""
        if tau == 0.0:
            return self.y0.copy()
        z, w = talbot(n)
        n_c = self.n_c
        c0, q0 = self.y0[:n_c], self.y0[n_c:]
        y = np.zeros(self.y0.size)
        lo, up = self.bands
        # LAPACK's gbsv storage: lo extra rows on top for the fill-in of the pivoting
        base = np.zeros((2 * lo + up + 1, n_c), complex)
        base[lo:] = -tau * self.ab
        for zk, wk in zip(z, w):
            ab = base.copy()
            ab[lo + up] += zk
            # (z − τM)⁻¹ Y0 of the augmented system Y = (c, q, 1), M = [[A, 0, b],
            # [C, 0, d], [0, 0, 0]]: one banded solve on c, the rest by substitution
            _, _, v, info = zgbsv(lo, up, ab, c0 + (tau / zk) * self.b, overwrite_ab=1,
                                  overwrite_b=1)  # fmt: skip
            self.solves += 1
            if info != 0:  # singular: no propagation (the caller's check then fails)
                return np.full(self.y0.size, np.nan)
            we = wk * np.exp(zk)
            y[:n_c] += 2.0 * np.real(we * v)
            if q0.size:
                xq = (q0 + tau * (self.C @ v) + (tau / zk) * self.d) / zk
                y[n_c:] += 2.0 * np.real(we * xq)
        return y

    def check(self, scale: np.ndarray) -> tuple[np.ndarray, float]:
        """(y at the leg's end, disagreement of the TALBOT_N and TALBOT_CHECK_N rules on c
        over `scale`, a max-norm): the leg is exact when it is below CHECK_TOL."""
        tau = self.t1 - self.t0
        y = self._at(tau, TALBOT_N)
        y2 = self._at(tau, TALBOT_CHECK_N)
        n = self.n_c
        err = float(np.max(np.abs(y[:n] - y2[:n]) / scale[:n])) if n else 0.0
        self.cache[self.t1] = y  # keyed by the leg's end itself (t0 + τ may round off)
        return y, err

    def derivative(self, t) -> np.ndarray:
        """dc/dt (n_c, n) at times t inside the leg: A·c + b, exact (no difference)."""
        # AffineLeg's own state, not a subclass's read-out (ReducedLeg lifts it to another
        # layout: the first n_c rows were then not c)
        c = AffineLeg.__call__(self, np.atleast_1d(np.asarray(t, float)))[: self.n_c]
        lo, up = self.bands
        out = np.tile(self.b[:, None], (1, c.shape[1]))
        for k in range(-lo, up + 1):  # band row up − k holds A[i, i + k] at column i + k
            row = self.ab[up - k]
            if k >= 0:
                out[: self.n_c - k] += row[k:, None] * c[k:]
            else:
                out[-k:] += row[: self.n_c + k, None] * c[: self.n_c + k]
        return out

    @property
    def ts(self) -> np.ndarray:
        """The leg's ends (one 'step', for the integrator counts)."""
        return np.array([self.t0, self.t1])

    def __call__(self, t) -> np.ndarray:
        """y (n_y,) at a scalar t or (n_y, n) at times t inside the leg."""
        tt = np.atleast_1d(np.asarray(t, float))
        out = np.empty((self.y0.size, tt.size))
        for k, tk in enumerate(tt):
            tk = min(max(float(tk), self.t0), self.t1)
            hit = self.cache.get(tk)
            if hit is None:
                hit = self._at(tk - self.t0, TALBOT_N)
                if len(self.cache) >= CACHE_TIMES:  # the ends stay; the oldest other goes
                    del self.cache[next(k for k in self.cache if k not in (self.t0, self.t1))]
                self.cache[tk] = hit
            out[:, k] = hit
        return out[:, 0] if np.ndim(t) == 0 else out


class ReducedLeg(AffineLeg):
    """An affine leg on a reduced state x (a hold whose index-2 multipliers r were
    eliminated, r = R·x + ρ), read back in the full layout: y with x at `keep` and r at
    `alg`. Its first n_c rows of x are propagated, the charges after them integrated, as
    AffineLeg's; `derivative` gives the full first rows, dr/dt = R·dx/dt included."""

    def __init__(self, t0: float, t1: float, x0: np.ndarray, A: sparse.spmatrix,
                 f0: np.ndarray, n_c: int, n_y: int, keep: np.ndarray, alg: np.ndarray,
                 R: np.ndarray, rho: np.ndarray):  # fmt: skip
        """AffineLeg's arguments on x, then the full size, the positions of x and r in y,
        and the elimination r = R·x + ρ (R reads the propagated rows of x only)."""
        super().__init__(t0, t1, x0, A, f0, n_c)
        self.n_y, self.keep, self.alg = int(n_y), np.asarray(keep), np.asarray(alg)
        self.R, self.rho = np.asarray(R, float), np.asarray(rho, float)
        # rows of the full layout the derivative covers: every state before the charges
        self.n_full = n_c + self.alg.size

    def lift(self, x: np.ndarray) -> np.ndarray:
        """y from x ((n_x,) or (n_x, n)): x at `keep`, r = R·x + ρ at `alg`."""
        x = np.asarray(x)
        out = np.empty((self.n_y,) + x.shape[1:])
        out[self.keep] = x
        r = self.R @ x
        out[self.alg] = r + (self.rho if x.ndim == 1 else self.rho[:, None])
        return out

    def check(self, scale: np.ndarray) -> tuple[np.ndarray, float]:
        """AffineLeg.check on x (`scale` over x), y lifted."""
        y, err = super().check(scale)
        return self.lift(y), err

    def derivative(self, t) -> np.ndarray:
        """dy/dt of the full layout's first rows (before the charges) at times t."""
        dx = super().derivative(t)  # (n_c, n) over the propagated rows of x
        out = np.empty((self.n_full, dx.shape[1]))
        rows = self.keep[: self.n_c]
        out[rows] = dx
        out[self.alg] = self.R[:, : self.n_c] @ dx
        return out

    def __call__(self, t) -> np.ndarray:
        """y (n_y,) at a scalar t or (n_y, n) at times t inside the leg."""
        return self.lift(super().__call__(t))
