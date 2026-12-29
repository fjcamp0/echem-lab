"""Mass-matrix Radau IIA (order 5): a vendored, pinned copy of SciPy's ``Radau``.

Purpose: integrate M y' = f(t, y) with a constant diagonal mass matrix M = diag(I, c),
c ≥ 0 (c > 0 on differential rows; c = 0 on algebraic rows of DAE index 1 or 2).
Input is what ``scipy.integrate.solve_ivp`` passes to a solver class plus
``mass`` (the diagonal of M), ``index`` (the DAE index per row, needed when a c is 0) and
a per-row ``rtol``; output is the usual ``OdeSolver`` stepping and Radau dense output. Use
it as ``solve_ivp(fun, t_span, y0, method=MassMatrixRadau, mass=c, index=k, ...)``.

Pin. Copied from SciPy **1.18.1**, git commit
``e4e854eaa8f18d807cd3496028e257e36caa93cc``, files ``scipy/integrate/_ivp/radau.py``
(everything below ``S6``) and ``scipy/integrate/_ivp/common.py`` (the helpers Radau
imports). A vendored copy, not a subclass of SciPy's private internals.
``tests/test_integrators.py`` runs it with M = I against
the installed upstream ``scipy.integrate.Radau`` step for step; when that sentinel fails,
upstream changed the method and the change is read and ported by hand, never by
re-copying over the changes listed here.

The method is upstream's and the book's: the Radau IIA tableau (E. Hairer, G. Wanner,
*Solving Ordinary Differential Equations II: Stiff and Differential-Algebraic Problems*,
2nd rev. ed., Springer Series in Computational Mathematics 14, Springer, Berlin, 1996,
IV.5, Table 5.6, p. 74), the simplified Newton in transformed form, the error estimate and
the step control of RADAU5 (IV.8, eqs. 8.2b–8.25, pp. 119–124).
Changes against upstream, complete list (the mass-matrix form, IV.8 eqs. 8.13a, 8.19a,
8.27, p. 127):

1. Newton residual: ``F·T⁻¹ − h⁻¹Λ·(M W)`` in place of ``F·T⁻¹ − h⁻¹Λ·W`` (8.13a).
2. Iteration matrices ``μ/h·M − J`` in place of ``μ/h·I − J`` (8.27).
3. Error estimate ``(γ₀⁻¹/h·M − J)⁻¹ (f₀ + M·ZE)`` in place of ``… (f₀ + ZE)`` (8.19a),
   in both the first estimate and the re-estimate after a rejected step.
4. Automatic first step: ``select_initial_step`` sees M⁻¹f, not f, so the mass-matrix form
   starts like the ODE divided through by M (with f the prototype started at 3.68·10⁻⁵ s
   against 4.39·10⁻⁵ s for the divided ODE).
5. Vector ``rtol`` (one entry per row): the error and Newton scales take it entry by
   entry; the Newton tolerance, which upstream derives from the scalar rtol, takes the
   **smallest** entry.
6. Newton at the rounding floor: an increment whose scaled norm is
   at most ``NEWTON_ROUNDING_FLOOR`` (= EPS) is converged, whatever the rate. Upstream needs
   a rate below 1, and once the iterate has converged to rounding the rate is a ratio of
   rounding errors: a fast surface couple held 2 V past E⁰ (k_s 10⁶ s⁻¹, n = 2) keeps
   x_O = 1 while Newton moves it by ~1e-70, lost in y + Z; every step then "failed" Newton
   with ‖ΔW‖ ~ 1e-61 and the step fell to 1e-12 s, ~10⁵ steps per µs, a hang. This
   change also holds at M = I, so the core runs this copy whenever a block has states.
   An increment at the floor under a Jacobian older than the step is not accepted: the
   Jacobian is refreshed and Newton runs again (a far stiffer stale matrix makes every
   increment tiny), and the collocation residual times h must
   be within the Newton tolerance (a stiffness that collapses inside the step).
7. Singular M. Rows with c = 0 are algebraic: their f is the constraint g, and ``index`` gives each
   such row's DAE index (1 or 2, RADAU5's NIND1/NIND2; the per-row ``algebraic`` integer):
   a. ``mass`` may hold zeros, only together with ``index`` > 0 on exactly those rows;
   b. index-2 variables enter the error norm multiplied by h (tolerance scale ÷ h),
      RADAU5's practice (Hairer & Wanner 1996 VII.7 pp. 539–540 and the RADAU5 listing
      p. 572, checked on the rendered PDF); the same scale is used in the Newton norm,
      because IV.8 p. 121 asks the Newton norm to be the error estimator's;
   c. change 6's residual check divides by M on c > 0 rows only (an algebraic row's
      residual is g);
   d. the automatic first step sees M⁻¹f on c > 0 rows and 0 on algebraic rows;
   e. with index-2 rows, a step that would leave less than ``LAST_STEP_STRETCH`` (1 %) of
      itself before t_bound is stretched to t_bound: an index-2 variable's rounding
      error grows as 1/h, and upstream's clipping can leave a sliver (1.8e-15 s measured,
      multiplier off by 2.9). Where the stretched step would exceed ``max_step``, the
      step takes half the rest instead. Either step is error-controlled like any other.
   An algebraic row's residual is ≈ 0 at every iterate, so the vendored ``num_jac``
   (whose factor shrinks when a difference is not small against f) drives its step to
   ``NUM_JAC_MIN_FACTOR`` and loses the column where the variable crosses 0: give an
   analytic Jacobian with algebraic rows (the core always does).
   The error estimate is change 3's unchanged: on an algebraic row f₀ = g(y_n), zero
   from a consistent start. Consistent initial values are the caller's (the core's).
   With no c = 0 row (``index`` None or all 0) a–d are bypassed: every c > 0 path, and
   the M = I sentinel, run the arithmetic of changes 1–6 unchanged.

8. Forward sensitivities: an optional ``sens=SensitivityHook(s0, fp, jac)``. After each
   accepted step a staggered-direct corrector solves the linear collocation system of
   s = ∂y/∂p (all parameters at once) with the accepted step's own LU pair, stage
   Jacobians J(Y_i) and ∂f/∂p at the stages, iterated like Newton (``_sens_step``); s gets
   Radau's own cubic dense output. The sensitivities stay out of step-size control
   by design, so with a hook the steps, counts and y are bit-identical to the run
   without one; with ``sens=None`` (the default) no line of changes 1–7 is touched, and
   the M = I sentinel is unchanged. The step code only keeps the accepted LU pair and
   calls the corrector.
9. Leg cost, arithmetic unchanged: with a sparse
   canonical J the iteration matrices μ/h·M − J are filled on a fixed CSC pattern (the
   union of M's and J's, rebuilt only when J's pattern changes) instead of by
   scipy.sparse arithmetic: the same IEEE operations entry by entry and the same exact
   zeros dropped, so the matrix, its LU and every step are bit-identical
   (``_iteration_matrix``); and change 6's residual check is computed only when it is
   read (an increment at the floor), from copies kept from before ``solve_lu``. The
   M = I sentinel is unchanged.
10. Jacobian age cap: an optional ``jac_max_age`` (s; None, the default,
   is upstream's rule). Upstream refreshes J after an accepted step only when Newton
   needed more than two iterations at a rate above 1e-3; on a linear problem whose J
   moves with t (a sweep's potential-dependent rates) Newton converges in one or two
   iterations under any J, so a J taken at a CV's vertex was kept for 0.84 s (840 mV)
   and the error estimate, filtered through the far stiffer stale matrix, stopped seeing
   the electrode node's error: currents 2 % of i_p off at Normal, ×2 at Fast, until a
   Newton failure refreshed J and the state jumped back (the one-sample "drop").
   With the cap, J is also refreshed after an accepted step once it is ``jac_max_age``
   older than the step's end, as upstream's own refresh (the LU pair is rebuilt and the
   step size may change). None leaves every line of changes 1–9 as it was, so the
   M = I sentinel is unchanged.
11. Magnitude of y in the tolerance scale (private to echem-lab's core): an
   optional ``y_mag(t, y)`` replaces ``|y|`` in the Newton and error scales
   ``atol + rtol·|y|``, for a state whose relative weight is another quantity's (the
   ohmic drop u = E − E_eff on the core's algebraic Kirchhoff row is weighed as
   |E_eff − E0|, the magnitude of ξ = E_eff − E0, the state of the same row in its ODE
   form). The initial step is still chosen on ``|y|``. None, the default, leaves every line
   of changes 1–10 as it was.

Dense output needs no change (the collocation polynomial interpolates y whatever M is).
With ``mass=None`` changes 1–4 are bypassed; with a scalar rtol 5 is too, and the
arithmetic is upstream's except change 6, which acts only below rounding.

API floor: ``pyproject.toml`` keeps ``scipy>=1.11``, so this module
imports no private SciPy name and nothing newer than 1.11 (``tests/test_integrators.py``
greps its imports):

- ``scipy.sparse.eye_array`` (1.12) → ``scipy.sparse.identity(n, format="csc")``;
- ``scipy.sparse.safely_cast_index_arrays`` (1.13): dropped; it cast the sparsity pattern
  to int32 for the compiled ``group_columns``, which the pure-Python copy here does not need;
- ``scipy.optimize._numdiff.group_columns`` → ``group_columns`` below, the same greedy
  Curtis-Powell-Reid algorithm and the same seeded column order (same groups, tested);
- ``scipy.integrate._ivp.common`` (``EPS``, ``validate_*``, ``warn_extraneous``, ``norm``,
  ``select_initial_step``, ``num_jac``) → copied below verbatim, except ``validate_tol``,
  which also accepts an ``rtol`` of shape (n,);
- ``scipy.integrate._ivp.base.OdeSolver``/``DenseOutput`` → their public names in
  ``scipy.integrate``.

Not here: consistent initialisation of algebraic rows (the core's), index 3, and
the core's sensitivity wiring (consistent s0, ∂f/∂p, jumps). The core
(`solution.simulate`) runs it when a row has its own rtol (a block's ``rtol()``, the E_eff
row's ``EEFF_RTOL``) and, for tests and the benchmark, on request
(``_integrator="MassMatrixRadau"``).

SciPy licence (kept as its BSD terms require):

# Copyright (c) 2001-2002 Enthought, Inc. 2003, SciPy Developers.
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#
# 1. Redistributions of source code must retain the above copyright
#    notice, this list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above
#    copyright notice, this list of conditions and the following
#    disclaimer in the documentation and/or other materials provided
#    with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
#    contributors may be used to endorse or promote products derived
#    from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
# A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
# OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
# SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
# LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
# DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
# THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""

import warnings
from warnings import warn

import numpy as np
from scipy.integrate import DenseOutput, OdeSolution, OdeSolver
from scipy.linalg import LinAlgWarning, lu_factor, lu_solve
from scipy.sparse import (
    csc_array,
    csc_matrix,
    diags,
    find,
    identity,
    issparse,
    isspmatrix,
)
from scipy.sparse.linalg import splu

SCIPY_VERSION = "1.18.1"
SCIPY_COMMIT = "e4e854eaa8f18d807cd3496028e257e36caa93cc"

# ---------------------------------------------------------------------------------------
# Vendored from scipy/integrate/_ivp/common.py (SciPy 1.18.1).
# ---------------------------------------------------------------------------------------

EPS = np.finfo(float).eps


def validate_first_step(first_step, t0, t_bound):
    """Assert that first_step is valid and return it."""
    if first_step <= 0:
        raise ValueError("`first_step` must be positive.")
    if first_step > np.abs(t_bound - t0):
        raise ValueError("`first_step` exceeds bounds.")
    return first_step


def validate_max_step(max_step):
    """Assert that max_Step is valid and return it."""
    if max_step <= 0:
        raise ValueError("`max_step` must be positive.")
    return max_step


def warn_extraneous(extraneous):
    """Display a warning for extraneous keyword arguments.

    The initializer of each solver class is expected to collect keyword
    arguments that it doesn't understand and warn about them. This function
    prints a warning for each key in the supplied dictionary.

    Parameters
    ----------
    extraneous : dict
        Extraneous keyword arguments
    """
    if extraneous:
        warn(
            "The following arguments have no effect for a chosen solver: "
            f"{', '.join(f'`{x}`' for x in extraneous)}.",
            stacklevel=3,
        )


def validate_tol(rtol, atol, n):
    """Validate tolerance values."""

    rtol = np.asarray(rtol, dtype=float)
    if rtol.ndim > 0 and rtol.shape != (n,):
        # Deviation from upstream: a vector rtol, one entry per row, is accepted.
        raise ValueError("`rtol` has wrong shape.")
    if rtol.ndim == 0:
        rtol = float(rtol)

    if np.any(rtol < 100 * EPS):
        warn(
            "At least one element of `rtol` is too small. "
            f"Setting `rtol = np.maximum(rtol, {100 * EPS})`.",
            stacklevel=3,
        )
        rtol = np.maximum(rtol, 100 * EPS)

    atol = np.asarray(atol)
    if atol.ndim > 0 and atol.shape != (n,):
        raise ValueError("`atol` has wrong shape.")

    if np.any(atol < 0):
        raise ValueError("`atol` must be positive.")

    return rtol, atol


def norm(x):
    """Compute RMS norm."""
    return np.linalg.norm(x) / x.size**0.5


def select_initial_step(fun, t0, y0, t_bound, max_step, f0, direction, order, rtol, atol):
    """Empirically select a good initial step.

    The algorithm is described in [1]_.

    Parameters
    ----------
    fun : callable
        Right-hand side of the system.
    t0 : float
        Initial value of the independent variable.
    y0 : ndarray, shape (n,)
        Initial value of the dependent variable.
    t_bound : float
        End-point of integration interval; used to ensure that t0+step<=tbound
        and that fun is only evaluated in the interval [t0,tbound]
    max_step : float
        Maximum allowable step size.
    f0 : ndarray, shape (n,)
        Initial value of the derivative, i.e., ``fun(t0, y0)``.
    direction : float
        Integration direction.
    order : float
        Error estimator order. It means that the error controlled by the
        algorithm is proportional to ``step_size ** (order + 1)`.
    rtol : float
        Desired relative tolerance.
    atol : float
        Desired absolute tolerance.

    Returns
    -------
    h_abs : float
        Absolute value of the suggested initial step.

    References
    ----------
    .. [1] E. Hairer, S. P. Norsett G. Wanner, "Solving Ordinary Differential
           Equations I: Nonstiff Problems", Sec. II.4.
    """
    if y0.size == 0:
        return np.inf

    interval_length = abs(t_bound - t0)
    if interval_length == 0.0:
        return 0.0

    scale = atol + np.abs(y0) * rtol
    d0 = norm(y0 / scale)
    d1 = norm(f0 / scale)
    if d0 < 1e-5 or d1 < 1e-5:
        h0 = 1e-6
    else:
        h0 = 0.01 * d0 / d1
    # Check t0+h0*direction doesn't take us beyond t_bound
    h0 = min(h0, interval_length)
    y1 = y0 + h0 * direction * f0
    f1 = fun(t0 + h0 * direction, y1)
    d2 = norm((f1 - f0) / scale) / h0

    if d1 <= 1e-15 and d2 <= 1e-15:
        h1 = max(1e-6, h0 * 1e-3)
    else:
        h1 = (0.01 / max(d1, d2)) ** (1 / (order + 1))

    return min(100 * h0, h1, interval_length, max_step)


NUM_JAC_DIFF_REJECT = EPS**0.875
NUM_JAC_DIFF_SMALL = EPS**0.75
NUM_JAC_DIFF_BIG = EPS**0.25
NUM_JAC_MIN_FACTOR = 1e3 * EPS
NUM_JAC_FACTOR_INCREASE = 10
NUM_JAC_FACTOR_DECREASE = 0.1


def num_jac(fun, t, y, f, threshold, factor, sparsity=None):
    """Finite differences Jacobian approximation tailored for ODE solvers.

    This function computes finite difference approximation to the Jacobian
    matrix of `fun` with respect to `y` using forward differences.
    The Jacobian matrix has shape (n, n) and its element (i, j) is equal to
    ``d f_i / d y_j``.

    A special feature of this function is the ability to correct the step
    size from iteration to iteration. The main idea is to keep the finite
    difference significantly separated from its round-off error which
    approximately equals ``EPS * np.abs(f)``. It reduces a possibility of a
    huge error and assures that the estimated derivative are reasonably close
    to the true values (i.e., the finite difference approximation is at least
    qualitatively reflects the structure of the true Jacobian).

    Parameters
    ----------
    fun : callable
        Right-hand side of the system implemented in a vectorized fashion.
    t : float
        Current time.
    y : ndarray, shape (n,)
        Current state.
    f : ndarray, shape (n,)
        Value of the right hand side at (t, y).
    threshold : float
        Threshold for `y` value used for computing the step size as
        ``factor * np.maximum(np.abs(y), threshold)``. Typically, the value of
        absolute tolerance (atol) for a solver should be passed as `threshold`.
    factor : ndarray with shape (n,) or None
        Factor to use for computing the step size. Pass None for the very
        evaluation, then use the value returned from this function.
    sparsity : tuple (structure, groups) or None
        Sparsity structure of the Jacobian. To get dense Jacobian use `None`.

    Returns
    -------
    J : ndarray or csc_array or csc_matrix, shape (n, n)
        Jacobian matrix.
    factor : ndarray, shape (n,)
        Suggested `factor` for the next evaluation.
    """
    y = np.asarray(y)
    n = y.shape[0]
    if n == 0:
        return np.empty((0, 0)), factor

    if factor is None:
        factor = np.full(n, EPS**0.5)
    else:
        factor = factor.copy()

    # Direct the step as ODE dictates, hoping that such a step won't lead to
    # a problematic region. For complex ODEs it makes sense to use the real
    # part of f as we use steps along real axis.
    f_sign = 2 * (np.real(f) >= 0).astype(float) - 1
    y_scale = f_sign * np.maximum(threshold, np.abs(y))
    h = (y + factor * y_scale) - y

    # Make sure that the step is not 0 to start with. Not likely it will be
    # executed often.
    for i in np.nonzero(h == 0)[0]:
        while h[i] == 0:
            factor[i] *= 10
            h[i] = (y[i] + factor[i] * y_scale[i]) - y[i]

    if sparsity is None:
        return _dense_num_jac(fun, t, y, f, h, factor, y_scale)
    else:
        structure, groups = sparsity
        return _sparse_num_jac(fun, t, y, f, h, factor, y_scale, structure, groups)


def _dense_num_jac(fun, t, y, f, h, factor, y_scale):
    n = y.shape[0]
    h_vecs = np.diag(h)
    f_new = fun(t, y[:, None] + h_vecs)
    diff = f_new - f[:, None]
    max_ind = np.argmax(np.abs(diff), axis=0)
    r = np.arange(n)
    max_diff = np.abs(diff[max_ind, r])
    scale = np.maximum(np.abs(f[max_ind]), np.abs(f_new[max_ind, r]))

    diff_too_small = max_diff < NUM_JAC_DIFF_REJECT * scale
    if np.any(diff_too_small):
        (ind,) = np.nonzero(diff_too_small)
        new_factor = NUM_JAC_FACTOR_INCREASE * factor[ind]
        h_new = (y[ind] + new_factor * y_scale[ind]) - y[ind]
        h_vecs[ind, ind] = h_new
        f_new = fun(t, y[:, None] + h_vecs[:, ind])
        diff_new = f_new - f[:, None]
        max_ind = np.argmax(np.abs(diff_new), axis=0)
        r = np.arange(ind.shape[0])
        max_diff_new = np.abs(diff_new[max_ind, r])
        scale_new = np.maximum(np.abs(f[max_ind]), np.abs(f_new[max_ind, r]))

        update = max_diff[ind] * scale_new < max_diff_new * scale[ind]
        if np.any(update):
            (update,) = np.nonzero(update)
            update_ind = ind[update]
            factor[update_ind] = new_factor[update]
            h[update_ind] = h_new[update]
            diff[:, update_ind] = diff_new[:, update]
            scale[update_ind] = scale_new[update]
            max_diff[update_ind] = max_diff_new[update]

    diff /= h

    factor[max_diff < NUM_JAC_DIFF_SMALL * scale] *= NUM_JAC_FACTOR_INCREASE
    factor[max_diff > NUM_JAC_DIFF_BIG * scale] *= NUM_JAC_FACTOR_DECREASE
    factor = np.maximum(factor, NUM_JAC_MIN_FACTOR)

    return diff, factor


def _sparse_num_jac(fun, t, y, f, h, factor, y_scale, structure, groups):
    n = y.shape[0]
    n_groups = np.max(groups) + 1
    h_vecs = np.empty((n_groups, n), dtype=h.dtype)
    for group in range(n_groups):
        e = np.equal(group, groups)
        h_vecs[group] = h * e
    h_vecs = h_vecs.T

    f_new = fun(t, y[:, None] + h_vecs)
    df = f_new - f[:, None]

    i, j, _ = find(structure)
    diff = csc_array((df[i, groups[j]], (i, j)), shape=(n, n))
    max_ind = np.array(abs(diff).argmax(axis=0)).ravel()
    r = np.arange(n)
    max_diff = np.asarray(np.abs(diff[max_ind, r])).ravel()
    scale = np.maximum(np.abs(f[max_ind]), np.abs(f_new[max_ind, groups[r]]))

    diff_too_small = max_diff < NUM_JAC_DIFF_REJECT * scale
    if np.any(diff_too_small):
        (ind,) = np.nonzero(diff_too_small)
        new_factor = NUM_JAC_FACTOR_INCREASE * factor[ind]
        h_new = (y[ind] + new_factor * y_scale[ind]) - y[ind]
        h_new_all = np.zeros(n, dtype=h.dtype)
        h_new_all[ind] = h_new

        groups_unique = np.unique(groups[ind])
        groups_map = np.empty(n_groups, dtype=int)
        h_vecs = np.empty((groups_unique.shape[0], n), dtype=h.dtype)
        for k, group in enumerate(groups_unique):
            e = np.equal(group, groups)
            h_vecs[k] = h_new_all * e
            groups_map[group] = k
        h_vecs = h_vecs.T

        f_new = fun(t, y[:, None] + h_vecs)
        df = f_new - f[:, None]
        i, j, _ = find(structure[:, ind])
        diff_new = csc_array((df[i, groups_map[groups[ind[j]]]], (i, j)), shape=(n, ind.shape[0]))

        max_ind_new = np.array(abs(diff_new).argmax(axis=0)).ravel()
        r = np.arange(ind.shape[0])
        max_diff_new = np.asarray(np.abs(diff_new[max_ind_new, r])).ravel()
        scale_new = np.maximum(
            np.abs(f[max_ind_new]), np.abs(f_new[max_ind_new, groups_map[groups[ind]]])
        )

        update = max_diff[ind] * scale_new < max_diff_new * scale[ind]
        if np.any(update):
            (update,) = np.nonzero(update)
            update_ind = ind[update]
            factor[update_ind] = new_factor[update]
            h[update_ind] = h_new[update]
            diff[:, update_ind] = diff_new[:, update]
            scale[update_ind] = scale_new[update]
            max_diff[update_ind] = max_diff_new[update]

    diff.data /= np.repeat(h, np.diff(diff.indptr))

    factor[max_diff < NUM_JAC_DIFF_SMALL * scale] *= NUM_JAC_FACTOR_INCREASE
    factor[max_diff > NUM_JAC_DIFF_BIG * scale] *= NUM_JAC_FACTOR_DECREASE
    factor = np.maximum(factor, NUM_JAC_MIN_FACTOR)

    # return spmatrix if structure is spmatrix
    if isspmatrix(structure):
        diff = csc_matrix(diff)
    return diff, factor


# ---------------------------------------------------------------------------------------
# Vendored equivalent of scipy.optimize._numdiff.group_columns (SciPy 1.18.1), whose
# kernels group_dense/group_sparse are compiled; this is the same greedy algorithm in
# NumPy, so the groups, and the finite-difference Jacobians, are upstream's.
# ---------------------------------------------------------------------------------------


def group_columns(A, order=0):
    """Group columns of a 2-D matrix for sparse finite differencing (Curtis et al. 1974).

    Two columns are in the same group if in each row at least one of them has zero. A
    greedy sequential algorithm builds the groups over a permutation of the columns: the
    seeded random one of upstream when `order` is an int or None, or `order` itself.
    Returns ``groups``, shape (n,), values 0 … n_groups − 1.
    """
    if issparse(A):
        A = csc_matrix(A)
    else:
        A = np.atleast_2d(A)
        A = csc_matrix((A != 0).astype(np.int32))

    if A.ndim != 2:
        raise ValueError("`A` must be 2-dimensional.")

    m, n = A.shape

    if order is None or np.isscalar(order):
        rng = np.random.RandomState(order)
        order = rng.permutation(n)
    else:
        order = np.asarray(order)
        if order.shape != (n,):
            raise ValueError("`order` has incorrect shape.")

    A = A[:, order]
    A.sort_indices()
    rows = [A.indices[A.indptr[j] : A.indptr[j + 1]] for j in range(n)]

    groups = -np.ones(n, dtype=np.intp)
    current_group = 0
    union = np.zeros(m, dtype=bool)
    for i in range(n):
        if groups[i] >= 0:
            continue
        groups[i] = current_group
        all_grouped = True
        union[:] = False
        union[rows[i]] = True
        for j in range(n):
            if groups[j] < 0:
                all_grouped = False
            else:
                continue
            if not union[rows[j]].any():
                union[rows[j]] = True
                groups[j] = current_group
        if all_grouped:
            break
        current_group += 1

    groups[order] = groups.copy()
    return groups


# ---------------------------------------------------------------------------------------
# Vendored from scipy/integrate/_ivp/radau.py (SciPy 1.18.1) with the changes listed in the
# module docstring, each marked "change N" where it is made.
# ---------------------------------------------------------------------------------------


S6 = 6**0.5

# Butcher tableau. A is not used directly, see below.
C = np.array([(4 - S6) / 10, (4 + S6) / 10, 1])
E = np.array([-13 - 7 * S6, -13 + 7 * S6, -1]) / 3

# Eigendecomposition of A is done: A = T L T**-1. There is 1 real eigenvalue
# and a complex conjugate pair. They are written below.
MU_REAL = 3 + 3 ** (2 / 3) - 3 ** (1 / 3)
MU_COMPLEX = 3 + 0.5 * (3 ** (1 / 3) - 3 ** (2 / 3)) - 0.5j * (3 ** (5 / 6) + 3 ** (7 / 6))

# These are transformation matrices.
T = np.array(
    [
        [0.09443876248897524, -0.14125529502095421, 0.03002919410514742],
        [0.25021312296533332, 0.20412935229379994, -0.38294211275726192],
        [1, 1, 0],
    ]
)
TI = np.array(
    [
        [4.17871859155190428, 0.32768282076106237, 0.52337644549944951],
        [-4.17871859155190428, -0.32768282076106237, 0.47662355450055044],
        [0.50287263494578682, -2.57192694985560522, 0.59603920482822492],
    ]
)
# These linear combinations are used in the algorithm.
TI_REAL = TI[0]
TI_COMPLEX = TI[1] + 1j * TI[2]

# Interpolator coefficients.
P = np.array(
    [
        [13 / 3 + 7 * S6 / 3, -23 / 3 - 22 * S6 / 3, 10 / 3 + 5 * S6],
        [13 / 3 - 7 * S6 / 3, -23 / 3 + 22 * S6 / 3, 10 / 3 - 5 * S6],
        [1 / 3, -8 / 3, 10 / 3],
    ]
)


NEWTON_MAXITER = 6  # Maximum number of Newton iterations.
# Change 6: a scaled Newton increment at or below this has converged (rounding, not a rate).
NEWTON_ROUNDING_FLOOR = EPS
MIN_FACTOR = 0.2  # Minimum allowed decrease in a step size.
MAX_FACTOR = 10  # Maximum allowed increase in a step size.
# Change 7e: with index-2 rows, a step that would leave less than this fraction of itself
# before t_bound is stretched to t_bound, or halves the rest when max_step forbids that
# (an index-2 variable's rounding error grows as 1/h: a 1.8e-15 s sliver left by
# rounding put a multiplier off by 2.9).
LAST_STEP_STRETCH = 1e-2


def solve_collocation_system(
    fun, t, y, h, Z0, scale, tol, LU_real, LU_complex, solve_lu, mass=None, res_mass=None
):
    """Solve the collocation system.

    Parameters
    ----------
    fun : callable
        Right-hand side of the system.
    t : float
        Current time.
    y : ndarray, shape (n,)
        Current state.
    h : float
        Step to try.
    Z0 : ndarray, shape (3, n)
        Initial guess for the solution. It determines new values of `y` at
        ``t + h * C`` as ``y + Z0``, where ``C`` is the Radau method constants.
    scale : ndarray, shape (n)
        Problem tolerance scale, i.e. ``rtol * abs(y) + atol``.
    tol : float
        Tolerance to which solve the system. This value is compared with
        the normalized by `scale` error.
    LU_real, LU_complex
        LU decompositions of the system Jacobians.
    solve_lu : callable
        Callable which solves a linear system given a LU decomposition. The
        signature is ``solve_lu(LU, b)``.
    mass : ndarray, shape (n,) or None
        Diagonal of the constant mass matrix M; None means M = I (upstream).
    res_mass : ndarray, shape (n,) or None
        Divisor of change 6's residual check: M with 1 on the algebraic (c = 0) rows,
        whose residual is the constraint g itself (change 7c); None means `mass`.

    Returns
    -------
    converged : bool
        Whether iterations converged.
    n_iter : int
        Number of completed iterations.
    Z : ndarray, shape (3, n)
        Found solution.
    rate : float
        The rate of convergence.
    floor : bool
        Converged by change 6 (an increment at the rounding floor), not by the rate test.
    """
    n = y.shape[0]
    M_real = MU_REAL / h
    M_complex = MU_COMPLEX / h

    W = TI.dot(Z0)
    Z = Z0

    F = np.empty((3, n))
    ch = h * C

    dW_norm_old = None
    dW = np.empty_like(W)
    converged = False
    floor = False
    rate = None
    for k in range(NEWTON_MAXITER):
        for i in range(3):
            F[i] = fun(t + ch[i], y + Z[i])

        if not np.all(np.isfinite(F)):
            break

        if mass is None:
            f_real = F.T.dot(TI_REAL) - M_real * W[0]
            f_complex = F.T.dot(TI_COMPLEX) - M_complex * (W[1] + 1j * W[2])
        else:
            # change 1 (Hairer & Wanner IV.8 eq. 8.13a): the residual carries M W.
            f_real = F.T.dot(TI_REAL) - M_real * (mass * W[0])
            f_complex = F.T.dot(TI_COMPLEX) - M_complex * (mass * (W[1] + 1j * W[2]))

        # change 6's residual check reads f_real and f_complex as they are here: copies
        # go to solve_lu (upstream's dense one overwrites its argument), and the residual
        # is computed only where it is read, at an increment on the floor (change 9)
        dW_real = solve_lu(LU_real, f_real.copy())
        dW_complex = solve_lu(LU_complex, f_complex.copy())

        dW[0] = dW_real
        dW[1] = dW_complex.real
        dW[2] = dW_complex.imag

        dW_norm = norm(dW / scale)
        if dW_norm_old is not None:
            rate = dW_norm / dW_norm_old

        # change 6 also asks the collocation residual, scaled by h, to be within the
        # Newton tolerance: an increment is tiny under any very stiff matrix, the residual
        # is not (stiffness collapsing inside the step)
        if dW_norm <= NEWTON_ROUNDING_FLOOR:
            # (per unit of mass: the residual is M·y' − f, the tolerance is on y)
            if mass is None:
                res_scale = h / scale
            else:
                # change 7c: no division by c = 0; an algebraic row's residual is g
                res_scale = h / (scale * (mass if res_mass is None else res_mass))
            residual = norm(np.vstack([f_real, f_complex.real, f_complex.imag]) * res_scale)
            if residual > tol:
                # increments swamped by a far stiffer matrix, not converged: no other
                # branch below may accept them (dW_norm == 0 by underflow)
                break
            # change 6: an increment below the rounding unit of the tolerance scale has
            # converged; its rate is a ratio of rounding errors
            W += dW
            Z = T.dot(W)
            converged = floor = True
            break

        if rate is not None and (
            rate >= 1 or rate ** (NEWTON_MAXITER - k) / (1 - rate) * dW_norm > tol
        ):
            break

        W += dW
        Z = T.dot(W)

        if dW_norm == 0 or rate is not None and rate / (1 - rate) * dW_norm < tol:
            converged = True
            break

        dW_norm_old = dW_norm

    return converged, k + 1, Z, rate, floor


def predict_factor(h_abs, h_abs_old, error_norm, error_norm_old):
    """Predict by which factor to increase/decrease the step size.

    The algorithm is described in [1]_.

    Parameters
    ----------
    h_abs, h_abs_old : float
        Current and previous values of the step size, `h_abs_old` can be None
        (see Notes).
    error_norm, error_norm_old : float
        Current and previous values of the error norm, `error_norm_old` can
        be None (see Notes).

    Returns
    -------
    factor : float
        Predicted factor.

    Notes
    -----
    If `h_abs_old` and `error_norm_old` are both not None then a two-step
    algorithm is used, otherwise a one-step algorithm is used.

    References
    ----------
    .. [1] E. Hairer, S. P. Norsett G. Wanner, "Solving Ordinary Differential
           Equations II: Stiff and Differential-Algebraic Problems", Sec. IV.8.
    """
    if error_norm_old is None or h_abs_old is None or error_norm == 0:
        multiplier = 1
    else:
        multiplier = h_abs / h_abs_old * (error_norm_old / error_norm) ** 0.25

    with np.errstate(divide="ignore"):
        factor = min(1, multiplier) * error_norm**-0.25

    return factor


class MassMatrixRadau(OdeSolver):
    """Implicit Runge-Kutta method of Radau IIA family of order 5, M y' = f(t, y).

    Vendored copy of SciPy 1.18.1's ``Radau`` with a constant diagonal mass
    matrix M (entries ≥ 0; c = 0 rows algebraic, with a DAE index per row) and a
    vector `rtol`; see the module docstring for
    the complete list of changes. With ``mass=None`` and a scalar `rtol` it is
    upstream ``Radau`` step for step.

    The implementation follows [1]_. The error is controlled with a
    third-order accurate embedded formula. A cubic polynomial which satisfies
    the collocation conditions is used for the dense output.

    Parameters
    ----------
    fun : callable
        Right-hand side of the system: the time derivative of the state ``y``
        at time ``t``. The calling signature is ``fun(t, y)``, where ``t`` is a
        scalar and ``y`` is an ndarray with ``len(y) = len(y0)``. ``fun`` must
        return an array of the same shape as ``y``. See `vectorized` for more
        information.
    t0 : float
        Initial time.
    y0 : array_like, shape (n,)
        Initial state.
    t_bound : float
        Boundary time - the integration won't continue beyond it. It also
        determines the direction of the integration.
    max_step : float, optional
        Maximum allowed step size. Default is np.inf, i.e., the step size is not
        bounded and determined solely by the solver.
    rtol, atol : float or array_like, optional
        Relative and absolute tolerances. The solver keeps the local error
        estimates less than ``atol + rtol * abs(y)``. HHere `rtol` controls a
        relative accuracy (number of correct digits), while `atol` controls
        absolute accuracy (number of correct decimal places). To achieve the
        desired `rtol`, set `atol` to be smaller than the smallest value that
        can be expected from ``rtol * abs(y)`` so that `rtol` dominates the
        allowable error. If `atol` is larger than ``rtol * abs(y)`` the
        number of correct digits is not guaranteed. Conversely, to achieve the
        desired `atol` set `rtol` such that ``rtol * abs(y)`` is always smaller
        than `atol`. If components of y have different scales, it might be
        beneficial to set different `atol` values for different components by
        passing array_like with shape (n,) for `atol`. Default values are
        1e-3 for `rtol` and 1e-6 for `atol`. Here (not upstream) `rtol` may
        also be array_like with shape (n,), one entry per row; the Newton
        tolerance is then taken from its smallest entry.
    jac : {None, array_like, sparse array or matrix, callable}, optional
        Jacobian matrix of the right-hand side of the system with respect to
        y, required by this method. The Jacobian matrix has shape (n, n) and
        its element (i, j) is equal to ``d f_i / d y_j``.
        There are three ways to define the Jacobian:

        * If array_like or sparse, the Jacobian is assumed to be constant.
        * If callable, the Jacobian is assumed to depend on both
          t and y; it will be called as ``jac(t, y)`` as necessary.
          For the 'Radau' and 'BDF' methods, it can return dense or sparse.
        * If None (default), the Jacobian will be approximated by
          finite differences.

        It is generally recommended to provide the Jacobian rather than
        relying on a finite-difference approximation.
    jac_sparsity : {None, array_like, sparse array or matrix}, optional
        Defines a sparsity structure of the Jacobian matrix for a
        finite-difference approximation. Its shape must be (n, n). This argument
        is ignored if `jac` is not `None`. If the Jacobian has only few non-zero
        elements in *each* row, providing the sparsity structure will greatly
        speed up the computations [2]_. A zero entry means that a corresponding
        element in the Jacobian is always zero. If None (default), the Jacobian
        is assumed to be dense.
    vectorized : bool, optional
        Whether `fun` can be called in a vectorized fashion. Default is False.

        If ``vectorized`` is False, `fun` will always be called with ``y`` of
        shape ``(n,)``, where ``n = len(y0)``.

        If ``vectorized`` is True, `fun` may be called with ``y`` of shape
        ``(n, k)``, where ``k`` is an integer. In this case, `fun` must behave
        such that ``fun(t, y)[:, i] == fun(t, y[:, i])`` (i.e. each column of
        the returned array is the time derivative of the state corresponding
        with a column of ``y``).

        Setting ``vectorized=True`` allows for faster finite difference
        approximation of the Jacobian by this method, but may result in slower
        execution overall in some circumstances (e.g. small ``len(y0)``).
    first_step : float or None, optional
        Initial step size. Default is ``None`` which means that the algorithm
        should choose (from M^-1 f, not f, when `mass` is given).
    mass : array_like, shape (n,), or None, optional
        Diagonal of the constant mass matrix M of ``M y' = f(t, y)``. Every
        entry must be finite and ≥ 0; a 0 makes that row algebraic (``f`` holds
        the constraint g there, and the start must satisfy it) and needs `index`.
        Default None means M = I.
    index : array_like of int, shape (n,), or None, optional
        DAE index of each row: 0 differential (c > 0), 1 or 2 algebraic (c = 0).
        Index-2 variables are scaled by h in the Newton and error norms
        (RADAU5). Required when `mass` holds a 0; default None means no
        algebraic row.
    jac_max_age : float or None, optional
        Change 10: the longest time (> 0) a callable Jacobian is kept; once
        an accepted step ends that long after J was taken, J is refreshed
        there. Default None: upstream's rule only.
    y_mag : callable or None, optional
        Change 11: ``y_mag(t, y)`` (shape (n,), ≥ 0) replaces ``|y|`` in the
        Newton and error tolerance scales. Default None: ``|y|``, upstream's.
        Only callability is checked: a return of another shape broadcasts into
        the scales unseen (a private option; solution's C = 0 drop row sets it).
    **extraneous
        Any additional keyword arguments will be ignored.

    Attributes
    ----------
    n : int
        Number of equations.
    status : str
        Current status of the solver: 'running', 'finished' or 'failed'.
    t_bound : float
        Boundary time.
    direction : float
        Integration direction: +1 or -1.
    t : float
        Current time.
    y : ndarray
        Current state.
    t_old : float
        Previous time. None if no steps were made yet.
    step_size : float
        Size of the last successful step. None if no steps were made yet.
    nfev : int
        Number of evaluations of the right-hand side.
    njev : int
        Number of evaluations of the Jacobian.
    nlu : int
        Number of LU decompositions.

    References
    ----------
    .. [1] E. Hairer, G. Wanner, "Solving Ordinary Differential Equations II:
           Stiff and Differential-Algebraic Problems", Sec. IV.8.
    .. [2] A. Curtis, M. J. D. Powell, and J. Reid, "On the estimation of
           sparse Jacobian matrices", Journal of the Institute of Mathematics
           and its Applications, 13, pp. 117-120, 1974.
    """

    def __init__(
        self,
        fun,
        t0,
        y0,
        t_bound,
        max_step=np.inf,
        rtol=1e-3,
        atol=1e-6,
        jac=None,
        jac_sparsity=None,
        vectorized=False,
        first_step=None,
        mass=None,
        index=None,
        sens=None,
        jac_max_age=None,
        y_mag=None,
        **extraneous,
    ):
        warn_extraneous(extraneous)
        super().__init__(fun, t0, y0, t_bound, vectorized)
        self.y_old = None
        self.max_step = validate_max_step(max_step)
        self.rtol, self.atol = validate_tol(rtol, atol, self.n)
        self.mass = _validate_mass(mass, self.n)
        # change 7: c = 0 rows and the per-row DAE index. Both masks are None when
        # there is no such row, so every c > 0 path runs its own arithmetic unchanged.
        self.index = _validate_index(index, self.mass, self.n)
        has_alg = self.index is not None and bool(self.index.any())
        self.algebraic = self.index > 0 if has_alg else None
        self.index2 = self.index == 2 if has_alg and (self.index == 2).any() else None
        self.res_mass = np.where(self.algebraic, 1.0, self.mass) if has_alg else None
        self.f = self.fun(self.t, self.y)
        # Select initial step assuming the same order which is used to control
        # the error.
        if first_step is None:
            if self.mass is None:
                self.h_abs = select_initial_step(
                    self.fun,
                    self.t,
                    self.y,
                    t_bound,
                    max_step,
                    self.f,
                    self.direction,
                    3,
                    self.rtol,
                    self.atol,
                )
            elif self.algebraic is None:
                # change 4: the rule sees y' = M^-1 f, so the
                # mass-matrix form starts like the ODE divided through by M.
                mass_ = self.mass

                def fun_minv(t, y):
                    return self.fun(t, y) / mass_

                self.h_abs = select_initial_step(
                    fun_minv,
                    self.t,
                    self.y,
                    t_bound,
                    max_step,
                    self.f / mass_,
                    self.direction,
                    3,
                    self.rtol,
                    self.atol,
                )
            else:
                # change 7d: M^-1 f on the c > 0 rows, 0 on the algebraic rows (their
                # f is the constraint g, not a rate: an inconsistent start must not set h)
                alg_ = self.algebraic
                mass_ = self.res_mass

                def fun_minv(t, y):
                    return np.where(alg_, 0.0, self.fun(t, y) / mass_)

                self.h_abs = select_initial_step(
                    fun_minv,
                    self.t,
                    self.y,
                    t_bound,
                    max_step,
                    np.where(alg_, 0.0, self.f / mass_),
                    self.direction,
                    3,
                    self.rtol,
                    self.atol,
                )
        else:
            self.h_abs = validate_first_step(first_step, t0, t_bound)
        self.h_abs_old = None
        self.error_norm_old = None

        # change 5: with a vector rtol the Newton tolerance is taken
        # from its smallest entry, the strictest block.
        rtol_min = np.min(self.rtol)
        self.newton_tol = max(10 * EPS / rtol_min, min(0.03, rtol_min**0.5))
        self.sol = None

        self.jac_factor = None
        self.jac, self.J = self._validate_jac(jac, jac_sparsity)
        # change 10: the cap, and when J was taken (a callable's first J is at t0)
        if jac_max_age is not None and not (jac_max_age > 0):  # NaN refused too
            raise ValueError("`jac_max_age` must be > 0 or None.")
        self.jac_max_age = jac_max_age
        # change 11: |y| in the tolerance scales, or the caller's magnitude of y
        if y_mag is not None and not callable(y_mag):
            raise ValueError("`y_mag` must be callable or None.")
        self.y_mag = y_mag
        self.t_jac = self.t
        if issparse(self.J):

            def lu(A):
                self.nlu += 1
                return splu(A)

            def solve_lu(LU, b):
                return LU.solve(b)

            # scipy.sparse.identity (spmatrix API, SciPy >= 1.11) in place of
            # upstream's eye_array (SciPy >= 1.12); same csc values either way.
            if self.mass is None:
                I = self.J.__class__(identity(self.n, format="csc")).tocsc()
            else:
                # change 2 (eq. 8.27): M in the iteration matrix.
                I = self.J.__class__(diags(self.mass, format="csc")).tocsc()
        else:

            def lu(A):
                self.nlu += 1
                return lu_factor(A, overwrite_a=True)

            def solve_lu(LU, b):
                return lu_solve(LU, b, overwrite_b=True)

            I = np.identity(self.n) if self.mass is None else np.diag(self.mass)

        self.lu = lu
        self.solve_lu = solve_lu
        self.I = I
        self._pattern = None  # change 9: the iteration matrix's CSC pattern, built on first use

        self.current_jac = True
        self.LU_real = None
        self.LU_complex = None
        self.Z = None

        # change 8: forward sensitivities, off (None) unless a hook is given
        self.sens = None if sens is None else self._sens_init(sens, jac)

    def _iteration_matrix(self, mu_h, J):
        """μ/h·M − J, the same values and pattern as ``mu_h * self.I - J`` (change 9).

        On sparse J with a canonical CSC pattern the union pattern of M and J is built
        once (rebuilt only when J's pattern changes) and each call fills its ``data``
        array: M's entries times μ/h, J's subtracted, an entry that comes out exactly 0
        dropped, as scipy.sparse's binary operation drops it. Every value is the same IEEE
        operation scipy.sparse performs (a·μ/h, then a − b, 0 − b or a − 0), so the
        matrix, its LU and the steps are bit-identical; the saving is scipy.sparse's
        Python overhead (assembly was ~10 % of an SWV behind R_u). Dense J,
        or a sparse J whose pattern is not canonical (checked on the arrays, not on
        scipy's cached flag, which an edit of ``indices`` leaves stale),
        take scipy's arithmetic unchanged.
        """
        I = self.I
        if not issparse(J) or J.format != "csc":
            return mu_h * I - J
        pat = self._pattern
        if (
            pat is None
            or pat[0].dtype != J.indptr.dtype  # the result's index dtype follows them
            or pat[1].dtype != J.indices.dtype
            or not np.array_equal(pat[0], J.indptr)
            or not np.array_equal(pat[1], J.indices)
        ):
            if not _canonical_csc(J):
                return mu_h * I - J
            # only a pattern checked canonical is cached, so a hit above is canonical too
            pat = self._pattern = _union_pattern(I, J)
        _, _, indices, indptr, pos_i, pos_j, cols, mats = pat
        data_i = mu_h * I.data
        dtype = np.result_type(data_i, J.data)
        A = mats.get(dtype.char)
        if A is None:
            A = mats[dtype.char] = J.__class__(
                (np.zeros(indices.size, dtype), indices, indptr), shape=J.shape
            )
        data = A.data
        data.fill(0)
        data[pos_i] = data_i
        data[pos_j] -= J.data
        keep = data != 0
        if keep.all():
            # the one matrix of this dtype, refilled: splu copies it into its factors
            return A
        # scipy.sparse drops an exact 0 from the result: a matrix of its own pattern
        counts = np.bincount(cols[keep], minlength=self.n)
        ptr = np.concatenate([[0], np.cumsum(counts)]).astype(indptr.dtype)
        return J.__class__((data[keep], indices[keep], ptr), shape=J.shape)

    def _validate_jac(self, jac, sparsity):
        t0 = self.t
        y0 = self.y

        if jac is None:
            if sparsity is not None:
                if issparse(sparsity):
                    sparsity = sparsity.tocsc()
                    # upstream casts indices to int32 here for its compiled
                    # group_columns; the vendored pure-Python one needs no cast.
                groups = group_columns(sparsity)
                sparsity = (sparsity, groups)

            def jac_wrapped(t, y, f):
                self.njev += 1
                J, self.jac_factor = num_jac(
                    self.fun_vectorized, t, y, f, self.atol, self.jac_factor, sparsity
                )
                return J

            J = jac_wrapped(t0, y0, self.f)
        elif callable(jac):
            J = jac(t0, y0)
            self.njev = 1
            if issparse(J):
                J = J.tocsc()
                csc_constructor = J.__class__

                def jac_wrapped(t, y, _=None):
                    self.njev += 1
                    # TODO: Use csc_array after spmatrix removed
                    return csc_constructor(jac(t, y), dtype=float)

            else:
                J = np.asarray(J, dtype=float)

                def jac_wrapped(t, y, _=None):
                    self.njev += 1
                    return np.asarray(jac(t, y), dtype=float)

            if J.shape != (self.n, self.n):
                raise ValueError(
                    f"`jac` is expected to have shape {(self.n, self.n)},"
                    f" but actually has {J.shape}."
                )
        else:
            if issparse(jac):
                J = jac.tocsc()
            else:
                J = np.asarray(jac, dtype=float)

            if J.shape != (self.n, self.n):
                raise ValueError(
                    f"`jac` is expected to have shape {(self.n, self.n)},"
                    f" but actually has {J.shape}."
                )
            jac_wrapped = None

        return jac_wrapped, J

    def _step_impl(self):
        t = self.t
        y = self.y
        f = self.f

        max_step = self.max_step
        atol = self.atol
        rtol = self.rtol

        min_step = 10 * np.abs(np.nextafter(t, self.direction * np.inf) - t)
        if self.h_abs > max_step:
            h_abs = max_step
            h_abs_old = None
            error_norm_old = None
        elif self.h_abs < min_step:
            h_abs = min_step
            h_abs_old = None
            error_norm_old = None
        else:
            h_abs = self.h_abs
            h_abs_old = self.h_abs_old
            error_norm_old = self.error_norm_old

        J = self.J
        LU_real = self.LU_real
        LU_complex = self.LU_complex

        current_jac = self.current_jac
        jac = self.jac
        t_jac = self.t_jac  # change 10

        rejected = False
        step_accepted = False
        message = None
        while not step_accepted:
            if h_abs < min_step:
                return False, self.TOO_SMALL_STEP

            h = h_abs * self.direction
            t_new = t + h

            if self.direction * (t_new - self.t_bound) > 0:
                t_new = self.t_bound
            elif (
                self.index2 is not None
                and self.direction * (self.t_bound - t_new) < LAST_STEP_STRETCH * h_abs
            ):
                # change 7e: no sliver step for index-2 rows: stretch to t_bound, or,
                # where that would pass max_step, take half the rest
                if np.abs(self.t_bound - t) <= max_step:
                    t_new = self.t_bound
                else:
                    t_new = t + 0.5 * (self.t_bound - t)

            h = t_new - t
            h_abs = np.abs(h)

            if self.sol is None:
                Z0 = np.zeros((3, y.shape[0]))
            else:
                Z0 = self.sol(t + h * C).T - y

            scale = atol + (np.abs(y) if self.y_mag is None else self.y_mag(t, y)) * rtol
            if self.index2 is not None:
                # change 7b: index-2 variables enter the error norm multiplied by h
                # (Hairer & Wanner 1996 VII.7 pp. 539-540, RADAU5 listing p. 572), i.e.
                # their tolerance scale divided by h; the Newton norm shares the scale
                # because IV.8 p. 121 asks it to be the error estimator's norm
                scale[self.index2] /= h_abs

            converged = False
            while not converged:
                if LU_real is None or LU_complex is None:
                    # change 9: μ/h·M − J filled on a fixed CSC pattern, scipy.sparse's bits
                    LU_real = self.lu(self._iteration_matrix(MU_REAL / h, J))
                    LU_complex = self.lu(self._iteration_matrix(MU_COMPLEX / h, J))

                converged, n_iter, Z, rate, floor = solve_collocation_system(
                    self.fun,
                    t,
                    y,
                    h,
                    Z0,
                    scale,
                    self.newton_tol,
                    LU_real,
                    LU_complex,
                    self.solve_lu,
                    self.mass,
                    self.res_mass,
                )

                if converged and floor and not current_jac:
                    # change 6: an increment at the floor under an older Jacobian may be
                    # small only because that matrix is far stiffer than the problem is:
                    # accepted only once a fresh Jacobian agrees
                    converged = False
                elif converged or current_jac:
                    if not converged:
                        break
                    continue

                J = self.jac(t, y, f)
                current_jac = True
                t_jac = t
                LU_real = None
                LU_complex = None

            if not converged:
                h_abs *= 0.5
                LU_real = None
                LU_complex = None
                continue

            y_new = y + Z[-1]
            ZE = Z.T.dot(E) / h
            if self.mass is not None:
                # change 3 (eq. 8.19a): the error estimate carries M ZE.
                ZE = self.mass * ZE
            error = self.solve_lu(LU_real, f + ZE)
            if self.y_mag is None:
                scale = atol + np.maximum(np.abs(y), np.abs(y_new)) * rtol
            else:  # change 11
                scale = atol + np.maximum(self.y_mag(t, y), self.y_mag(t_new, y_new)) * rtol
            if self.index2 is not None:
                scale[self.index2] /= h_abs  # change 7b, in the error norm too
            error_norm = norm(error / scale)
            safety = 0.9 * (2 * NEWTON_MAXITER + 1) / (2 * NEWTON_MAXITER + n_iter)

            if rejected and error_norm > 1:
                error = self.solve_lu(LU_real, self.fun(t, y + error) + ZE)
                error_norm = norm(error / scale)

            if error_norm > 1:
                factor = predict_factor(h_abs, h_abs_old, error_norm, error_norm_old)
                h_abs *= max(MIN_FACTOR, safety * factor)

                LU_real = None
                LU_complex = None
                rejected = True
            else:
                step_accepted = True

        # change 8: the accepted step's LU pair, kept before the reset below clears it
        lu_accepted = (LU_real, LU_complex)

        recompute_jac = jac is not None and n_iter > 2 and rate > 1e-3
        if (jac is not None and self.jac_max_age is not None
                and abs(t_new - t_jac) >= self.jac_max_age):  # fmt: skip
            recompute_jac = True  # change 10: J too old for a J that moves with t

        factor = predict_factor(h_abs, h_abs_old, error_norm, error_norm_old)
        factor = min(MAX_FACTOR, safety * factor)

        if not recompute_jac and factor < 1.2:
            factor = 1
        else:
            LU_real = None
            LU_complex = None

        f_new = self.fun(t_new, y_new)
        if recompute_jac:
            J = jac(t_new, y_new, f_new)
            current_jac = True
            t_jac = t_new
        elif jac is not None:
            current_jac = False

        self.h_abs_old = self.h_abs
        self.error_norm_old = error_norm

        self.h_abs = h_abs * factor

        self.y_old = y

        self.t = t_new
        self.y = y_new
        self.f = f_new

        self.Z = Z

        self.LU_real = LU_real
        self.LU_complex = LU_complex
        self.current_jac = current_jac
        self.J = J
        self.t_jac = t_jac

        self.t_old = t
        self.sol = self._compute_dense_output()

        if self.sens is not None:
            self._sens_step(t, h, y, Z, *lu_accepted)

        return step_accepted, message

    def _compute_dense_output(self):
        Q = np.dot(self.Z.T, P)
        return RadauDenseOutput(self.t_old, self.t, self.y_old, Q)

    def _dense_output_impl(self):
        return self.sol

    def _sens_init(self, hook, jac):
        """Validate a SensitivityHook and bind its stage Jacobian (change 8)."""
        if not isinstance(hook, SensitivityHook):
            raise TypeError("`sens` must be a SensitivityHook or None.")
        if hook.jac is not None:
            stage_jac = hook.jac
        elif callable(jac):
            stage_jac = jac  # the caller's own Jacobian, not the counted wrapper
        elif self.jac is None:
            constant = self.J  # a constant Jacobian (array or sparse) given as `jac`
            stage_jac = lambda t, y: constant  # noqa: E731
        else:
            raise ValueError(
                "sensitivities need an analytic stage Jacobian: give `jac` (callable or "
                "constant) or SensitivityHook(jac=...); the finite-difference one is not used."
            )
        hook._start(self.t, self.n)
        self._sens_jac = stage_jac
        self._sens_prev = None  # (t_old, h, s_old, Qs) of the previous step: the predictor
        return hook

    def _sens_stage_jac(self, t, y):
        """A stage Jacobian, copied (a callback may refill one buffer) and checked."""
        J = self._sens_jac(t, y)
        if issparse(J):
            J = J.astype(float, copy=True)
            finite = np.all(np.isfinite(J.data))
        else:
            J = np.array(J, dtype=float)
            finite = np.all(np.isfinite(J))
        if J.shape != (self.n, self.n) or not finite:
            raise ValueError(
                f"the stage Jacobian must be finite with shape {(self.n, self.n)}; "
                f"got shape {J.shape}."
            )
        return J

    def _sens_step(self, t, h, y, Z, LU_real, LU_complex):
        """Change 8: sensitivity stages of every parameter after an accepted step.

        Staggered direct corrector (the staggered principle of Caracotsios & Stewart 1985
        (BDF), applied here to Radau IIA): the stages Zs
        (3, n, p) solve the linear collocation system
        M·Zs_i = h·Σ_j a_ij·[J(Y_j)·(s + Zs_j) + f_p(Y_j)], Y_j = y + Z_j, iterated as
        solve_collocation_system iterates Newton (W = T⁻¹Zs, the step's own real and
        complex LU of μ/h·M − J_n, all p columns as one 2-D right-hand side). The iteration
        converges at the rate ‖(μ/h·M − J_n)⁻¹(J(Y_i) − J_n)‖; its fixed point does not
        depend on the LU, which only preconditions it. Where that LU does not converge it
        (a Jacobian far from the stages, or an LU built for another h: upstream reuses a
        pair when the last step is clipped to t_bound), the iteration is retried once with
        a private pair from the last stage's Jacobian at this h, outside the solver's
        caches and counters. Algebraic rows need nothing special (their row is the
        linearised constraint); index-2 rows take change 7b's h-scaled norm. The
        sensitivities do not steer the step (partial error control): the plain
        run's steps are unchanged, bit for bit.
        """
        hook = self.sens
        S = hook.s
        n_p = S.shape[1]
        ch = h * C
        stages = [(t + ch[i], y + Z[i]) for i in range(3)]
        # the solver keeps J for its next step; a callback that refills one buffer must not
        # change it, so its value is restored after the stage calls
        # A non-finite stage Jacobian, or a callback's own exception, is raised on purpose (a
        # broken callback, not an iteration to count), J restored first.
        J_keep = self.J.copy() if self.jac is not None else None
        try:
            Js = [self._sens_stage_jac(ti, yi) for ti, yi in stages]
            fps = [np.array(hook.fp(ti, yi), dtype=float) for ti, yi in stages]  # copies
        finally:
            if J_keep is not None:
                self.J = J_keep
        hook.n_jac += 3
        hook.n_fp += 3
        for fp in fps:
            if fp.shape != (self.n, n_p):
                raise ValueError(f"`fp` must return shape {(self.n, n_p)}; got {fp.shape}.")

        # iteration scale: the state's rtol per row on |s|, a floor at SENS_SCALE_FLOOR of
        # each column's largest entry (a column at 0 everywhere ends on atol)
        rtol = np.broadcast_to(self.rtol, (self.n,))[:, None]
        atol = np.broadcast_to(self.atol, (self.n,))[:, None]
        col = np.max(np.abs(S), axis=0)
        scale = np.maximum(atol + rtol * np.abs(S), SENS_SCALE_FLOOR * col) + np.finfo(float).tiny
        if self.index2 is not None:
            scale[self.index2] /= abs(h)  # change 7b

        if self._sens_prev is None:
            Zs = np.zeros((3, self.n, n_p))
        else:
            # predictor: the previous step's sensitivity polynomial at the new stages
            Zs = _sens_poly(*self._sens_prev, t + ch) - S[None]
        converged, Zs_new = self._sens_iterate(S, Zs, Js, fps, h, scale, LU_real, LU_complex)
        if not converged:
            hook.n_retry += 1
            J3 = Js[2]  # the step-end stage's Jacobian, in the solver's storage
            if issparse(self.I):
                J3 = csc_matrix(J3)
            elif issparse(J3):
                J3 = J3.toarray()
            A_real, A_complex = MU_REAL / h * self.I - J3, MU_COMPLEX / h * self.I - J3
            try:
                if issparse(self.I):
                    LUs = (splu(csc_matrix(A_real)), splu(csc_matrix(A_complex)))
                else:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", LinAlgWarning)  # singular: inf below
                        LUs = (
                            lu_factor(A_real, overwrite_a=True),
                            lu_factor(A_complex, overwrite_a=True),
                        )
            except (RuntimeError, ValueError, np.linalg.LinAlgError):
                LUs = None  # a singular private pair: the step counts a failure
            if LUs is not None:
                Zs = Zs_new if np.all(np.isfinite(Zs_new)) else Zs
                converged, Zs_new = self._sens_iterate(S, Zs, Js, fps, h, scale, *LUs)
        if not converged:
            hook.n_fail += 1
        Zs = Zs_new

        s_new = S + Zs[-1]
        Qs = np.einsum("knp,kl->npl", Zs, P)  # (n, p, 3): Radau's dense output of s
        self._sens_prev = (t, h, S, Qs)
        hook._advance(t, t + h, S, s_new, Qs)

    def _sens_iterate(self, S, Zs, Js, fps, h, scale, LU_real, LU_complex):
        """The linear collocation iteration of _sens_step: (converged, Zs).

        Convergence as Newton's (upstream): rate·dn/(1 − rate) < SENS_TOL, so at least two
        iterations unless the first increment is 0 and passes the residual test. A zero
        increment or a rate ≥ 1 stops it; that iterate is converged only if its collocation
        residual, scaled as change 6 scales it, is within SENS_TOL (an iteration at the
        rounding floor), else it has stalled: a stiff LU makes every increment small without
        the residual being small.
        """
        hook = self.sens
        mass = 1.0 if self.mass is None else self.mass[:, None]
        res_mass = mass if self.res_mass is None else self.res_mass[:, None]
        W = np.einsum("ij,jnp->inp", TI, Zs)
        m_real, m_complex = MU_REAL / h, MU_COMPLEX / h
        dn_old = None
        for _ in range(SENS_MAXITER):
            F = [Js[i] @ (S + Zs[i]) + fps[i] for i in range(3)]
            f_real = TI_REAL[0] * F[0] + TI_REAL[1] * F[1] + TI_REAL[2] * F[2]
            f_real = np.asarray(f_real - m_real * (mass * W[0]))
            f_cplx = TI_COMPLEX[0] * F[0] + TI_COMPLEX[1] * F[1] + TI_COMPLEX[2] * F[2]
            f_cplx = np.asarray(f_cplx - m_complex * (mass * (W[1] + 1j * W[2])))
            res_scale = abs(h) / (scale * res_mass)
            # np.max, not max: a NaN must propagate (a singular factor's solve)
            residual = np.max(
                [
                    norm(f_real * res_scale),
                    norm(f_cplx.real * res_scale),
                    norm(f_cplx.imag * res_scale),
                ]
            )
            if not (np.all(np.isfinite(f_real)) and np.all(np.isfinite(f_cplx))):
                return False, Zs  # overflow: a failure, never a stop of the state run
            try:
                d_real = self.solve_lu(LU_real, f_real.copy())
                d_cplx = self.solve_lu(LU_complex, f_cplx.copy())
            except (ValueError, RuntimeError, np.linalg.LinAlgError):
                return False, Zs  # (lu_solve refuses non-finite data)
            hook.n_iter += 1
            dn = np.max(
                [norm(d_real / scale), norm(d_cplx.real / scale), norm(d_cplx.imag / scale)]
            )
            if not np.isfinite(dn):
                return False, Zs
            rate = None if dn_old is None else dn / dn_old
            if rate is not None and rate >= 1:
                return bool(residual <= SENS_TOL), Zs
            W[0] += d_real
            W[1] += d_cplx.real
            W[2] += d_cplx.imag
            Zs = np.einsum("ij,jnp->inp", T, W)
            if dn == 0:
                # an increment that underflows is no proof under a stiff LU
                return bool(residual <= SENS_TOL), Zs
            if rate is not None and rate / (1 - rate) * dn < SENS_TOL:
                return True, Zs
            dn_old = dn
        return False, Zs

    def sens_dense_output(self):
        """Sensitivities inside the last accepted step, (n, p) or (n, p, k) at k times."""
        if self.sens is None or self._sens_prev is None:
            raise RuntimeError("no sensitivity step has been taken.")
        t_old, h, s_old, Qs = self._sens_prev
        return lambda tq: _sens_poly(t_old, h, s_old, Qs, tq, stack_last=True)


# change 8 constants. The iteration is linear: SENS_TOL is the scaled RMS increment
# that ends it (1e-3; measured on a prototype: 3.7–5.0 iterations a step, no failure in
# ~6,200 steps); SENS_MAXITER bounds it; SENS_SCALE_FLOOR keeps a column's
# scale from collapsing on its zero entries (relative to its largest entry).
SENS_TOL = 1e-3
SENS_MAXITER = 12
SENS_SCALE_FLOOR = 1e-9


def _sens_poly(t_old, h, s_old, Qs, tq, stack_last=False):
    """s at times tq from one step's cubic: (k, n, p), or (n, p, k) with stack_last.

    A scalar tq gives (n, p).
    """
    tq = np.asarray(tq, dtype=float)
    x = (tq - t_old) / h
    powers = np.stack([x, x**2, x**3])  # (3,) or (3, k)
    if tq.ndim == 0:
        return s_old + Qs @ powers
    out = s_old[:, :, None] + np.einsum("npl,lk->npk", Qs, powers)
    return out if stack_last else np.moveaxis(out, -1, 0)


class SensitivityHook:
    """Forward sensitivities s = ∂y/∂p for MassMatrixRadau's ``sens=`` (change 8).

    Parameters
    ----------
    s0 : array_like, shape (n, p)
        ∂y/∂p at t0. Consistency on algebraic rows (g_y·s + g_p = 0 on index-1 rows) is the
        caller's, as it is for y0; an index-2 multiplier's s may start inconsistent and is
        absorbed in the first step, like the multiplier itself.
    fp : callable
        ``fp(t, y)`` → ∂f/∂p, shape (n, p), at a stage; on an algebraic row ∂g/∂p.
    jac : callable, optional
        ``jac(t, y)`` → ∂f/∂y at a stage (dense or sparse). Default: the solver's own
        analytic ``jac`` (a callable, or a constant matrix); required when the solver
        differentiates numerically. Its calls do not count in the solver's ``njev``.
    record : bool, optional
        Keep every step's dense output of s (``dense_output()``); default True.

    One hook may serve several solver runs in turn (the legs of a programme): each run
    starts from the hook's current ``s``, which the caller may reset between runs (a jump
    re-initialisation), and a new run starts a new record. Counters add over runs:
    ``n_steps``, ``n_iter`` (linear iterations), ``n_retry`` (steps whose iteration did not
    converge with the solver's LU pair and was retried with a private one), ``n_fail``
    (steps that did not converge on the retry either; the last iterate is kept),
    ``n_jac`` and ``n_fp`` (stage evaluations). The step size is never touched.
    """

    def __init__(self, s0, fp, jac=None, record=True):
        s0 = np.array(s0, dtype=float)
        if s0.ndim != 2 or s0.shape[1] == 0:
            raise ValueError(f"`s0` must have shape (n, p) with p >= 1; got {s0.shape}.")
        if not np.all(np.isfinite(s0)):
            raise ValueError("`s0` must be finite.")
        if not callable(fp) or (jac is not None and not callable(jac)):
            raise TypeError("`fp` (and `jac`, when given) must be callables (t, y).")
        self.s = s0
        self.fp = fp
        self.jac = jac
        self.record = bool(record)
        self.n_steps = self.n_iter = self.n_retry = self.n_fail = self.n_jac = self.n_fp = 0
        self.ts = []
        self.interpolants = []

    def _start(self, t0, n):
        """A solver run of n states begins at t0: s checked (the caller may have reset it)."""
        s = np.array(self.s, dtype=float)
        if s.ndim != 2 or s.shape[0] != n or s.shape[1] == 0 or not np.all(np.isfinite(s)):
            raise ValueError(
                f"the hook's sensitivities must be finite with shape ({n}, p), p >= 1; "
                f"got {s.shape}."
            )
        self.s = s
        self.ts = [float(t0)]
        self.interpolants = []

    def _advance(self, t_old, t_new, s_old, s_new, Qs):
        """One accepted step: the new s and, if recording, its dense output."""
        self.s = s_new
        self.n_steps += 1
        if self.record:
            n, n_p = s_old.shape
            self.ts.append(float(t_new))
            self.interpolants.append(
                RadauDenseOutput(t_old, t_new, s_old.ravel(), Qs.reshape(n * n_p, 3))
            )

    def dense_output(self):
        """Callable s(t) over the current run's steps: (n, p), or (n, p, k) at k times."""
        if not self.record:
            raise RuntimeError("the hook was built with record=False.")
        if not self.interpolants:
            raise RuntimeError("no sensitivity step recorded in this run.")
        sol = OdeSolution(self.ts, self.interpolants)
        shape = self.s.shape

        def s_of_t(tq):
            out = sol(tq)
            return out.reshape(shape) if np.ndim(tq) == 0 else out.reshape(shape + (-1,))

        return s_of_t


class RadauDenseOutput(DenseOutput):
    def __init__(self, t_old, t, y_old, Q):
        super().__init__(t_old, t)
        self.h = t - t_old
        self.Q = Q
        self.order = Q.shape[1] - 1
        self.y_old = y_old

    def _call_impl(self, t):
        x = (t - self.t_old) / self.h
        if t.ndim == 0:
            p = np.tile(x, self.order + 1)
            p = np.cumprod(p)
        else:
            p = np.tile(x, (self.order + 1, 1))
            p = np.cumprod(p, axis=0)
        # Here we don't multiply by h, not a mistake.
        y = np.dot(self.Q, p)
        if y.ndim == 2:
            y += self.y_old[:, None]
        else:
            y += self.y_old

        return y


def _canonical_csc(A):
    """Whether A's CSC arrays are canonical: indptr from 0 to nnz, non-decreasing, and
    row indices in range and strictly increasing within each column (no duplicates),
    read from the arrays themselves (scipy's has_canonical_format is a cached flag)."""
    n_rows, n_cols = A.shape
    ptr, idx = np.asarray(A.indptr), np.asarray(A.indices)
    if ptr.shape != (n_cols + 1,) or ptr[0] != 0 or ptr[-1] != idx.size:
        return False
    if np.any(np.diff(ptr) < 0) or (idx.size and (idx.min() < 0 or idx.max() >= n_rows)):
        return False
    inner = np.ones(max(idx.size - 1, 0), bool)
    starts = ptr[1:-1]
    starts = starts[(starts > 0) & (starts < idx.size)]
    inner[starts - 1] = False  # a column's first entry may be below the last one's
    return bool(np.all(np.diff(idx)[inner] > 0))


def _union_pattern(I, J):
    """Union CSC pattern of the sparse M and J (change 9): J's pattern (copied, the cache
    key), the union's indices and indptr, the positions of M's and of J's entries in it,
    each union entry's column, and the matrices refilled per dtype (empty here)."""
    n = J.shape[0]
    I = I.tocsc()
    I.sort_indices()

    def keys(A):
        cols = np.repeat(np.arange(n, dtype=np.int64), np.diff(A.indptr))
        return cols * n + A.indices.astype(np.int64)

    k_i, k_j = keys(I), keys(J)
    union = np.union1d(k_i, k_j)
    cols = union // n
    # scipy's index dtype rule for a binary operation: int64 when any input array is wider
    # than int32, else int32
    wide = any(a.dtype.itemsize > 4 for a in (I.indptr, I.indices, J.indptr, J.indices))
    idx_dtype = np.int64 if wide else np.int32
    indices = (union % n).astype(idx_dtype)
    indptr = np.concatenate([[0], np.cumsum(np.bincount(cols, minlength=n))]).astype(idx_dtype)
    pos_i = np.searchsorted(union, k_i)
    pos_j = np.searchsorted(union, k_j)
    return (J.indptr.copy(), J.indices.copy(), indices, indptr, pos_i, pos_j, cols, {})


def _validate_mass(mass, n):
    """Diagonal of M as a float array of shape (n,), every entry finite and > 0, or None."""
    if mass is None:
        return None
    mass = np.asarray(mass, dtype=float)
    if mass.ndim == 0:
        mass = np.full(n, float(mass))
    if mass.shape != (n,):
        raise ValueError(f"`mass` must be the diagonal of M, shape {(n,)}; got {mass.shape}.")
    if not np.all(np.isfinite(mass)) or np.any(mass < 0):
        # negative c would change the stability region; c = 0 is an algebraic row,
        # accepted only with its DAE index (`_validate_index`)
        raise ValueError("every entry of `mass` must be finite and >= 0.")
    return mass


def _validate_index(index, mass, n):
    """Per-row DAE index (0 differential, 1 or 2 algebraic) as an int array, or None.

    An algebraic row is exactly a row with c = 0: index > 0 where c = 0 and 0 where c > 0
    (the per-row ``algebraic`` integer, RADAU5's NIND1/NIND2). A c = 0 row without an
    index is refused: its error scaling depends on it.
    """
    if index is None:
        if mass is not None and np.any(mass == 0):
            raise ValueError(
                "a `mass` entry c = 0 is an algebraic row: give `index` (1 or 2 on those "
                "rows, 0 elsewhere)."
            )
        return None
    raw = np.asarray(index)
    if raw.shape != (n,):
        raise ValueError(f"`index` must have shape {(n,)}; got {raw.shape}.")
    if raw.dtype.kind not in "iuf" or not np.all(np.mod(raw, 1) == 0):
        raise ValueError("`index` entries must be integers 0, 1 or 2.")
    index = raw.astype(int)
    if np.any((index < 0) | (index > 2)):
        raise ValueError("`index` entries must be 0, 1 or 2 (index 3 is not supported).")
    zero_mass = np.zeros(n, bool) if mass is None else mass == 0
    if np.any((index > 0) != zero_mass):
        raise ValueError(
            "`index` must be > 0 exactly on the rows where `mass` is 0 (algebraic rows) "
            "and 0 where `mass` > 0."
        )
    return index
