"""
Guards on upstream SciPy internals that echem-lab reads.

surface.py differentiates SciPy's Radau dense output through its non-public layout (Q, h,
t_old): surface._dense_derivative, still read by the kinetic-layer and ohmic-layer paths
(_kinetic_layer, _ohmic_layer). These guards must pass; if a SciPy release changes that
layout, they fail and name what to rewrite (pyproject caps scipy below the next major). The
upstream guard stays until the last path that reads upstream Radau's Q, h retires; the
vendored copy's guard stays with the copy.

This file also used to hold the sentinels for Soft Potato bugs echem-lab worked around
(softpotato#130 EC and radial unequal D, #131 default mesh), xfail(strict) on plain Soft
Potato 3.4.2. They were removed together with Soft Potato's runtime dependency: the
workarounds lived in engine.py's Soft Potato path (now tests/softpotato_live.py), and the
physics they guarded is covered by closed-form tests of the simulator itself.
"""

import pytest


def test_scipy_radau_dense_output_layout_guard():
    """surface._dense_derivative against the exact slope of y' = -2y + 3cos(3t).

    Relies on RadauDenseOutput being y_old + Q·[x, x², x³], x = (t - t_old)/h, and on
    OdeSolution.ts / .interpolants. A SciPy change there must fail here, not silently
    corrupt every kinetic surface current (pyproject caps scipy below the next major).
    """
    import numpy as np
    from scipy.integrate import solve_ivp

    from echemlab import surface

    def exact(t):
        """Solution with y(0) = 0 and its derivative."""
        y = (6 * np.cos(3 * t) + 9 * np.sin(3 * t) - 6 * np.exp(-2 * t)) / 13
        return y, -2 * y + 3 * np.cos(3 * t)

    sol = solve_ivp(
        lambda t, y: -2 * y + 3 * np.cos(3 * t),
        (0.0, 4.0),
        [0.0],
        method="Radau",
        rtol=1e-11,
        atol=1e-13,
        dense_output=True,
    )
    assert sol.success
    pieces = sol.sol.interpolants
    assert all(hasattr(p, a) for p in pieces for a in ("Q", "h", "t_old", "y_old"))
    t = np.linspace(0.0, 4.0, 997)
    slope = surface._dense_derivative(sol.sol, t, np.array([3.0]))[0]
    _, dy = exact(t)
    assert np.max(np.abs(slope - dy)) < 1e-6 * np.max(np.abs(dy))


@pytest.mark.parametrize("c", [None, 1e-3])
def test_vendored_radau_dense_output_layout_guard(c):
    """The same guard on echemlab.integrators.MassMatrixRadau, the vendored Radau.

    Kept beside the upstream guard above, which stays until the last upstream-Radau path
    retires. The vendored copy must keep upstream's dense-output layout so
    surface._dense_derivative reads it unchanged; with M = c (the ODE written as
    c·y' = c·(-2y + 3cos 3t)) the interpolant is still of y, so the slope is still y'.
    """
    import numpy as np
    from scipy.integrate import solve_ivp

    from echemlab import surface
    from echemlab.integrators import MassMatrixRadau, RadauDenseOutput

    def exact(t):
        """Solution with y(0) = 0 and its derivative."""
        y = (6 * np.cos(3 * t) + 9 * np.sin(3 * t) - 6 * np.exp(-2 * t)) / 13
        return y, -2 * y + 3 * np.cos(3 * t)

    m = 1.0 if c is None else c
    calls = [0]

    def rhs(t, y):
        """m·(-2y + 3cos 3t), raising after 200k calls so a broken M fails, not hangs."""
        calls[0] += 1
        if calls[0] > 200_000:
            raise RuntimeError("the vendored Radau stalled")
        return m * (-2 * y + 3 * np.cos(3 * t))

    sol = solve_ivp(
        rhs,
        (0.0, 4.0),
        [0.0],
        method=MassMatrixRadau,
        mass=c,
        rtol=1e-11,
        atol=1e-13,
        dense_output=True,
    )
    assert sol.success
    pieces = sol.sol.interpolants
    assert all(isinstance(p, RadauDenseOutput) for p in pieces)
    assert all(hasattr(p, a) for p in pieces for a in ("Q", "h", "t_old", "y_old"))
    assert all(p.Q.shape == (1, 3) for p in pieces)
    t = np.linspace(0.0, 4.0, 997)
    slope = surface._dense_derivative(sol.sol, t, np.array([3.0]))[0]
    y, dy = exact(t)
    assert np.max(np.abs(sol.sol(t)[0] - y)) < 1e-9
    assert np.max(np.abs(slope - dy)) < 1e-6 * np.max(np.abs(dy))


def test_scipy_bdf_dense_output_layout_guard():
    """surface._dense_derivative on a BDF solve against the exact slope of y' = -2y + 3cos(3t).

    Relies on BdfDenseOutput being D0 + Σ_k D_k·Π_{j<k} (t - t_shift_j)/denom_j with `order`,
    `t_shift`, `denom`, `D`, `t_old`, `t` (SciPy 1.15-1.18), which _bdf_dense_derivative
    differentiates for a CPE behind R_u. A renamed field
    must fail here by name, a changed meaning by the slope (measured 6.4e-10 of the peak).
    """
    import numpy as np
    from scipy.integrate import solve_ivp

    from echemlab import surface

    def exact(t):
        """Solution with y(0) = 0 and its derivative."""
        y = (6 * np.cos(3 * t) + 9 * np.sin(3 * t) - 6 * np.exp(-2 * t)) / 13
        return y, -2 * y + 3 * np.cos(3 * t)

    sol = solve_ivp(
        lambda t, y: -2 * y + 3 * np.cos(3 * t),
        (0.0, 4.0),
        [0.0],
        method="BDF",
        rtol=1e-11,
        atol=1e-13,
        dense_output=True,
    )
    assert sol.success
    pieces = sol.sol.interpolants
    fields = ("order", "t_shift", "denom", "D", "t_old", "t")
    assert all(hasattr(p, a) for p in pieces for a in fields)
    assert max(p.order for p in pieces) >= 3  # the product rule beyond the secant is used
    t = np.linspace(0.0, 4.0, 997)
    slope = surface._dense_derivative(sol.sol, t, np.array([3.0]))[0]
    _, dy = exact(t)
    assert np.max(np.abs(slope - dy)) < 1e-7 * np.max(np.abs(dy))
