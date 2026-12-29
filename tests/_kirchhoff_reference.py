"""Independent method of lines behind R_u on a given mesh, for the Kirchhoff row.

Written apart from solution.py (no import of its closures): E + Ox + e ⇌ Red, Butler–Volmer
at the surface, planar diffusion on the node positions `x` with box1 weights (exact half
sums of h as volumes, D/h as face conductances: the discretisation solution.simulate runs
with `_metric_scheme="box1"`), last node held at the bulk. Behind R_u:
- C_dl > 0: E_eff a state, C·dE_eff/dt = (E - E_eff)/R_u - i_F (an ODE);
- C_dl = 0: E_eff eliminated by brentq on (E - E_eff)/R_u = i_F(E_eff) at every right-hand
  side (the state-space reference, option B).
Radau with a finite-difference Jacobian on the known sparsity. Same mesh and weights as
the core's box1 run, so the two differ by time integration only: the row-level test of
Rows F4 (C_dl = 0, 1e-6 of i_p) and F5 (small C_dl, 1e-5 of i_p).

Inputs: mesh x (m), D (m²/s), bulk Ox (mol/m³), k0 (m/s), α, E0 (V), n = 1, area (m²),
R_u (Ω), C_dl (F), a CV/LSV/CA programme as legs (t0, t1, E0, slope), output times.
Outputs: total current (A) and E_eff (V) at the output times.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

FARADAY = 96485.33212
F_RT = FARADAY / (8.314462618 * 298.15)


def legs_of_cv(
    e_start: float, e_vertex: float, v: float
) -> list[tuple[float, float, float, float]]:
    """(t0, t1, E at t0, dE/dt) of a one-cycle CV."""
    t_leg = abs(e_vertex - e_start) / v
    s = np.sign(e_vertex - e_start) * v
    return [(0.0, t_leg, e_start, s), (t_leg, 2 * t_leg, e_vertex, -s)]


def run(x, D, c_bulk, k0, alpha, e0, area, r_u, cdl, legs, times, e_rest, rtol=1e-11):
    """Total current (A) and E_eff (V) at `times`; E_eff(0) = e_rest (C_dl > 0)."""
    n = len(x)
    h = np.diff(x)
    vol = np.concatenate([[h[0] / 2], (h[:-1] + h[1:]) / 2, [h[-1] / 2]])
    cond = [d / h for d in D]  # per species, m/s

    def rate(e, co, cr):
        """Reduction rate (mol m⁻² s⁻¹) and its E-derivative."""
        a = np.exp(-alpha * F_RT * (e - e0))
        b = np.exp((1 - alpha) * F_RT * (e - e0))
        return k0 * (a * co - b * cr), k0 * F_RT * (-alpha * a * co - (1 - alpha) * b * cr)

    def i_f(e, co, cr):
        """Faradaic current (A, anodic > 0)."""
        return -FARADAY * area * rate(e, co, cr)[0]

    def e_root(e_app, co, cr):
        """State-space E_eff: brentq on a bracket widened until it changes sign."""
        g = lambda e: (e_app - e) / r_u - i_f(e, co, cr)  # noqa: E731
        w = 1e-3
        while g(e_app - w) * g(e_app + w) > 0:
            w *= 2
        return brentq(g, e_app - w, e_app + w, xtol=1e-15, rtol=1e-15, maxiter=500)

    ode = cdl > 0

    def unpack(y):
        return y[:n], y[n : 2 * n]

    def rhs(t, y, ea, ta, s):
        co, cr = unpack(y)
        e_app = ea + s * (t - ta)
        e = y[-1] if ode else e_root(e_app, co[0], cr[0])
        r = rate(e, co[0], cr[0])[0]
        out = np.zeros_like(y)
        for c, d, k, sign in ((co, out[:n], 0, -1.0), (cr, out[n : 2 * n], 1, 1.0)):
            f = cond[k] * np.diff(c)  # into node j from j + 1
            d[:-1] += f
            d[1:] -= f
            d[0] += sign * r
            d /= vol
            d[-1] = 0.0
        if ode:
            out[-1] = ((e_app - e) / r_u - i_f(e, co[0], cr[0])) / cdl
        return out

    m = 2 * n + (1 if ode else 0)
    pat = sparse.lil_matrix((m, m))
    for off in (0, n):
        for j in range(n):
            for k in (j - 1, j, j + 1):
                if 0 <= k < n:
                    pat[off + j, off + k] = 1
    for a in (0, n, m - 1):
        for b in (0, n, m - 1):
            pat[a, b] = 1
    y = np.concatenate([np.full(n, c_bulk), np.zeros(n), [e_rest] if ode else []])
    cur = np.empty(len(times))
    eeff = np.empty(len(times))
    for k, (t0, t1, ea, s) in enumerate(legs):
        first = k == 0
        sel = (times >= t0) & (times <= t1) if first else (times > t0) & (times <= t1)
        ask = np.union1d(times[sel], [t1])
        sol = solve_ivp(rhs, (t0, t1), y, method="Radau", t_eval=ask, args=(ea, t0, s),
                        rtol=rtol, atol=1e-14, jac_sparsity=pat.tocsr())  # fmt: skip
        assert sol.success, sol.message
        keep = np.isin(ask, times[sel])
        for j, (tj, yj) in enumerate(zip(sol.t[keep], sol.y[:, keep].T)):
            co, cr = unpack(yj)
            e_app = ea + s * (tj - t0)
            e = yj[-1] if ode else e_root(e_app, co[0], cr[0])
            idx = np.flatnonzero(sel)[j]
            cur[idx] = (e_app - e) / r_u  # Kirchhoff: the total current through R_u
            eeff[idx] = e
        y = sol.y[:, -1]
    return cur, eeff
