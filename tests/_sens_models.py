"""Stand-alone models for the forward-sensitivity tests of the integrator.

Purpose: accuracy cases of the sensitivities (the current's derivatives with respect to the
model's parameters), run with the integrator's own ``SensitivityHook``.
Inputs: a case name of CASES. Outputs: ``simulate`` (current and, with ``sens=True``, its
derivatives at the output times) and ``fd_columns`` (central differences of whole runs, the
reference). Three stand-alone models carry the structures the sensitivities must handle:

- ``bv``: planar CV, O + e⁻ ⇌ R Butler–Volmer at node 0 of an expanding box mesh,
  M = diag(volumes); keys E0, ln k0, α, ln D (sparse Jacobian);
- ``nernst``: the same mesh with the exact Nernst condition as an index-2 multiplier row
  (g = c_O(0) − θ(E)·c_R(0), the flux r an algebraic state, M = 0); keys E0, ln D;
- ``layer_ru`` / ``layer_ru_stair``: a Langmuir BV layer behind R_u at C_dl = 0 (E_eff an
  index-1 algebraic row) on a CV and on a 5 mV staircase (E_eff and its sensitivity
  re-solved at every jump); keys E0, ln k_s, α, ln R_u.
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import csc_matrix

from echemlab.integrators import MassMatrixRadau, SensitivityHook

F = 96485.33212
F_RT = F / (8.314462618 * 298.15)  # 1/V at 25 °C


class Mesh:
    """Expanding box mesh at x = 0: node volumes and interface conductances (per m²)."""

    def __init__(self, n=60, dx0=2e-7, ratio=1.12):
        dx = dx0 * ratio ** np.arange(n)
        x = np.concatenate([[0.0], np.cumsum(dx)])
        self.n = n  # unknown nodes 0..n-1, node n held at bulk
        self.vol = np.empty(n)
        self.vol[0] = 0.5 * dx[0]
        self.vol[1:] = 0.5 * (dx[:-1] + dx[1:])
        self.g = 1.0 / np.diff(x)  # interface k between node k and k+1


class SolutionModel:
    """Planar O/R on Mesh; node-0 law "bv" (flux) or "nernst" (index-2 multiplier)."""

    def __init__(self, law, c_bulk=1.0, area=1e-6, wave=(0.3, -0.3, 0.1)):
        self.law, self.p = law, {}
        self.m = Mesh()
        self.c_b, self.area = c_bulk, area
        self.E1, self.E2, self.v = wave
        self.t_v = abs(self.E1 - self.E2) / self.v
        n = self.m.n
        extra = 1 if law == "nernst" else 0
        self.n_y = 2 * n + extra
        self.mass = np.concatenate([self.m.vol, self.m.vol, np.zeros(extra)])
        self.index = np.zeros(self.n_y, int)
        if extra:
            self.index[-1] = 2
        self.keys = ("E0", "lnk0", "alpha", "lnD") if law == "bv" else ("E0", "lnD")
        # diffusion operator per unit D (both species), constant
        L = np.zeros((n, n))
        g = self.m.g
        for i in range(n):
            L[i, i] -= g[i]
            if i + 1 < n:
                L[i, i + 1] += g[i]
            if i > 0:
                L[i, i - 1] += g[i - 1]
                L[i, i] -= g[i - 1]
        self.L = np.zeros((self.n_y, self.n_y))
        self.L[:n, :n] = L
        self.L[n : 2 * n, n : 2 * n] = L
        self.src = np.zeros(self.n_y)
        self.src[n - 1] = g[n - 1] * c_bulk  # O held at bulk beyond the last node

    def E(self, t):
        """Applied potential of the CV (two legs, vertex at t_v)."""
        return self.E1 - self.v * t if t <= self.t_v else self.E2 + self.v * (t - self.t_v)

    def legs(self):
        """(t0, t1) of the programme's legs."""
        return [(0.0, self.t_v), (self.t_v, 2 * self.t_v)]

    def y0(self, p=None):
        """O-only bulk at rest; multiplier 0 (inconsistent, index 2)."""
        n = self.m.n
        return np.concatenate([np.full(n, self.c_b), np.zeros(n), np.zeros(self.n_y - 2 * n)])

    def _rates(self, t, p):
        eta = self.E(t) - p["E0"]
        a, k0 = p["alpha"], np.exp(p["lnk0"])
        return eta, a, k0, np.exp(-a * F_RT * eta), np.exp((1 - a) * F_RT * eta)

    def flux(self, t, y, p):
        """BV reduction flux at x = 0, mol m⁻² s⁻¹, or the multiplier r."""
        if self.law == "nernst":
            return y[-1]
        _, _, k0, ef, eb = self._rates(t, p)
        return k0 * (ef * y[0] - eb * y[self.m.n])

    def diffusion(self, y, p):
        """The transport part of f (linear in D)."""
        return np.exp(p["lnD"]) * (self.L @ y + self.src)

    def rhs(self, t, y, p):
        """M y' = f(t, y)."""
        n = self.m.n
        f = self.diffusion(y, p)
        j = self.flux(t, y, p)
        f[0] -= j
        f[n] += j
        if self.law == "nernst":
            f[-1] = y[0] - np.exp(F_RT * (self.E(t) - p["E0"])) * y[n]
        return f

    def jac(self, t, y, p):
        """Analytic ∂f/∂y (sparse)."""
        n = self.m.n
        J = np.exp(p["lnD"]) * self.L
        if self.law == "nernst":
            J[0, -1] -= 1.0
            J[n, -1] += 1.0
            J[-1, 0], J[-1, n] = 1.0, -np.exp(F_RT * (self.E(t) - p["E0"]))
        else:
            _, _, k0, ef, eb = self._rates(t, p)
            J[0, 0] -= k0 * ef
            J[0, n] += k0 * eb
            J[n, 0] += k0 * ef
            J[n, n] -= k0 * eb
        return csc_matrix(J)

    def _flux_p(self, t, y, p):
        """∂(BV flux)/∂(E0, ln k0, α)."""
        n = self.m.n
        eta, a, k0, ef, eb = self._rates(t, p)
        return {
            "E0": k0 * F_RT * (a * ef * y[0] + (1 - a) * eb * y[n]),
            "lnk0": self.flux(t, y, p),
            "alpha": k0 * F_RT * eta * (-ef * y[0] + eb * y[n]),
        }

    def fp(self, t, y, p):
        """Analytic ∂f/∂p, shape (n_y, n_p) in self.keys order."""
        n = self.m.n
        out = np.zeros((self.n_y, len(self.keys)))
        if self.law == "nernst":
            out[-1, 0] = F_RT * np.exp(F_RT * (self.E(t) - p["E0"])) * y[n]  # ∂g/∂E0
            out[:, 1] = self.diffusion(y, p)
            out[-1, 1] = 0.0
            return out
        dj = self._flux_p(t, y, p)
        for r, key in enumerate(self.keys):
            if key == "lnD":
                out[:, r] = self.diffusion(y, p)
            else:
                out[0, r] -= dj[key]
                out[n, r] += dj[key]
        return out

    def current(self, t, y, p):
        """Anodic current, A."""
        return -F * self.area * self.flux(t, y, p)

    def dcurrent(self, t, y, s, p):
        """d(current)/dp from s (n_y, n_p) and ∂i/∂p."""
        n = self.m.n
        if self.law == "nernst":
            return -F * self.area * s[-1]
        _, _, k0, ef, eb = self._rates(t, p)
        dj = self._flux_p(t, y, p)
        jp = np.array([dj["E0"], dj["lnk0"], dj["alpha"], 0.0])
        return -F * self.area * (k0 * ef * s[0] - k0 * eb * s[n] + jp)

    def s0(self, p):
        """∂y0/∂p: the O-only bulk does not move with any key."""
        return np.zeros((self.n_y, len(self.keys)))

    def atol(self, rtol):
        """Concentrations ~1 mol m⁻³; the multiplier in mol m⁻² s⁻¹ ~1e-5."""
        return np.full(self.n_y, rtol)

    def reinit(self, t, y, s, p):
        """Nothing jumps on a CV."""
        return y, s


class LayerRu:
    """Langmuir BV layer behind R_u at C_dl = 0: y = (θ_O, E_eff), E_eff index 1.

    θ' = −r, r = k_s[e^{−αfη}θ − e^{(1−α)fη}(1 − θ)], η = E_eff − E0; current
    i = −F A Γ r (anodic +); row g = (E − E_eff)/R_u − i = 0.
    """

    keys = ("E0", "lnks", "alpha", "lnRu")

    def __init__(self, stair=None, Gamma=1e-6, area=1e-5, wave=(0.3, -0.3, 0.1)):
        self.p = {}
        self.G, self.area = Gamma, area
        self.E1, self.E2, self.v = wave
        self.t_v = abs(self.E1 - self.E2) / self.v
        self.stair = stair  # step height, V (None: the ramp)
        self.n_y = 2
        self.mass = np.array([1.0, 0.0])
        self.index = np.array([0, 1])
        self._hold = None

    def legs(self):
        """Ramp: 2 legs; staircase: one constant leg per step."""
        if self.stair is None:
            return [(0.0, self.t_v), (self.t_v, 2 * self.t_v)]
        dt = self.stair / self.v
        k = int(round(2 * self.t_v / dt))
        return [(i * dt, (i + 1) * dt) for i in range(k)]

    def ramp(self, t):
        """The ramp the staircase follows."""
        return self.E1 - self.v * t if t <= self.t_v else self.E2 + self.v * (t - self.t_v)

    def set_leg(self, ta, tb):
        """Hold of a staircase leg: the ramp's value at the leg's end."""
        self._hold = self.ramp(tb) if self.stair is not None else None

    def E(self, t):
        """Applied potential (ramp, or the current leg's hold)."""
        return self.ramp(t) if self._hold is None else self._hold

    def _rates(self, th, Ee, p):
        eta = Ee - p["E0"]
        a, ks = p["alpha"], np.exp(p["lnks"])
        ef, eb = np.exp(-a * F_RT * eta), np.exp((1 - a) * F_RT * eta)
        return ks * (ef * th - eb * (1 - th)), ks, a, eta, ef, eb

    def rhs(self, t, y, p):
        """M y' = f: θ' = −r; 0 = (E − E_eff)/R_u − i."""
        th, Ee = y
        r = self._rates(th, Ee, p)[0]
        i = -F * self.area * self.G * r
        return np.array([-r, (self.E(t) - Ee) / np.exp(p["lnRu"]) - i])

    def jac(self, t, y, p):
        """Analytic ∂f/∂y (dense)."""
        th, Ee = y
        _, ks, a, _, ef, eb = self._rates(th, Ee, p)
        r_th = ks * (ef + eb)
        r_E = ks * F_RT * (-a * ef * th - (1 - a) * eb * (1 - th))
        k = F * self.area * self.G
        return np.array([[-r_th, -r_E], [k * r_th, -1.0 / np.exp(p["lnRu"]) + k * r_E]])

    def fp(self, t, y, p):
        """Analytic ∂f/∂p, shape (2, 4)."""
        th, Ee = y
        r, ks, a, eta, ef, eb = self._rates(th, Ee, p)
        k = F * self.area * self.G
        r_p = np.array(
            [
                -ks * F_RT * (-a * ef * th - (1 - a) * eb * (1 - th)),  # ∂r/∂E0 = −∂r/∂E_eff
                r,
                ks * F_RT * eta * (-ef * th + eb * (1 - th)),
                0.0,
            ]
        )
        out = np.array([-r_p, k * r_p])
        out[1, 3] -= (self.E(t) - Ee) / np.exp(p["lnRu"])  # ∂/∂ln R_u of (E − E_eff)/R_u
        return out

    def current(self, t, y, p):
        """i = (E − E_eff)/R_u."""
        return (self.E(t) - y[1]) / np.exp(p["lnRu"])

    def dcurrent(self, t, y, s, p):
        """di/dp = −s_E/R_u − (E − E_eff)/R_u·[ln R_u]."""
        Ru = np.exp(p["lnRu"])
        out = -s[1] / Ru
        out[3] -= (self.E(t) - y[1]) / Ru
        return out

    def y0(self, p=None):
        """θ at rest at E1 and E_eff from the row."""
        p = self.p if p is None else p
        th = 1.0 / (1.0 + np.exp(-F_RT * (self.E1 - p["E0"])))
        self._hold = None
        return self._root(0.0, np.array([th, self.E1]), p)

    def _root(self, t, y, p):
        """E_eff on the row at fixed θ (Newton)."""
        y = y.copy()
        for _ in range(60):
            step = self.rhs(t, y, p)[1] / self.jac(t, y, p)[1, 1]
            y[1] -= step
            if abs(step) < 1e-15:
                break
        return y

    def s0(self, p):
        """∂y0/∂p by central differences of y0 (the state rebuilt at p ± 1e-6)."""
        out = np.zeros((2, 4))
        for r, key in enumerate(self.keys):
            pp, pm = dict(p), dict(p)
            pp[key] += 1e-6
            pm[key] -= 1e-6
            out[:, r] = (self.y0(pp) - self.y0(pm)) / 2e-6
        self._hold = None
        return out

    def atol(self, rtol):
        """θ is O(1); E_eff in units of RT/F."""
        return np.array([rtol, rtol / F_RT])

    def reinit(self, t, y, s, p):
        """At a leg start: E_eff re-solved at fixed θ; s_E = −(g_θ s_θ + g_p)/g_E."""
        y = self._root(t, y, p)
        if s is None:
            return y, None
        J = self.jac(t, y, p)
        s = s.copy()
        s[1] = -(J[1, 0] * s[0] + self.fp(t, y, p)[1]) / J[1, 1]
        return y, s


CASES = {
    "bv": (
        lambda: SolutionModel("bv"),
        {"E0": 0.0, "lnk0": np.log(1e-4), "alpha": 0.5, "lnD": np.log(1e-9)},
    ),
    "nernst": (lambda: SolutionModel("nernst"), {"E0": 0.0, "lnD": np.log(1e-9)}),
    "layer_ru": (
        lambda: LayerRu(),
        {"E0": 0.0, "lnks": np.log(10.0), "alpha": 0.5, "lnRu": np.log(1e4)},
    ),
    "layer_ru_stair": (
        lambda: LayerRu(stair=0.005),
        {"E0": 0.0, "lnks": np.log(10.0), "alpha": 0.5, "lnRu": np.log(1e4)},
    ),
}


def output_times(model):
    """The output times of the cases: 241 on a CV; each leg's end (minus 1e-9 leg) on a stair."""
    if isinstance(model, LayerRu) and model.stair is not None:
        legs = model.legs()
        ends = np.array([b for _, b in legs]) - 1e-9 * (legs[0][1] - legs[0][0])
        return np.concatenate([[0.0], ends])
    return np.linspace(0.0, 2 * model.t_v, 241)


def simulate(model, p, t_out, rtol=1e-8, sens=False):
    """Leg by leg: (current at t_out, d current/dp (n_p, len) or None, summed counts)."""
    model.p = dict(p)
    y = model.y0(p)
    s = model.s0(p) if sens else None
    i_out = np.full(t_out.size, np.nan)
    di_out = np.full((len(model.keys), t_out.size), np.nan) if sens else None
    counts = dict(nfev=0, njev=0, nlu=0, steps=0, n_iter=0, n_retry=0, n_fail=0)
    jac = lambda t, yy: model.jac(t, yy, p)  # noqa: E731
    index = model.index if model.index.any() else None
    for k, (ta, tb) in enumerate(model.legs()):
        if hasattr(model, "set_leg"):
            model.set_leg(ta, tb)
        y, s = model.reinit(ta, y, s, p)
        hook = SensitivityHook(s, lambda t, yy: model.fp(t, yy, p)) if sens else None
        sol = solve_ivp(
            lambda t, yy: model.rhs(t, yy, p), (ta, tb), y, method=MassMatrixRadau,
            dense_output=True, rtol=rtol, atol=model.atol(rtol), jac=jac, mass=model.mass,
            index=index, sens=hook,
        )  # fmt: skip
        assert sol.success, sol.message
        mine = (t_out > ta) & (t_out <= tb) if k else (t_out <= tb)
        idx = np.nonzero(mine)[0]
        if k == 0 and idx.size and t_out[idx[0]] == ta:
            i_out[idx[0]] = model.current(ta, y, p)
            if sens:
                di_out[:, idx[0]] = model.dcurrent(ta, y, s, p)
            idx = idx[1:]
        if idx.size:
            ys = sol.sol(t_out[idx])
            ss = hook.dense_output()(t_out[idx]) if sens else None
            for col, j in enumerate(idx):
                i_out[j] = model.current(t_out[j], ys[:, col], p)
                if sens:
                    di_out[:, j] = model.dcurrent(t_out[j], ys[:, col], ss[:, :, col], p)
        y = sol.y[:, -1]
        if sens:
            s = hook.s
            counts["n_iter"] += hook.n_iter
            counts["n_retry"] += hook.n_retry
            counts["n_fail"] += hook.n_fail
        counts["nfev"] += sol.nfev
        counts["njev"] += sol.njev
        counts["nlu"] += sol.nlu
        counts["steps"] += sol.t.size - 1
    return i_out, di_out, counts


def fd_columns(model, p, t_out, rtol, rel):
    """Central differences of the current over whole runs, (n_p, len): the reference."""
    cols = []
    for key in model.keys:
        d = rel if key == "E0" else rel * max(1.0, abs(p[key]))
        pp, pm = dict(p), dict(p)
        pp[key] += d
        pm[key] -= d
        cols.append((simulate(model, pp, t_out, rtol)[0] - simulate(model, pm, t_out, rtol)[0]))
        cols[-1] /= 2 * d
    return np.array(cols)
