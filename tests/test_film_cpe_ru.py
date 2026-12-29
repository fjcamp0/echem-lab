"""A CPE behind a finite R_u on the three film paths, against a reference written here.

Covers the film half of the CPE-behind-R_u checks: every
test in `test_cpe_ru.py` is a limit (R_u → 0, where dE_eff/dt = dE/dt, or α → 1, where the
branches carry ~1e-6 of the charge), so a mutation driving the CPE branches with dE/dt
instead of dE_eff/dt was caught on the films only by the Jacobian-vs-FD tests, as an
inconsistency. Here R_u = 500 Ω drops 27–38 mV and α = 0.8, and the current of `simulate`
is compared with an independent solution of the same circuit:

- the film on its own uniform grid of absolute fractions θ (finite volumes, face D at the
  mean θ, D(θ)/D(½) = r^-(θ − ½), the exponential law), not the engine's deviation u on its
  graded grid;
- its boundary value from the Nernst equation, or from the Butler–Volmer flux balance on the
  half cell solved by brentq, at E_eff (k_s 1 s⁻¹: κ = k_s·τ ≈ 1.3 against w = 5, so the
  boundary is off equilibrium; at k_s 1e4, κ ≈ 1.3e4, it is Nernstian and the case equals the
  Nernstian film's to three digits);
- E_eff and the branch currents as states, Kirchhoff on the node:
  (E − E_eff)/R_u = C_∞·dE_eff/dt + i_F + Σ i_b, di_b/dt = w_b·dE_eff/dt − λ_b·i_b.

Only the ladder's nodes (w_b, λ_b, C_∞ from `surface.cpe_ladder`) are shared: the ladder
itself is checked against the Mittag-Leffler ramp in `test_cpe_ru.py`; what is checked here
is its coupling through R_u. Tolerance 5e-4 of i_max: the bound `test_ohmic_film.py` already
sets for the film behind R_u against its reference (the film grid's own error, 2.4e-4 at
w = 25; a converged reference measured 1.2e-4–2.6e-4 on these paths with C_dl or a CPE),
not fitted to this comparison. The reference itself is converged: N = 1600 cells moves the
error by < 2e-6. The mutation (branches driven by dE/dt) puts simulate 2.7e-3 (film, kinetic
film) and 3.8e-3 (D(θ) film) of i_max off this reference, 5–8× TOL.
"""

import math

import numpy as np
import pytest
from scipy import sparse
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from echemlab import solution, surface
from echemlab.params import Waveform
from echemlab.surface import FARADAY, GAS_CONSTANT, SurfaceCouple, SurfaceModel

T = 298.15
f = FARADAY / (GAS_CONSTANT * T)
AREA = 1e-5  # m², 10 mm²
GAMMA = 1e-8  # mol cm⁻²
RU = 500.0  # Ω: a 30–40 mV drop at the peaks
Q, ALPHA = 1e-5, 0.8  # F s^(α−1)
V = 0.1
W = 5.0  # w = f·v·τ
WAVE = Waveform("CV", E_start=-0.4, E_vertex=0.4, scan_rate_V_s=V)
TOL = 5e-4  # of i_max: the film grid's error bound (module docstring)
N_REF = 400  # reference cells: N = 1600 moves the error by < 2e-6
CASES = {
    "film": SurfaceModel(Gamma_mol_cm2=GAMMA, tau_film_s=W / (f * V), Ru_ohm=RU),
    "kinetic film, k_s 1": SurfaceModel(
        couples=(SurfaceCouple(ks_s=1.0),), Gamma_mol_cm2=GAMMA, tau_film_s=W / (f * V), Ru_ohm=RU
    ),
    "D(θ) film, r 10": SurfaceModel(
        Gamma_mol_cm2=GAMMA, tau_film_s=W / (f * V), tau_ratio=10.0, Ru_ohm=RU
    ),
}
PATH = {  # the old path of each case still there (routing off; the core takes
    # them): the single-τ films' old paths were retired
    "D(θ) film, r 10": "_ohmic_transport_film",
}
ROUTES = [
    pytest.param(name, routed, id=f"{name}-{'core' if routed else 'old path'}")
    for name in CASES
    for routed in (True, False)
    if routed or name in PATH
]


def _reference(model: SurfaceModel, t: np.ndarray, ladder: surface.CPELadder) -> np.ndarray:
    """Current (A) of the film behind R_u with the ladder (in A, F, S), at the times t."""
    cpl = model.couples[0]
    nf = cpl.n * f
    tau, log_r = model.tau_film_s, math.log(model.tau_ratio)
    fag = FARADAY * AREA * GAMMA * 1e4  # C per unit fraction
    N = N_REF
    h = 1.0 / N

    def D(th):
        """D(θ)/D(½), θ the oxidised fraction."""
        return np.exp(-log_r * (th - 0.5))

    def theta_nernst(E):
        """Oxidised fraction in equilibrium with E."""
        return 1.0 / (1.0 + math.exp(-nf * (E - cpl.E0)))

    def boundary(E, th0):
        """θ at the electrode: Nernst, or the BV flux equal to the half cell's flux."""
        if math.isinf(cpl.ks_s):
            return theta_nernst(E)
        eta = nf * (E - cpl.E0)
        k_ox = cpl.ks_s * math.exp((1.0 - cpl.alpha) * eta)
        k_red = cpl.ks_s * math.exp(-cpl.alpha * eta)

        def balance(ts):
            film = D(0.5 * (ts + th0)) * (ts - th0) / (h / 2) / tau
            return film - (k_ox * (1.0 - ts) - k_red * ts)

        return brentq(balance, min(0.0, th0) - 1.0, max(1.0, th0) + 1.0, xtol=1e-16)

    def rhs(tt, y, e0, t0, slope):
        """θ cells, E_eff, branch currents (A)."""
        th, ee, ib = y[:N], y[N], y[N + 1 :]
        ts = boundary(ee, th[0])
        flux = D(0.5 * (th[1:] + th[:-1])) * (th[:-1] - th[1:]) / h / tau
        inflow = D(0.5 * (ts + th[0])) * (ts - th[0]) / (h / 2) / tau
        dth = np.zeros(N)
        dth[0] += inflow
        dth[:-1] -= flux
        dth[1:] += flux
        i_f = cpl.n * fag * inflow  # A: one oxidised fraction per unit θ, nFAΓ
        dee = ((e0 + slope * (tt - t0) - ee) / RU - i_f - ib.sum()) / c_inf
        return np.concatenate([dth / h, [dee], ladder.w * dee - ladder.lam * ib])

    c_inf = ladder.c_inf
    nb = ladder.n
    M = N + 1 + nb
    core = np.array([0, *range(N, M)])  # cell 0, E_eff and branches couple all-to-all
    pattern = sparse.diags([1, 1, 1], [-1, 0, 1], shape=(M, M), format="lil", dtype=float)
    pattern[np.ix_(core, core)] = 1
    y = np.concatenate([np.full(N, theta_nernst(WAVE.E_start)), [WAVE.E_start], np.zeros(nb)])
    atol = np.concatenate([np.full(N, 1e-12), [1e-12], np.full(nb, 1e-12 / RU)])  # 1 pV of drop
    out = np.full(t.shape, np.nan)
    for t0, t1, e0, slope in surface._segments(WAVE):
        sol = solve_ivp(
            rhs, (t0, t1), y, method="BDF", jac_sparsity=pattern.tocsc(), rtol=1e-10,
            atol=atol, dense_output=True, max_step=1e-3 / abs(slope), args=(e0, t0, slope),
        )  # fmt: skip
        assert sol.success, sol.message
        sel = (t >= t0) & (t <= t1)
        out[sel] = (e0 + slope * (t[sel] - t0) - sol.sol(t[sel])[N]) / RU
        y = sol.sol(t1)
    return out


@pytest.mark.parametrize("name, routed", ROUTES)
def test_cpe_behind_finite_ru_on_a_film_matches_an_independent_reference(name, routed, monkeypatch):
    """R_u 500 Ω, Q 10 µF s^(α−1), α 0.8, w 5, CV ±0.4 V at 0.1 V/s: simulate's current is
    the reference's to TOL of i_max (old paths, measured 1.4e-4 film, 1.3e-4 kinetic film,
    2.6e-4 D(θ) film; 2.7e-3, 2.65e-3 and 3.8e-3 with the branches driven by dE/dt), the
    drop being 27.5–38 mV. The engine's ladder must have the reference's nodes, not only
    as many. As shipped the run is the core's, the ladder handed to
    solution.simulate as a series element in absolute units (measured ≤ 2.6e-4 too: the
    film grid's own error); with ROUTE_TRANSPORT_FILMS_TO_CORE off, the D(θ) film's old path's
    per-FΓ ladder (the single-τ ones retired)."""
    model = CASES[name]
    called = []
    if routed:
        real = solution.simulate

        def spy(*args, **kw):
            called.append(kw.get("series"))
            return real(*args, **kw)

        monkeypatch.setattr(solution, "simulate", spy)
    else:
        monkeypatch.setattr(surface, "ROUTE_TRANSPORT_FILMS_TO_CORE", False)
        real = getattr(surface, PATH[name])

        def spy(*args, **kw):
            called.append(kw.get("ladder"))
            return real(*args, **kw)

        monkeypatch.setattr(surface, PATH[name], spy)
    t = np.linspace(0.0, surface.duration(WAVE), 1601)
    got = surface.simulate(model, AREA, WAVE, t_eval=t, cpe=(Q, ALPHA))
    assert ("surface_path" in got.metadata) is routed
    assert len(called) == 1 and called[0] is not None  # one run, with the ladder
    fag = FARADAY * AREA * GAMMA * 1e4
    ladder = surface.cpe_ladder(Q, ALPHA, surface.duration(WAVE), t[1] - t[0])
    ref = _reference(model, t, ladder)
    big = np.max(np.abs(ref))
    assert big * RU > 0.025  # a drop of > 25 mV: R_u is not a limit here
    # the engine's ladder in its units: absolute on the core, per FΓ on the old path
    nodes, seen = (ladder, called[0].ladder) if routed else (ladder.scaled(fag), called[0])
    assert nodes.n == seen.n
    for attr in ("w", "lam", "c_inf"):  # same nodes, not only as many: the dt rules agree
        assert np.allclose(getattr(seen, attr), getattr(nodes, attr), rtol=1e-12, atol=0)
    assert np.max(np.abs(got.current - ref)) < TOL * big
