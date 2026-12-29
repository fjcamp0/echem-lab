"""Finite film with state-dependent charge transport D(θ) against its limits.

Law: D(θ)/D(½) = r^-(θ - ½), r = D_red/D_ox = τ_ox/τ_red (exponential, provisional);
`S.tau_film` is τ(½). The numbered sections below are the checks. Sources: Crank, *The
Mathematics of Diffusion* (1975), ch. 9 (sign rule, similarity solution); Aoki, Tokuda &
Matsuda 1983 (the single-τ film); Laviron 1979 (thin limit); Crank & Henry 1949, Part I
(check 6, second half: their printed sorption tables, on a linear law kept in this file).
"""

import math
from dataclasses import replace

import _retired_fixtures as rf
import numpy as np
import pytest
from scipy import sparse
from scipy.integrate import solve_bvp, solve_ivp
from scipy.optimize import brentq

from echemlab import config, films, fit, notation, surface
from echemlab.mechanism import ElectronTransfer, MechanismSpec, SpeciesSpec
from echemlab.mixed import MixedModel
from echemlab.params import Electrode, Waveform
from echemlab.surface import FARADAY, GAS_CONSTANT, SurfaceCouple, SurfaceModel

T = 298.15
f = FARADAY / (GAS_CONSTANT * T)
AREA = 1e-6  # m², 1 mm²
GAMMA = 1e-9  # mol cm⁻²
V = 0.1
WAVE = Waveform("CV", -0.6, 0.6, V)


def _film(w, r=1.0, ks=math.inf, v=V, **kw):
    """One-couple film at w = nfvτ(½), τ ratio r, boundary k_s (inf: Nernstian)."""
    return SurfaceModel(couples=(SurfaceCouple(ks_s=ks, **kw),), Gamma_mol_cm2=GAMMA,
                        tau_film_s=w / (f * v), tau_ratio=r)  # fmt: skip


def _ip(res):
    """Largest |i| of a run."""
    return np.abs(res.current).max()


def _branches(res):
    """(i_pa, E_pa, i_pc, E_pc) of one cycle, parabola-refined."""
    half = len(res.time) // 2
    out = []
    for k in (int(np.argmax(res.current[:half])), half + int(np.argmin(res.current[half:]))):
        x, y = res.potential[k - 1 : k + 2], res.current[k - 1 : k + 2]
        a, b, c = np.polyfit(x - x[1], y, 2)
        xe = -b / (2 * a)
        out += [c + b * xe + a * xe * xe, x[1] + xe]
    return out


def _step(r, E_from, E_to, t_end, w_grid=1.0, ks=math.inf, law=None):
    """Potential step on a film with τ(½) = 1 s: (film, dense solution); E0′ = 0. `law`
    replaces the engine's D(θ) law (an object with its three methods)."""
    model = _film(w_grid, r, ks, v=w_grid / f)  # τ(½) = 1 s, grid sized by w_grid
    film = surface._TransportFilm(model, Waveform("CV", -0.5, 0.5, w_grid / f))
    if law is not None:
        film.law = law
    th0, thf = (float(surface.expit(f * e)) for e in (E_from, E_to))

    def jac(t, u):
        return film.jac_u(E_to, u, film.boundary(E_to, u[0], True)[1][0])

    sol = solve_ivp(lambda t, u: film.rhs(E_to, 0.0, u), (0.0, t_end),
                    np.full(film.m, th0 - thf), method="BDF", jac=jac, rtol=1e-10,
                    atol=1e-14, dense_output=True)  # fmt: skip
    assert sol.success
    return film, sol


# ------------------------------------------------------------- 1. r = 1
@pytest.mark.slow
def test_ratio_one_runs_todays_code(monkeypatch):
    """r = 1 never reaches the D(θ) engine (Nernst, BV, Marcus, chain, behind R_u)."""

    def boom(*a, **k):
        raise AssertionError("r = 1 reached the D(θ) engine")

    monkeypatch.setattr(surface, "_transport_film", boom)
    monkeypatch.setattr(surface, "_ohmic_transport_film", boom)
    # routed D(θ) films never reach those two: guard the core's blocks too
    from echemlab import transport_films

    monkeypatch.setattr(transport_films.TransportFilmBlock, "__init__", boom)
    chain = (SurfaceCouple(E0=-0.1), SurfaceCouple(E0=0.15))
    models = (_film(1.0), _film(1.0, ks=30.0), _film(1.0, ks=30.0, lambda_eV=0.8),
              replace(_film(1.0), couples=chain), replace(_film(1.0), Ru_ohm=100.0))  # fmt: skip
    for model in models:
        surface.simulate(model, AREA, WAVE, points_per_volt=200)


def _old_d_theta(monkeypatch, model, name, **kw):
    """The D(θ) old path (`surface._transport_film`, or `_ohmic_transport_film` behind R_u)
    on the frozen r = 1 fixture's grid and rtol (tests/_retired_fixtures.py: films.film_grid
    refined 4×, FILM_RTOL 1e-10, OHMIC_FILM_RTOL 1e-11, atol as on the unrefined grid), at
    its output times."""
    t = rf.read(name)[1]["time_s"].to_numpy()
    with monkeypatch.context() as mp:
        mp.setattr(surface, "_film_grid", lambda w, outer=False: films.film_grid(w, rf.REFINE))
        mp.setattr(surface, "_film_atol", rf.film_atol(rf.REFINE))
        mp.setattr(surface, "FILM_RTOL", rf.FILM_RTOL)
        mp.setattr(surface, "OHMIC_FILM_RTOL", rf.OHMIC_FILM_RTOL)
        mp.setattr(surface, "ROUTE_TRANSPORT_FILMS_TO_CORE", False)
        res = surface.simulate(model, AREA, WAVE, t_eval=t, **kw)
    assert "surface_path" not in res.metadata  # the D(θ) old path, not a core block
    return res


@pytest.mark.parametrize("ks", [math.inf, 30.0], ids=["nernst", "bv"])
@pytest.mark.parametrize("w", [0.25, 1.0, 25.0])
def test_ratio_near_one_matches_the_single_tau_film(w, ks, monkeypatch):
    """r = 1 + 1e-9 through the D(θ) engine = _film / _kinetic_film (≤ 1e-4 of i_p; measured
    ≤ 2e-6). The single-τ paths are retired: their curves are frozen fixtures, and the
    D(θ) old path runs on the fixture's grid and rtol."""
    name = rf.transport_name(w, ks)
    assert rf.CASES[name].model == _film(w, ks=ks)
    b = _old_d_theta(monkeypatch, _film(w, 1 + 1e-9, ks), name)
    assert rf.compare(name, b.current, 1e-4) < 1e-4


@pytest.mark.slow
def test_ratio_near_one_matches_the_marcus_film(monkeypatch):
    """The same identity with a Marcus boundary (the single-τ film's Marcus
    factors are reused); the single-τ film frozen, as above."""
    name = rf.transport_name(1.0, 30.0, marcus=True)
    assert rf.CASES[name].model == _film(1.0, ks=30.0, lambda_eV=0.5)
    b = _old_d_theta(monkeypatch, _film(1.0, 1 + 1e-9, 30.0, lambda_eV=0.5), name)
    assert rf.compare(name, b.current, 1e-4) < 1e-4


# ------------------------------------------------------------- 2. mirror
@pytest.mark.parametrize("ks", [math.inf, 3.0], ids=["nernst", "bv"])
def test_mirror_symmetry(ks):
    """CV(r) swept up from E0′ − ΔE = −CV(1/r) swept down from E0′ + ΔE, potentials reflected
    about E0′ (θ → 1 − θ, r → 1/r maps the law onto itself; α = ½ keeps BV symmetric)."""
    up = surface.simulate(_film(2.0, 10.0, ks), AREA, Waveform("CV", -0.5, 0.5, V))
    down = surface.simulate(_film(2.0, 0.1, ks), AREA, Waveform("CV", 0.5, -0.5, V))
    np.testing.assert_allclose(up.potential, -down.potential, atol=1e-12)
    assert np.abs(up.current + down.current).max() < 1e-6 * _ip(up)


# ------------------------------------------------------------- 3. thin limit
def _thin_error(w, r):
    """Largest |i − closed form| / i_p over a sweep of a film at w = nfvτ(½)."""
    model = _film(w, r)
    wave = Waveform("LSV", -0.3, 0.3, V)
    t = np.linspace(0.05 / V, 0.55 / V, 801)  # away from the start transient
    i = surface._transport_film(model, wave, t, average=False)
    th = surface.expit(f * (-0.3 + V * t))
    d1 = f * th * (1 - th) * V  # dθ_s/dt
    d2 = f * d1 * (1 - 2 * th) * V  # d²θ_s/dt²
    tau = model.tau_film_s * r ** (th - 0.5)
    ref = d1 - (tau * math.log(r) * d1 * d1 + tau * d2) / 3
    return np.abs(i - ref).max() / np.abs(ref).max()


@pytest.mark.parametrize("r, c", [(0.1, 0.3), (10.0, 0.3), (100.0, 1.5)])
def test_thin_film_closed_form(r, c):
    """w ≪ 1: i/(nFAΓ) = θ_s′ − (1/3)(τ(θ_s)·θ_s′)′, θ_s the Nernst fraction (a closed form
    derived for this film). The remainder is O(w²): it grows 25× from w = 0.02 to 0.1 (±20
    %), and stays below c·w² (measured 0.22·w² at r = 0.1 and 10, 1.2·w² at r = 100; the
    first estimates, 3e-4 and 2e-3, were peak heights at r = 0.1, 10)."""
    small, large = _thin_error(0.02, r), _thin_error(0.1, r)
    assert large < c * 0.1**2 and small < c * 0.02**2
    assert large / small == pytest.approx(25.0, rel=0.2)  # 21 at r = 100


@pytest.mark.parametrize("r", [0.1, 10.0])
def test_tau_to_zero_is_the_nernstian_layer_for_any_ratio(r):
    """w = 1e-4: the film is the reversible layer whatever r (1e-4 of i_p)."""
    layer = surface.simulate(SurfaceModel(Gamma_mol_cm2=GAMMA), AREA, WAVE)
    film = surface.simulate(_film(1e-4, r), AREA, WAVE)
    assert np.abs(layer.current - film.current).max() < 1e-4 * _ip(layer)


# ------------------------------------------------------------- 4–6. potential steps
@pytest.mark.parametrize("r", [10.0, 0.1])
@pytest.mark.parametrize("E_to", [0.3, -0.3])
def test_late_step_decays_with_the_final_state_tau(r, E_to):
    """Large step, late time: d ln i/dt = −π²/(4τ(θ_final)): an oxidation step decays with
    τ_ox, a reduction step with τ_red (1e-3; the grid's own error, 6e-4, as at r = 1)."""
    thf = float(surface.expit(f * E_to))
    tau_f = r ** (thf - 0.5)
    film, sol = _step(r, -E_to, E_to, 12 * tau_f)
    t = np.array([8.0, 10.0]) * tau_f
    i = film.current(np.full(2, E_to), sol.sol(t)[0])
    slope = math.log(abs(i[1] / i[0])) / (t[1] - t[0])
    assert slope == pytest.approx(-(math.pi**2) / (4 * tau_f), rel=1e-3)


def test_small_step_is_the_single_tau_film_at_half_oxidation():
    """δE = 0.5 mV around E0′: today's film step with τ = τ(½) (≤ 1e-3 of the peak); the
    difference is first order in δθ (it halves with δE)."""
    devs = []
    for dE in (1e-3, 5e-4):
        a = _step(10.0, -dE / 2, dE / 2, 2.0)
        b = _step(1 + 1e-12, -dE / 2, dE / 2, 2.0)
        t = np.linspace(0.01, 2.0, 60)
        i_a, i_b = (fl.current(np.full(t.size, dE / 2), s.sol(t)[0]) for fl, s in (a, b))
        devs.append(np.abs(i_a - i_b).max() / np.abs(i_b).max())
    assert devs[1] < 1e-3
    assert devs[0] / devs[1] == pytest.approx(2.0, rel=0.05)


def _similarity_flux(r, th_s):
    """−D(θ_s)·dθ/dη at η = 0 of −(η/2)θ′ = (D(θ)θ′)′, θ(0) = θ_s, θ(∞) = 0, by solve_bvp
    (an independent reference: Crank 1975, ch. 9; Philip 1955 is the method)."""
    law = surface._ExponentialLaw(r)
    eta = np.linspace(0.0, 12 * math.sqrt(max(r, 1 / r)), 2000)

    def ode(x, y):
        """y = (θ, D·θ′)."""
        D = law.d(y[0])
        return np.vstack([y[1] / D, -(x / 2) * y[1] / D])

    sol = solve_bvp(ode, lambda ya, yb: np.array([ya[0] - th_s, yb[0]]), eta,
                    np.vstack([th_s * np.exp(-eta), -th_s * np.exp(-eta)]), tol=1e-10,
                    max_nodes=200_000)  # fmt: skip
    assert sol.status == 0
    return -float(sol.sol(0.0)[1])


@pytest.mark.parametrize("r, E_to", [(10.0, 0.5), (0.1, 0.5), (10.0, -0.5)])
def test_large_step_follows_the_boltzmann_similarity_solution(r, E_to):
    """Semi-infinite times: i·√t is constant and equals the similarity ODE's flux
    (Boltzmann; 1e-3, measured 1.6e-4). A reduction step is the oxidation of the mirror
    film (1/r, 1 − θ)."""
    thf = float(surface.expit(f * E_to))
    film, sol = _step(r, -E_to, E_to, 3e-3, w_grid=3e4)
    t = np.array([3e-4, 1e-3, 2e-3])
    i = film.current(np.full(t.size, E_to), sol.sol(t)[0])
    ref = _similarity_flux(r, thf) if E_to > 0 else -_similarity_flux(1 / r, 1 - thf)
    np.testing.assert_allclose(i * np.sqrt(t), ref, rtol=1e-3)


class _LinearLaw:
    """D(θ)/D(½) = (1 + aθ)/(1 + a/2): Crank & Henry 1949's D = D₀(1 + ac), eq. 28, p. 640.

    Test-only: the engine keeps its exponential law; this one has the same three methods,
    so the film's operator, boundary and Jacobian run unchanged on it."""

    def __init__(self, a):
        self.a, self.k = float(a), 1.0 + a / 2

    def d(self, theta):
        """D(θ)/D(½)."""
        return (1.0 + self.a * np.asarray(theta, float)) / self.k

    def psi(self, theta, v):
        """Φ(θ + v) − Φ(θ) = v·(1 + a(θ + v/2))/(1 + a/2)."""
        theta, v = np.asarray(theta, float), np.asarray(v, float)
        return v * (1.0 + self.a * (theta + v / 2)) / self.k

    def d_step(self, theta, v):
        """D(θ + v) − D(θ), relative to D(½)."""
        return self.a * np.asarray(v, float) / self.k


def _sorption_times(a, absorb, fractions):
    """D₀t/l² at which a Nernstian film with D = D₀(1 + aθ) reaches M_t/M_∞ = `fractions`.

    A large step to E0′ ± 0.5 V fixes θ at the electrode (θ = c of Crank & Henry), and the
    film's no-flux far face is the symmetry plane of their sheet of thickness 2l, so the
    film is half the sheet with l = d. With τ(½) = 1 s, D₀t/l² = t·D₀/D(½) = t/(1 + a/2).
    Reduction steps are desorption (θ: 1 → 0, D still 1 + aθ)."""
    E_to = 0.5 if absorb else -0.5
    k = 1.0 + a / 2
    # r = D(0)/D(1) only sizes the grid; a = 0 keeps r off 1 (which never reaches this film)
    r = 1.0 / (1.0 + a) if a else 1 + 1e-12
    film, sol = _step(r, -E_to, E_to, k, w_grid=3e4, law=_LinearLaw(a))
    th0, thf = (float(surface.expit(f * e)) for e in (-E_to, E_to))

    def frac(t):
        """M_t/M_∞ = mean change of θ over its full change."""
        return (film.h @ (sol.sol(t) + thf) - th0) / (thf - th0)

    return np.array([brentq(lambda t: frac(t) - m, 1e-9, k) / k for m in fractions])


def _sheet_times(a, absorb, fractions, n=1500):
    """The same times from an independent solver: uniform finite volumes on half the sheet,
    Kirchhoff flux S(c) = c + ac²/2, BDF; no echem-lab code."""
    h, cs, c0 = 1.0 / n, float(absorb), float(not absorb)

    def rhs(t, c):
        """dc/dt from the face fluxes; c = cs at the surface, no flux at the centre."""
        s = c + a * c * c / 2
        flux = np.empty(n + 1)
        flux[0] = -(s[0] - (cs + a * cs * cs / 2)) / (h / 2)
        flux[1:n] = -(s[1:] - s[:-1]) / h
        flux[n] = 0.0
        return -(flux[1:] - flux[:-1]) / h

    def jac(t, c):
        """Tridiagonal ∂(dc/dt)/∂c."""
        D = (1.0 + a * c) / h / h
        main = -2.0 * D
        main[0], main[-1] = -3.0 * D[0], -D[-1]
        return sparse.diags([D[:-1], main, D[1:]], [-1, 0, 1]).T.tocsc()

    sol = solve_ivp(rhs, (0.0, 1.0), np.full(n, c0), method="BDF", jac=jac, rtol=1e-9,
                    atol=1e-12, dense_output=True)  # fmt: skip
    assert sol.success
    return np.array(
        [brentq(lambda t: abs(sol.sol(t).mean() - c0) - m, 1e-7, 1.0) for m in fractions]
    )


# Crank & Henry 1949, Part I, p. 641: D₀t/l² at M_t/M_∞ = 0.1 … 0.9, D = D₀(1 + ac), read on
# the page (Table I absorption, Table II desorption; II prints no value past 0.6 or 0.7 for
# a > 0). a = 0 is the constant-D series (Carslaw & Jaeger), printed alongside.
CRANK_HENRY_TABLE_I = {
    10.0: [0.001, 0.004, 0.010, 0.018, 0.028, 0.041, 0.054, 0.072, 0.100],
    7.5: [0.001, 0.006, 0.012, 0.020, 0.035, 0.048, 0.065, 0.090, 0.125],
    4.8: [0.002, 0.008, 0.015, 0.030, 0.048, 0.067, 0.092, 0.131, 0.188],
    2.5: [0.003, 0.012, 0.025, 0.045, 0.073, 0.110, 0.153, 0.208, 0.290],
    0.0: [0.008, 0.031, 0.071, 0.124, 0.197, 0.286, 0.403, 0.565, 0.848],
}
CRANK_HENRY_TABLE_II = {
    10.0: [0.001, 0.006, 0.016, 0.029, 0.045, 0.068],
    7.5: [0.003, 0.010, 0.020, 0.033, 0.055, 0.088],
    4.8: [0.003, 0.012, 0.026, 0.046, 0.077, 0.131, 0.198],
    2.5: [0.006, 0.020, 0.037, 0.066, 0.120, 0.166, 0.241],
    0.0: [0.008, 0.031, 0.071, 0.124, 0.197, 0.286, 0.403, 0.565, 0.848],
}
# Table II entries that both this film and _sheet_times put 0.008–0.028 below the print
# (4–14 %), beyond the paper's accuracy: (a, M_t/M_∞).
CRANK_HENRY_TABLE_II_OFF = {(4.8, 0.6), (4.8, 0.7), (2.5, 0.5), (2.5, 0.6), (2.5, 0.7)}


@pytest.mark.parametrize("absorb", [True, False], ids=["table_I", "table_II"])
def test_large_step_against_crank_henry_tables(absorb):
    """D = D₀(1 + ac): sorption and desorption times against Crank & Henry 1949's Tables
    I and II (p. 641) to 5e-3 in D₀t/l², the paper's own accuracy ("less than 5 in the
    third decimal place", p. 638; its exact a = 0 column departs from the series by up to
    2.4e-3; measured 4.9e-3, Table I, a = 4.8). Five Table II entries depart by 0.008–0.028:
    an independent uniform-grid solver agrees with the film there to 1e-3, so the print is
    off, not the film."""
    table = CRANK_HENRY_TABLE_I if absorb else CRANK_HENRY_TABLE_II
    for a, printed in table.items():
        fr = 0.1 * np.arange(1, len(printed) + 1)
        ours = _sorption_times(a, absorb, fr)
        off = np.array([(a, round(m, 1)) in CRANK_HENRY_TABLE_II_OFF for m in fr]) & (not absorb)
        np.testing.assert_allclose(ours[~off], np.array(printed)[~off], atol=5e-3)
        if off.any():
            ref = _sheet_times(a, absorb, fr[off])
            np.testing.assert_allclose(ours[off], ref, atol=1e-3)
            assert np.all(np.array(printed)[off] - ref > 5e-3)  # outside the tolerance


# ------------------------------------------------------------- 7. charge
@pytest.mark.parametrize("ks", [math.inf, 3.0], ids=["nernst", "bv"])
def test_charge_is_conserved(ks):
    """The operator conserves Σh·θ: h·du/dt = F/τ − θ_N′·dE/dt at any state (1e-12), and a
    slow cycle passes nFAΓ to the vertex (1e-4; the vertex bin's half is the rest) and
    returns to zero net charge (1e-6: the interval averages telescope)."""
    model = _film(1.0, 10.0, ks)
    film = surface._TransportFilm(model, WAVE)
    rng = np.random.default_rng(57)
    for E in (-0.05, 0.0, 0.08):
        u = 0.3 * rng.standard_normal(film.m)
        F = film.boundary(E, u[0])[0][0]
        _, d1, _ = film.equilibrium(E)
        lhs = film.h @ film.rhs(E, V, u)
        assert lhs == pytest.approx(F / film.tau - d1 * V, abs=1e-12 * film.g0 / film.tau)
    slow = Waveform("CV", -0.4, 0.4, 0.01)
    res = surface.simulate(_film(0.05, 10.0, ks, v=0.01), AREA, slow, points_per_volt=4000)
    t = res.time
    mid = 0.5 * (t[1:] + t[:-1])
    dt = np.diff(np.concatenate([t[:1], mid, t[-1:]]))  # the averaging bins
    q = FARADAY * AREA * GAMMA * surface.MOL_CM2_TO_MOL_M2
    half = int(np.argmax(res.potential)) + 1  # up to the vertex's bin
    assert np.sum(res.current[:half] * dt[:half]) == pytest.approx(q, rel=1e-4)
    assert abs(np.sum(res.current * dt)) < 1e-6 * q


# ------------------------------------------------------------- 8. sign
# (w, r): i_pc/i_pa and E_pa, E_pc (mV) from an independent scratch run (E0′ ± 0.6 V)
SCRATCH = [(1.0, 10.0, 1.365, 1.2, -10.8), (1.0, 100.0, 1.942, -5.4, -13.8),
           (5.0, 10.0, 1.504, 4.2, -40.2), (25.0, 10.0, 1.211, 7.8, -45.0),
           (25.0, 100.0, 1.501, -9.0, -56.4)]  # fmt: skip


@pytest.mark.parametrize("w, r, ratio, e_pa, e_pc", SCRATCH)
def test_branch_asymmetry_sign_and_scratch_magnitudes(w, r, ratio, e_pa, e_pc):
    """r > 1 (reduced film faster) makes the reduction taller and shifts both peaks negative
    against r = 1; 1/r is the mirror. Heights within 5 % of the scratch, potentials within
    1 mV (its 0.6 mV output grid)."""
    ref = _branches(surface.simulate(_film(w), AREA, WAVE, points_per_volt=4000))
    got = _branches(surface.simulate(_film(w, r), AREA, WAVE, points_per_volt=4000))
    mir = _branches(surface.simulate(_film(w, 1 / r), AREA, WAVE, points_per_volt=4000))
    assert -got[2] / got[0] > 1 and got[1] < ref[1] and got[3] < ref[3]
    assert -mir[2] / mir[0] < 1 and mir[1] > ref[1] and mir[3] > ref[3]
    assert -got[2] / got[0] == pytest.approx(ratio, rel=0.05)
    assert got[1] * 1e3 == pytest.approx(e_pa, abs=1.0)
    assert got[3] * 1e3 == pytest.approx(e_pc, abs=1.0)


# ------------------------------------------------------------- 9. numerics
def _fd_jac(fun, y, h=1e-7):
    """Central-difference Jacobian of fun at y."""
    cols = []
    for j in range(y.size):
        e = np.zeros_like(y)
        e[j] = h * max(1.0, abs(y[j]))
        cols.append((fun(y + e) - fun(y - e)) / (2 * e[j]))
    return np.array(cols).T


@pytest.mark.parametrize("ks", [math.inf, 3.0], ids=["nernst", "bv"])
def test_jacobian_matches_central_differences(ks):
    """jac_u and the boundary's ∂F/∂u0, ∂F/∂E against central differences (1e-6)."""
    film = surface._TransportFilm(_film(3.0, 10.0, ks), WAVE)
    rng = np.random.default_rng(1)
    u = 0.2 * rng.standard_normal(film.m)
    E = 0.03
    _, Fu, FE = film.boundary(E, u[0], True)
    J = film.jac_u(E, u, Fu[0]).toarray()
    Jn = _fd_jac(lambda y: film.rhs(E, V, y), u)
    assert np.abs(J - Jn).max() < 1e-6 * np.abs(J).max()
    h = 1e-6
    fe = (film.boundary(E + h, u[0])[0] - film.boundary(E - h, u[0])[0]) / (2 * h)
    assert FE[0] == pytest.approx(fe[0], rel=1e-6)


@pytest.mark.parametrize("ks", [math.inf, 3.0], ids=["nernst", "bv"])
def test_ohmic_jacobian_matches_central_differences(monkeypatch, ks):
    """Behind R_u, the full (u, q) Jacobian, q column included, against central differences
    (the old path, pinned now that D(θ) films route)."""
    monkeypatch.setattr(surface, "ROUTE_TRANSPORT_FILMS_TO_CORE", False)
    caught = {}
    real = surface.solve_ivp

    def spy(fun, span, y0, **kw):
        caught.update(fun=fun, jac=kw["jac"], args=kw["args"])
        return real(fun, span, y0, **kw)

    monkeypatch.setattr(surface, "solve_ivp", spy)
    model = replace(_film(3.0, 10.0, ks), Gamma_mol_cm2=1e-8, Ru_ohm=300.0)
    surface.simulate(model, 1e-5, Waveform("LSV", -0.2, 0.2, V), Cdl_F=1e-6)
    rhs, jac, args = caught["fun"], caught["jac"], caught["args"]
    rng = np.random.default_rng(2)
    t0 = args[1] + 1.5
    m = surface._TransportFilm(model, Waveform("LSV", -0.2, 0.2, V)).m
    y = np.concatenate([0.1 * rng.standard_normal(m), [0.02]])
    J = jac(t0, y, *args).toarray()
    Jn = _fd_jac(lambda yy: rhs(t0, yy, *args), y, h=1e-8)
    assert np.abs(J - Jn).max() < 1e-6 * np.abs(J).max()


def test_step_halving_and_grid_convergence(monkeypatch):
    """Half the step limit changes the CV by ≤ 5e-6 of i_p (measured 1.6e-6; the r = 1 film
    1.0e-6, both at FILM_RTOL = 1e-7); at r = 1e3 twice the grid resolution changes it by
    ≤ 1e-4. The old path (its step limit and grid), pinned now that D(θ) films route."""
    monkeypatch.setattr(surface, "ROUTE_TRANSPORT_FILMS_TO_CORE", False)
    model = _film(5.0, 10.0)
    a = surface.simulate(model, AREA, WAVE)
    with monkeypatch.context() as mp:
        mp.setattr(surface, "STEPS_PER_WIDTH", 2 * surface.STEPS_PER_WIDTH)
        b = surface.simulate(model, AREA, WAVE)
    assert np.abs(a.current - b.current).max() < 5e-6 * _ip(a)
    steep = _film(5.0, 1e3)
    c = surface.simulate(steep, AREA, WAVE)
    real = surface._film_grid
    monkeypatch.setattr(surface, "_film_grid", lambda w, outer=False: real(4 * w, outer))
    d = surface.simulate(steep, AREA, WAVE)
    assert np.abs(c.current - d.current).max() < 1e-4 * _ip(c)


# ------------------------------------------------------------- 10. kinetic boundary
def test_fast_boundary_is_the_nernstian_d_theta_film():
    """κ = k_s·τ = 1e8: the kinetic D(θ) film is the Nernstian one (1e-4 of i_p)."""
    nern = surface.simulate(_film(2.0, 10.0), AREA, WAVE)
    tau = 2.0 / (f * V)
    kin = surface.simulate(_film(2.0, 10.0, 1e8 / tau), AREA, WAVE)
    assert np.abs(nern.current - kin.current).max() < 1e-4 * _ip(nern)


@pytest.mark.parametrize("r", [0.1, 10.0])
def test_thin_kinetic_film_is_the_laviron_layer_for_any_ratio(r):
    """w → 0 (1e-4) with finite k_s (m = k_s/(fv) = 0.3): Laviron's layer for any r (1e-3)."""
    ks = 0.3 * f * V
    layer = surface.simulate(SurfaceModel(couples=(SurfaceCouple(ks_s=ks),),
                                          Gamma_mol_cm2=GAMMA), AREA, WAVE)  # fmt: skip
    film = surface.simulate(_film(1e-4, r, ks), AREA, WAVE)
    assert np.abs(layer.current - film.current).max() < 1e-3 * _ip(layer)


def test_boundary_root_at_the_exponent_cap():
    """Far past E0′ the BV factors sit at the exponent cap (~1e26·κ): the root stays finite,
    inside [0, u0], and the vector and scalar paths agree."""
    film = surface._TransportFilm(_film(1.0, 100.0, 1e3), WAVE)
    for E in (-3.0, 3.0, 0.0):
        for u0 in (-0.7, 1e-12, 0.4):
            ox, red, _, _ = film.kin.factors(np.array([E]))
            B = ox[0] + red[0]
            th = film.equilibrium(np.array([E]))[0]
            a1 = film._root(th, np.array([u0]), B)[0]
            a2 = film._root(np.repeat(th, 2), np.array([u0, u0]), np.repeat(B, 2))
            assert np.isfinite(a1) and min(0, u0) <= a1 <= max(0, u0)
            assert a2[0] == pytest.approx(a1, rel=1e-12, abs=1e-300)
            res = film.g0 * film.law.psi(th, a1) + B * a1 - film.g0 * film.law.psi(th, u0)
            assert abs(res[0]) <= 1e-12 * film.g0 * abs(film.law.psi(th, u0)[0]) + 1e-300


# ------------------------------------------------------------- 11. behind R_u
@pytest.mark.slow
@pytest.mark.parametrize("ks", [math.inf, 30.0], ids=["nernst", "bv"])
@pytest.mark.parametrize("w", [0.25, 25.0])
def test_ratio_near_one_behind_ru_matches_the_single_tau_film(w, ks, monkeypatch):
    """r = 1 + 1e-9 behind R_u = _ohmic_film / _ohmic_kinetic_film (1e-5 of i_p; measured
    ≤ 2e-8); the single-τ paths frozen, the D(θ) path on their grid and rtol."""
    base = replace(_film(w, ks=ks), Gamma_mol_cm2=1e-8, Ru_ohm=500.0)
    name = rf.transport_name(w, ks, behind=True)
    assert rf.CASES[name].model == base and rf.CASES[name].Cdl_F == 1e-6
    b = _old_d_theta(monkeypatch, replace(base, tau_ratio=1 + 1e-9), name, Cdl_F=1e-6)
    assert "ohmic_drop" not in b.metadata  # a real drop, not the negligible shortcut
    assert rf.compare(name, b.current, 1e-5) < 1e-5


def _nfev(monkeypatch, model, wave):
    """Right-hand-side evaluations of one simulate call."""
    count = [0]
    real = surface.solve_ivp

    def spy(*a, **kws):
        sol = real(*a, **kws)
        count[0] += sol.nfev
        return sol

    monkeypatch.setattr(surface, "solve_ivp", spy)
    monkeypatch.setattr(surface, "ROUTE_TRANSPORT_FILMS_TO_CORE", False)  # the D(θ) path
    surface.simulate(model, 1e-5, wave, Cdl_F=1e-6)
    monkeypatch.undo()
    return count[0]


@pytest.mark.slow
def test_d_theta_film_behind_ru_stays_bounded_at_typical_film_values(monkeypatch):
    """The cost rule: R_u = 0.2–1 kΩ, v = 0.01–1 V/s, Γ = 1e-8 mol/cm² on 10 mm², w = 25
    at 0.1 V/s, Nernstian and k_s = 0.1 s⁻¹, r up to TRANSPORT_OHMIC_RATIO_MAX either way:
    < 3× the r = 1 film's evaluations and < 20 000 per cycle (measured ≤ 2.3×, ≤ 6 500).
    The r = 1 film is r = 1 + 1e-9 on the D(θ) old path (the single-τ old paths are
    retired; r = 1 itself runs on the core, which never calls surface.solve_ivp)."""
    tau = 25 / (f * 0.1)
    rmax = surface.TRANSPORT_OHMIC_RATIO_MAX
    for v in (0.01, 1.0):
        wave = Waveform("CV", -0.4, 0.6, v)
        for ru in (200.0, 1000.0):
            for ks in (math.inf, 0.1):
                base = SurfaceModel(couples=(SurfaceCouple(ks_s=ks),), Gamma_mol_cm2=1e-8,
                                    tau_film_s=tau, Ru_ohm=ru)  # fmt: skip
                n1 = _nfev(monkeypatch, replace(base, tau_ratio=1 + 1e-9), wave)
                for r in (1 / rmax, 10.0, rmax):
                    n = _nfev(monkeypatch, replace(base, tau_ratio=r), wave)
                    assert n < 3 * n1 and n < 20_000, (v, ru, ks, r, n, n1)


def test_ratio_beyond_the_measured_bound_is_refused_behind_ru():
    """Beyond TRANSPORT_OHMIC_RATIO_MAX either way R_u > 0 is refused (the film starting in
    its slow state measured 4.4× at r = 1e-3); without R_u the full fit range runs."""
    rmax = surface.TRANSPORT_OHMIC_RATIO_MAX
    for r in (3 * rmax, 1 / (3 * rmax)):
        with pytest.raises(ValueError, match="behind R_u"):
            replace(_film(1.0, r), Ru_ohm=10.0).validate()
        _film(1.0, r).validate()
    replace(_film(1.0, rmax), Ru_ohm=10.0).validate()


# ------------------------------------------------------------- 12. fit round trip
ELECTRODE = Electrode(geometry="planar", area_mm2=AREA * 1e6)


@pytest.mark.slow
def test_fit_recovers_the_tau_ratio_and_reports_its_correlations():
    """Synthetic r = 10, w(½) = 0.3–30 over four rates: Γ, E0′, τ(½) and r come back within
    2 % from starts 10–20 % off and r = 1 (a fit at r = 1 first); the r–E0′
    correlation is reported."""
    tau = 0.3 / (f * 0.01)
    truth = SurfaceModel(couples=(SurfaceCouple(E0=0.05),), Gamma_mol_cm2=GAMMA,
                         tau_film_s=tau, tau_ratio=10.0)  # fmt: skip
    sweeps = []
    for v in (0.01, 0.1, 0.3, 1.0):
        wave = Waveform("CV", E_start=-0.45, E_vertex=0.55, scan_rate_V_s=v)
        sim = surface.simulate(truth, AREA, wave, points_per_volt=100)
        sweeps.append(fit.Sweep(f"{v} V/s", sim.potential, sim.current, wave, sim.time))
    start = replace(truth, Gamma_mol_cm2=1.15 * GAMMA, tau_film_s=0.85 * tau, tau_ratio=1.0,
                    couples=(SurfaceCouple(E0=0.04),))  # fmt: skip
    keys = ["S.Gamma", "ET1.E0", "S.tau_film", "S.tau_ratio"]
    out = fit.fit_sweeps(sweeps, start, ELECTRODE, keys, workers=1, time_limit_s=900.0)
    assert out.success
    for key in keys:
        assert out.values[key] == pytest.approx(truth.get(key), rel=0.02), key
    assert "S.tau_ratio" in out.correlation["ET1.E0"]
    assert "D(θ)" in out.model["regime"]
    groups = out.model["film_groups"]["0.1 V/s"]
    assert groups["tau_ratio"] == pytest.approx(out.values["S.tau_ratio"])


# ------------------------------------------------------------- interface
def test_tau_ratio_keys_bounds_and_refusals():
    """S.tau_ratio on a one-couple film (log, 1e-3–1e3, default 1); refused off a film,
    on a chain, in a mixed model, and when not a positive finite number."""
    film = _film(1.0)
    assert film.tau_ratio == 1.0
    assert "S.tau_ratio" in film.param_keys()
    assert "S.tau_ratio" in replace(film, couples=(SurfaceCouple(ks_s=3.0),)).param_keys()
    assert surface.bounds_for("S.tau_ratio") == (True, 1e-3, 1e3)
    assert film.with_value("S.tau_ratio", 7.0).get("S.tau_ratio") == 7.0
    chain = replace(film, couples=(SurfaceCouple(E0=-0.1), SurfaceCouple(E0=0.2)))
    assert "S.tau_ratio" not in chain.param_keys()
    assert "S.tau_ratio" not in SurfaceModel().param_keys()
    for bad, msg in ((SurfaceModel(tau_ratio=2.0), "finite film"),
                     (replace(chain, tau_ratio=2.0), "one-couple"),
                     (replace(film, tau_ratio=0.0), "positive"),
                     (replace(film, tau_ratio=math.nan), "positive"),
                     (replace(film, tau_ratio=True), "number")):  # fmt: skip
        with pytest.raises(ValueError, match=msg):
            bad.validate()


def test_mixed_model_refuses_a_d_theta_film():
    """FilmBlock keeps one D_ct."""
    sol = MechanismSpec("E", (SpeciesSpec("Ox", 1e-5, 0.0), SpeciesSpec("Red", 1e-5, 1e-9)),
                        (ElectronTransfer("Ox", "Red", 0.8, 1),))  # fmt: skip
    lay = SurfaceModel(couples=(SurfaceCouple(),), tau_film_s=1.0, tau_ratio=2.0)
    with pytest.raises(ValueError, match="tau_ratio must be 1"):
        MixedModel(sol, lay).validate()
    MixedModel(sol, replace(lay, tau_ratio=1.0)).validate()


def test_record_names_the_law_and_the_two_taus():
    """Regime, assumptions (equal-D_ct ones replaced) and film_groups' r, τ_red, τ_ox."""
    model = _film(1.0, 10.0, 3.0)
    card = surface.describe(model)
    assert "D(θ) exponential" in card["regime"] and "Crank 1975" in card["regime"]
    text = " ".join(card["assumptions"])
    assert "equal charge-transport D_ct" not in text and "stays diffusion with one" not in text
    assert "provisional" in text and "phenomenological" in text
    g = surface.film_groups(model, WAVE)
    assert g["tau_ratio"] == 10.0
    assert g["tau_red_s"] == pytest.approx(model.tau_film_s / math.sqrt(10))
    assert g["tau_ox_s"] == pytest.approx(model.tau_film_s * math.sqrt(10))
    nern = surface.film_groups(_film(1.0, 10.0), WAVE)
    assert nern["kappa"] == [math.inf] and nern["tau_ratio"] == 10.0
    assert surface.film_groups(_film(1.0), WAVE) is None  # r = 1, Nernstian: as before
    assert "equal charge-transport" in " ".join(surface.describe(_film(1.0))["assumptions"])


def test_a_nernstian_ratio_film_card_is_strict_json():
    """κ = Λ_f = ∞ on a Nernstian D(θ) film reached fit_folder's manifest as
    `Infinity`. The fit card says "inf" (provenance._finite_json), strict JSON, and the
    app's film-groups table still reads it."""
    import json
    from types import SimpleNamespace

    from app_parts import simulate_tab

    model = _film(1.0, 10.0)
    prepared = [SimpleNamespace(name="0.1 V/s", wave=WAVE)]
    card = fit._with_film_groups(surface.describe(model), model, prepared)
    assert card["film_groups"]["0.1 V/s"]["kappa"] == ["inf"]
    json.dumps(card, allow_nan=False)  # raised ValueError before the fix
    table = simulate_tab.film_groups_frame(card["film_groups"])
    assert list(table["κ"]) == ["inf"]


def test_tau_ratio_fit_range_is_the_validated_one_behind_ru():
    """Behind R_u > 0 validate refuses max(r, 1/r) > 100, so the fit range of
    S.tau_ratio is 1e-2–1e2 there (search_range, limits, start vector); 1e-3–1e3 at
    R_u = 0 as before. R_u is fittable only from a measured value > 0, so there is no
    "R_u fitted from 0" case."""
    behind = replace(_film(5.0, 10.0), Ru_ohm=500.0)
    assert fit.search_range(behind, "S.tau_ratio") == (True, 1e-2, 1e2, 10.0)
    assert fit.search_range(_film(5.0, 10.0), "S.tau_ratio") == (True, 1e-3, 1e3, 10.0)
    with pytest.raises(ValueError, match="inside the model's range"):
        fit.check_limits(behind, ["S.tau_ratio"], {"S.tau_ratio": (1e-3, 50.0)})
    _, (lo, hi) = fit._start_vector(behind, ["S.tau_ratio"])
    assert (lo[0], hi[0]) == (-2.0, 2.0)
    _, (lo, hi) = fit._start_vector(behind, ["S.tau_ratio", "S.Ru_ohm"])
    assert (lo[0], hi[0]) == (-2.0, 2.0)
    assert "S.Ru_ohm" not in fit.fit_keys(_film(5.0, 10.0))  # fit() refuses it at R_u = 0
    _, (lo, hi) = fit._start_vector(_film(5.0, 10.0), ["S.tau_ratio"])
    assert (lo[0], hi[0]) == (-3.0, 3.0)


def test_a_non_numeric_ru_is_refused_as_such_with_a_ratio():
    """r ≠ 1 and R_u = '100' gave a TypeError from the ratio's R_u
    comparison instead of R_u's own ValueError."""
    with pytest.raises(ValueError, match="Ru must be a number"):
        replace(_film(5.0, 10.0), Ru_ohm="100").validate()


def test_fit_yaml_writes_the_ratio_only_when_set():
    """A file without tau_ratio loads as r = 1; r ≠ 1 round-trips; r = 1 writes no key."""
    for r in (1.0, 10.0):
        cfg = config.FitConfig(_film(1.0, r), Electrode(), WAVE, ["S.Gamma"])
        text = config.to_yaml(cfg)
        assert ("tau_ratio" in text) == (r != 1.0)
        assert config.from_yaml(text).chemistry.tau_ratio == r


def test_text_round_trip_keeps_the_ratio():
    """The text has no D(θ) field yet: rebuilding a one-couple film from its text with
    the model as base keeps r; a chain drops it with a note."""
    model = _film(1.0, 10.0)
    scheme, _ = notation.scheme_of(model)
    values = notation.values_of(model, scheme)
    assert notation.build(scheme, values, base=model).model.tau_ratio == 10.0
    chain = replace(model, tau_ratio=1.0, couples=(SurfaceCouple(E0=-0.1), SurfaceCouple(E0=0.2)))
    scheme2, _ = notation.scheme_of(chain)
    built = notation.build(scheme2, notation.values_of(chain, scheme2), base=model)
    assert built.model.tau_ratio == 1.0 and any("D(θ)" in n for n in built.notes)
