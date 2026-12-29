"""peak_scale_V for kinetic layers with interaction coefficients.

The step limit and the negligible-R_u test read peak_scale_V as the narrowest FWHM a
layer can draw. A kinetic Laviron–Roullier layer narrows past 2.45 RT/nF in two ways:
truncation under repulsion (0.63 of the old scale measured at α 0.99, λ -5, μ 5)
and self-acceleration (a rate exponent growing with conversion, c = 2(λ - μ) or 2(β - γ)).
References: the irreversible self-accelerating peak written as an ODE here and solved by
solve_ivp (independent of the closed form in surface._autocatalytic_width); FWHM of the
simulated CV against the scale.
"""

import math
from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from echemlab import surface
from echemlab.params import Waveform
from echemlab.surface import FARADAY, GAS_CONSTANT, SurfaceCouple, SurfaceModel

AREA = 1e-6  # m², 1 mm²
CV = Waveform("CV", 1.0, -1.0, 1.0)
TIMES = np.linspace(0.0, 4.0, 40001)  # 0.1 mV per sample
FWD = TIMES <= 2.0


def _fwhm(E, i):
    """FWHM (V) of the largest positive peak of i, linear interpolation at half height."""
    k = int(np.argmax(i))
    half = 0.5 * i[k]
    a, b = k, k
    while a > 0 and i[a] > half:
        a -= 1
    while b < len(i) - 1 and i[b] > half:
        b += 1
    assert 0 < a and b < len(i) - 1, "peak not inside the window"
    ea = np.interp(half, [i[a], i[a + 1]], [E[a], E[a + 1]])
    eb = np.interp(half, [i[b], i[b - 1]], [E[b], E[b - 1]])
    return abs(eb - ea)


def _model(alpha, ks, lam=0.0, mu=0.0, beta=0.0, gamma=0.0):
    """One BV couple at E0' = 0 with Laviron–Roullier coefficients."""
    return SurfaceModel(
        couples=(SurfaceCouple(ks_s=ks, alpha=alpha),), lam=lam, mu=mu, beta=beta, gamma=gamma
    )


def _ode_width(c):
    """FWHM in ξ of dθ/dξ = e^{ξ + cθ}(1 - θ), integrated from rest (independent reference)."""
    xi = np.linspace(-30.0, 8.0, 380001)
    sol = solve_ivp(
        lambda x, th: np.exp(x + c * th) * (1 - th),
        (xi[0], xi[-1]),
        [0.0],
        t_eval=xi,
        method="Radau",
        rtol=1e-12,
        atol=1e-15,
    )
    th = sol.y[0]
    i = np.exp(xi + c * th) * (1 - th)
    return _fwhm(xi, i)


def test_autocatalytic_width_c0_is_irreversible_peak():
    """c = 0: FWHM of exp(y - e^y), 2·(roots of y - e^y = -1 - ln 2) apart = 2.4464."""
    lo = brentq(lambda y: y - math.exp(y) + 1 + math.log(2), -5, 0)
    hi = brentq(lambda y: y - math.exp(y) + 1 + math.log(2), 0, 5)
    assert surface._autocatalytic_width(0.0) == pytest.approx(hi - lo, rel=1e-12)
    assert surface._autocatalytic_width(1e-9) == pytest.approx(hi - lo, rel=1e-8)


@pytest.mark.parametrize("c", [1.0, 2.0, 4.0])
def test_autocatalytic_width_matches_ode(c):
    """The closed form W(c) against the ODE integrated directly (1e-4: sampling of ξ)."""
    assert surface._autocatalytic_width(c) == pytest.approx(_ode_width(c), rel=1e-4)


def test_frumkin_solver_escapes_newton_two_cycle():
    """λ -5, μ 5 (g -10) at E0' + 0.1743 V: Newton fell into a 2-cycle inside the bracket
    (u ≈ -2.97 ↔ 6.78) and raised "did not converge"; both solvers now reach the root."""
    model = _model(0.99, 100.0, lam=-5.0, mu=5.0)
    E = 0.1742812156721839
    x_r, x_o, _ = surface._frumkin_point(model, E)
    u = math.log(x_o / x_r)
    c = float(surface._frumkin_centre_target(model, E))
    assert u - model.g * math.tanh(0.5 * u) == pytest.approx(c, abs=1e-12)
    u_vec = surface._frumkin_logit(model, np.array([E, 0.0, -0.3]))
    assert u_vec[0] == pytest.approx(u, abs=1e-12)


def test_strong_repulsion_kinetic_layer_runs():
    """A case once refused (α 0.99, k_s 1e4, λ -5, μ 5) now runs; reduction Q = FAΓ (the
    reoxidation, α' 0.01 on a g -10 isotherm, is not complete by +1 V: Q_ox < FAΓ)."""
    model = _model(0.99, 1e4, lam=-5.0, mu=5.0)
    res = surface.simulate(model, AREA, CV, TIMES)
    q = FARADAY * AREA * model.Gamma_mol_cm2 * surface.MOL_CM2_TO_MOL_M2
    i = res.current
    q_red = -np.trapezoid(np.where(FWD, i, 0.0), TIMES)
    q_ox = np.trapezoid(np.where(~FWD, i, 0.0), TIMES)
    assert q_red == pytest.approx(q, rel=1e-3)
    assert 0.5 * q < q_ox < q


# (α, k_s, λ, μ, β, γ): points that fell below the old scale (0.985, 0.956, 0.703, 0.869,
# 0.633, 0.857), a g -20 point (0.52) and two self-accelerating ones (c 2, both 0.95)
NARROW = [
    (0.9, 1e2, 0.0, 4.0, 0.0, 0.0),
    (0.9, 1e2, 0.0, 5.0, 0.0, 0.0),
    (0.9, 1e2, -5.0, 5.0, 0.0, 0.0),
    (0.99, 1e2, 0.0, 5.0, 0.0, 0.0),
    (0.99, 1e2, -5.0, 5.0, 0.0, 0.0),
    (0.99, 1e4, 0.0, 5.0, 0.0, 0.0),
    (0.99, 1e4, -10.0, 10.0, 0.0, 0.0),
    (0.5, 1.0, 1.0, 0.0, 0.0, 1.0),
    (0.5, 1.0, 0.0, 1.0, 1.0, 0.0),
]


@pytest.mark.parametrize("alpha, ks, lam, mu, beta, gamma", NARROW)
def test_peak_scale_below_every_drawn_width(alpha, ks, lam, mu, beta, gamma):
    """FWHM of both peaks ≥ peak_scale_V (the old 2.45 RT/F was above the first seven)."""
    model = _model(alpha, ks, lam, mu, beta, gamma)
    res = surface.simulate(model, AREA, CV, TIMES)
    scale = surface.peak_scale_V(model)
    w_red = _fwhm(res.potential[FWD], -res.current[FWD])
    w_ox = _fwhm(res.potential[~FWD], res.current[~FWD])
    assert min(w_red, w_ox) >= scale
    assert surface._peak_scale_bounds(model)


def test_peak_scale_unchanged_outside_the_class():
    """Nernstian, interaction-free and mild kinetic layers keep the old value bit for bit."""
    base = 2.45 * GAS_CONSTANT * 298.15 / FARADAY
    for model in (
        SurfaceModel(lam=-5.0, mu=5.0),  # Nernstian repulsion
        SurfaceModel(couples=(SurfaceCouple(ks_s=1.0, alpha=0.9),)),
        _model(0.5, 1.0, mu=0.5),  # repulsion within g ≥ -2, no self-acceleration
        _model(0.9, 1.0, lam=-1.0, gamma=1.0),  # g -2, c_red -2, c_ox -2
    ):
        assert surface.peak_scale_V(model, narrowed=False) == base
    att = _model(0.5, 1.0, lam=1.0)
    w = surface._frumkin_width(1.0) / surface._frumkin_width(0.0)
    assert surface.peak_scale_V(att) == 2.45 * w * GAS_CONSTANT * 298.15 / FARADAY


def test_peak_scale_floor_and_runaway_refusal():
    """λ = γ = 5 (c_ox 10) runs away (FWHM 0.0028 of 2.45 RT/F): the scale stays at the
    floor (step cost ≤ 4×), it bounds nothing, and a tiny R_u is no longer "negligible"."""
    base = 2.45 * GAS_CONSTANT * 298.15 / FARADAY
    runaway = _model(0.5, 148.4, lam=5.0, gamma=5.0)
    assert surface.peak_scale_V(runaway) == pytest.approx(surface.KINETIC_WIDTH_FLOOR * base)
    assert not surface._peak_scale_bounds(runaway)
    wave = Waveform("CV", 0.5, -0.5, 0.1)
    times = np.linspace(0.0, 20.0, 201)
    for model, negligible in ((runaway, False), (_model(0.5, 148.4, lam=1.0, gamma=1.0), True)):
        tiny = replace(model, Ru_ohm=1e-9)
        assert surface.ohmic_negligible(tiny, AREA, wave, 0.0) is negligible
        # the CPE's negligible test has its own guard (Q 1 nF, α 0.9)
        assert surface._cpe_negligible(tiny, AREA, wave, times, 1e-9, 0.9) is negligible


def test_self_acceleration_past_the_resolved_range_bounds_nothing():
    """c_red 12 on a g 1.99 layer (α 0.99, k_s 1e-4, β 3, γ -3,
    λ -1.01, μ 3) draws a 15 µV peak; reading W(c) as W(8) gave a 33.6 µV "bound" (the
    Frumkin narrowing) and a tiny R_u was taken as negligible."""
    model = _model(0.99, 1e-4, lam=-1.01, mu=3.0, beta=3.0, gamma=-3.0)
    assert surface._kinetic_width_factor(model) == 0.0
    assert not surface._peak_scale_bounds(model)
    tiny = replace(model, Ru_ohm=1e-8)
    assert not surface.ohmic_negligible(tiny, AREA, CV, 0.0)
