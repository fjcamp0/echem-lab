"""The Gaussian E⁰′-dispersion quadrature, measured and pinned.

Validation logic. `surface._dispersion_nodes` integrates the Gaussian site population of
Clark & Bowden 1997 (Langmuir 13 (1997) 559–565: the paper gives the population, σ = 2,
20, 40 mV, and prints no rule) on a uniform grid over ±5σ (DISPERSION_SPAN), spaced at most
RT/(4nF), at least 21 nodes, the weights the Gaussian renormalised to 1. The rule is
echem-lab's own; a scan of σ, span and spacing measured it, and this file pins what it
found:

- the error stays within the Gaussian mass outside ±5σ, erfc(5/√2) = 5.7e-7: on a
  reversible layer, against the exact convolution, the peak and the whole curve are off
  by 2.1e-7 (σ 20 mV) to 5.4e-7 (σ 300 mV) of the peak, 5e-9 at 2 mV, the peak too high
  (renormalisation moves the tail mass onto sites nearer the peak);
- the spacing error is of the same order and opposite in sign (full Gaussian weights on
  the end nodes): halving the spacing moves the result by ≤ 1.3e-7 of the peak and
  further from the exact value, towards the continuous truncation error (5.3e-7 at
  20 mV);
- a wider span removes the error (6σ: ≤ 1.9e-9; 8σ: round-off);
- E_p and W½ move by less than 0.03 µV on the reversible layer at every σ.

At any σ measured the shipped rule is ≥ 1,700× inside the 0.1 % / 0.1 mV of the resolution
check.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import erfc, expit

from echemlab import surface
from echemlab.params import Waveform
from echemlab.surface import FARADAY, GAS_CONSTANT, SurfaceCouple, SurfaceModel

F_RT = FARADAY / (GAS_CONSTANT * 298.15)


def _rule(sigma, span=None, divide=1.0):
    """Shifts and weights of the shipped rule, or of the same rule at another span or
    spacing (span in σ, spacing ÷ divide), as the scan that measured the rule built them."""
    model = SurfaceModel(sigma_E0_V=sigma)
    if span is None and divide == 1.0:
        return surface._dispersion_nodes(model)
    span = surface.DISPERSION_SPAN if span is None else span
    spacing = GAS_CONSTANT * model.T_K / (4 * surface.effective_n(model) * FARADAY) / divide
    count = max(surface.MIN_DISPERSION_NODES, 2 * math.ceil(span * sigma / spacing) + 1)
    shifts = np.linspace(-span * sigma, span * sigma, count)
    w = np.exp(-0.5 * (shifts / sigma) ** 2)
    return shifts, w / w.sum()


def _psi(E, shifts, w):
    """Reversible Langmuir peak function θ(1 − θ) averaged over the sites."""
    th = expit(F_RT * (E[:, None] - shifts[None, :]))
    return (th * (1 - th)) @ w


def _psi_exact(E, sigma):
    """∫ g(ε) θ(1 − θ)(E − ε) dε by adaptive quadrature over ±12σ."""
    out = []
    for e in E:

        def f(d, e=e):
            """Gaussian × Langmuir peak function at shift d."""
            p = expit(F_RT * (e - d))
            return p * (1 - p) * math.exp(-0.5 * (d / sigma) ** 2)

        pts = [x for x in (e - 40 / F_RT, e, e + 40 / F_RT) if abs(x) < 12 * sigma]
        out.append(quad(f, -12 * sigma, 12 * sigma, points=pts or None, limit=400,
                        epsabs=0, epsrel=1e-13)[0])  # fmt: skip
    return np.array(out) / (sigma * math.sqrt(2 * math.pi))


def test_the_shipped_rule():
    """5σ, spacing ≤ RT/4F for n = 1, ≥ 21 nodes, Gaussian weights summing to 1: 33 nodes
    at σ = 20 mV, 21 at 2 mV (the floor), 157 at 100 mV."""
    assert surface.DISPERSION_SPAN == 5.0 and surface.MIN_DISPERSION_NODES == 21
    for sigma, count in ((0.002, 21), (0.02, 33), (0.1, 157)):
        shifts, w = _rule(sigma)
        assert len(shifts) == count
        assert shifts[-1] == pytest.approx(5 * sigma) and shifts[0] == pytest.approx(-5 * sigma)
        assert np.diff(shifts).max() <= 1 / (4 * F_RT) * (1 + 1e-12) or count == 21
        assert w.sum() == pytest.approx(1, abs=1e-15)
    assert erfc(5 / math.sqrt(2)) == pytest.approx(5.733e-7, rel=1e-3)  # truncated mass


@pytest.mark.parametrize("sigma, measured", [(0.002, 5.0e-9), (0.02, 2.1e-7), (0.1, 4.8e-7),
                                             (0.3, 5.4e-7)])  # fmt: skip
def test_reversible_error_is_within_the_truncated_mass(sigma, measured):
    """Against the exact convolution on a 1 mV grid over the peak: the shipped rule within
    the truncated mass erfc(5/√2) = 5.7e-7 of the peak (measured `measured`); spacing ÷2
    moves it by < 2e-7 and no closer to the exact value; span 8σ is exact to 1e-13."""
    half = 1.3 * max(0.0453, 1.18 * sigma) + 0.01
    E = np.arange(-half, half + 1e-12, 1e-3)
    exact = _psi_exact(E, sigma)
    top = exact.max()
    err = {}
    for key, kw in (("shipped", {}), ("half spacing", {"divide": 2.0}), ("8 sigma", {"span": 8.0})):
        err[key] = np.max(np.abs(_psi(E, *_rule(sigma, **kw)) - exact)) / top
    assert err["shipped"] <= erfc(5 / math.sqrt(2))
    assert err["shipped"] == pytest.approx(measured, rel=0.1)
    moved = np.max(np.abs(_psi(E, *_rule(sigma, divide=2.0)) - _psi(E, *_rule(sigma)))) / top
    assert moved < 2e-7
    assert err["half spacing"] >= err["shipped"] * (1 - 1e-6)
    assert err["8 sigma"] < 1e-13


@pytest.mark.parametrize("sigma", [0.02, 0.3])
def test_reversible_peak_potential_and_width_do_not_move(sigma):
    """E_p and W½ of the shipped rule against span 8σ at spacing ÷4 (the reference rule):
    within 0.1 µV (measured ≤ 0.015 µV), on a 0.05 mV grid."""
    half = 1.3 * max(0.0453, 1.18 * sigma) + 0.01
    E = np.arange(-half, half + 1e-12, 5e-5)

    def metrics(psi):
        """E_p and W½ (V) of a single peak, half points by interpolation."""
        k = int(np.argmax(psi))
        h = psi[k] / 2
        j0 = np.flatnonzero(psi[:k] < h)[-1]
        j1 = k + np.flatnonzero(psi[k:] < h)[0]
        lo = np.interp(h, psi[j0 : j0 + 2], E[j0 : j0 + 2])
        hi = np.interp(h, psi[j1 - 1 : j1 + 1][::-1], E[j1 - 1 : j1 + 1][::-1])
        a, b, c = psi[k - 1 : k + 2]
        return E[k] + 0.5 * (a - c) / (a - 2 * b + c) * (E[k + 1] - E[k]), hi - lo

    ep, w = metrics(_psi(E, *_rule(sigma)))
    ep_ref, w_ref = metrics(_psi(E, *_rule(sigma, span=8.0, divide=4.0)))
    assert abs(ep - ep_ref) <= 1e-7 and abs(w - w_ref) <= 1e-7


@pytest.mark.slow
def test_kinetic_layer_on_the_core_is_converged_in_the_rule(monkeypatch):
    """k_s = 1 s⁻¹, σ = 20 mV, 0.1 V/s on the native core: the shipped rule against span 8σ
    within 1e-6 of i_p over the whole CV (measured 2.3e-7, the reversible layer's truncation
    error at this σ: the kinetics do not change what the rule misses). ~3–5 s."""
    model = SurfaceModel(couples=(SurfaceCouple(ks_s=1.0),), Gamma_mol_cm2=1e-10,
                         sigma_E0_V=0.02)  # fmt: skip
    wave = Waveform("CV", E_start=-0.56, E_vertex=0.56, scan_rate_V_s=0.1)
    base = surface.simulate(model, 1e-6, wave, points_per_volt=2000)
    assert base.metadata["surface_path"].startswith("native core")
    monkeypatch.setattr(surface, "_dispersion_nodes", lambda m: _rule(m.sigma_E0_V, span=8.0))
    wide = surface.simulate(model, 1e-6, wave, points_per_volt=2000)
    dev = np.max(np.abs(base.current - wide.current)) / np.max(np.abs(wide.current))
    assert dev <= 1e-6
