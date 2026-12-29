"""A closed-form oracle for the surface redox chain S0 ⇌ S1 ⇌ S2.

Validation logic. Each couple of a chain is Laviron 1979's layer law; the chain itself had
no source (manual §11.10.3). Laviron 1983 (J. Electroanal. Chem. 146 (1983) 15–36, Part
VIII, p. 30, eqs. 79–84, read on the page render) states that a 2e⁻ surface reaction with
its intermediate at equilibrium "behaves thus as a simple 2 e reaction" of two successive
one-electron couples at E_r1 and E_r2, and defines ρ_s = exp[(F/2RT)(E_r1 − E_r2)] (eq. 83),
whose square is the global constant of semiquinone formation (p. 30, under eq. 84). It
prints no i–E curve.

The oracle (echem-lab's own derivation). For a reversible chain with one electron per
couple, Nernst on each couple (Laviron 1983 eqs. 7–13, p. 17) fixes the populations
p₀ : p₁ : p₂ = 1 : e^{f(E−E₁)} : e^{f(E−E₁)+f(E−E₂)}, f = F/RT. The charge per site is
z = ⟨N⟩ = (p₁ + 2p₂)/(p₀ + p₁ + p₂), and since ln p_N is linear in E with slope fN,
dz/dE = f·Var(N): on a sweep at v, i = (F²vAΓ/RT)·Var(N) (Laviron 1979's single-couple
n²F²vAΓ/4RT is the Var = 1/4 case). With x = f(E − E_m), E_m = (E₁ + E₂)/2 and
a = e^{f(E₂−E₁)/2} = ρ_s:

    Var(N) = 2cosh x/(a + 2cosh x) − 4sinh²x/(a + 2cosh x)².

Its value at x = 0 is 2/(a + 2) and its curvature there has the sign of a − 4, so:

- one peak at E_m, of height (F²vAΓ/RT)·2/(a + 2), when ρ_s ≤ 4, i.e.
  E₂ − E₁ ≤ (RT/F)·ln 16 = 71.2 mV at 25 °C; two peaks above it;
- at E₂ − E₁ = (RT/F)·ln 4 (ρ_s = 2) the chain is exactly two independent one-electron
  sites at E_m (populations 1 : 2y : y², y = e^x): height twice the one-electron peak,
  width 90.6 mV. This is the surface analogue of the statistical ΔE⁰ = (RT/F)·ln 4 of
  two non-interacting centres; derived here and checked below, not taken from a paper;
- E₂ − E₁ → −∞ (inverted potentials) tends to one two-electron couple: height 4× the
  one-electron peak, width 45.3 mV.

Checked: the reversible chain's closed-form path (surface.simulate) to round-off, and the
kinetic chain on the native core (layers.SurfaceLayerBlock) at k_s = 1e6 s⁻¹, whose
deviation from the oracle is the kinetic lag (∝ 1/k_s), against the interval-averaged
oracle on the same output times.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from echemlab import surface
from echemlab.params import Waveform
from echemlab.surface import FARADAY, GAS_CONSTANT, SurfaceCouple, SurfaceModel

T = 298.15
F_RT = FARADAY / (GAS_CONSTANT * T)
AREA = 1e-6  # m²
GAMMA = 1e-10  # mol cm⁻²
V = 0.1  # V s⁻¹
FAG = FARADAY * AREA * GAMMA * 1e4  # C, FAΓ
ONE_E_PEAK = FAG * F_RT * V / 4  # A, Laviron 1979's reversible one-electron peak
LN4 = math.log(4) / F_RT  # V, 35.6 mV
LN16 = math.log(16) / F_RT  # V, 71.2 mV


def _z(E, e1, e2):
    """Electrons removed per site at Nernstian equilibrium, (p₁ + 2p₂)/(p₀ + p₁ + p₂)."""
    a1 = F_RT * (np.asarray(E, float) - e1)
    a2 = a1 + F_RT * (np.asarray(E, float) - e2)
    top = np.maximum(0.0, np.maximum(a1, a2))  # scaled, so no exponential overflows
    p0, p1, p2 = np.exp(-top), np.exp(a1 - top), np.exp(a2 - top)
    return (p1 + 2 * p2) / (p0 + p1 + p2)


def _var(E, e1, e2):
    """Var(N) of the closed form, in x = f(E − E_m) and ρ_s = e^{f(e2−e1)/2}."""
    x = F_RT * (np.asarray(E, float) - (e1 + e2) / 2)
    a = math.exp(F_RT * (e2 - e1) / 2)
    z = a + 2 * np.cosh(x)
    return 2 * np.cosh(x) / z - 4 * np.sinh(x) ** 2 / z**2


def _potential(t, wave):
    """E(t) of a one-cycle CV."""
    t_v = abs(wave.E_vertex - wave.E_start) / wave.scan_rate_V_s
    s = math.copysign(1.0, wave.E_vertex - wave.E_start)
    v = wave.scan_rate_V_s
    return np.where(t <= t_v, wave.E_start + s * v * t, wave.E_vertex - s * v * (t - t_v))


def _averaged(t, wave, e1, e2):
    """The oracle as simulate reports a layer: FAΓ·Δz/Δt over bins whose edges are the
    midpoints between output times, the first and last times closing the ends."""
    mid = (t[1:] + t[:-1]) / 2
    lo, hi = np.r_[t[0], mid], np.r_[mid, t[-1]]
    return FAG * (_z(_potential(hi, wave), e1, e2) - _z(_potential(lo, wave), e1, e2)) / (hi - lo)


def _run(e2, ks=math.inf):
    """A two-couple chain, E₁⁰ = 0, E₂⁰ = e2, one CV through both waves; (result, wave)."""
    model = SurfaceModel(couples=(SurfaceCouple(E0=0.0, ks_s=ks), SurfaceCouple(E0=e2, ks_s=ks)),
                         Gamma_mol_cm2=GAMMA)  # fmt: skip
    wave = Waveform("CV", E_start=-0.5, E_vertex=0.5 + max(e2, 0.0), scan_rate_V_s=V)
    return surface.simulate(model, AREA, wave), wave


def _forward_peaks(E, i):
    """Potentials of the local maxima of the forward sweep's current above 1 % of its top."""
    k = np.flatnonzero((i[1:-1] > i[:-2]) & (i[1:-1] >= i[2:]) & (i[1:-1] > 0.01 * i.max()))
    return E[k + 1]


def _width(E, i):
    """Full width at half height of a single forward peak, by linear interpolation."""
    k = int(np.argmax(i))
    half = i[k] / 2
    j0 = np.flatnonzero(i[:k] < half)[-1]
    j1 = k + np.flatnonzero(i[k:] < half)[0]
    e_lo = np.interp(half, i[j0 : j0 + 2], E[j0 : j0 + 2])
    e_hi = np.interp(half, i[j1 - 1 : j1 + 1][::-1], E[j1 - 1 : j1 + 1][::-1])
    return e_hi - e_lo


# ------------------------------------------------------------------ the oracle itself
def test_the_closed_form_variance_is_the_slope_of_the_populations():
    """f·Var(N) = dz/dE (central differences of the populations, h = 1 µV: 1e-7 relative,
    1e-9 V⁻¹ absolute for the round-off of z ≈ 2 over 2h), and
    p₁²/(p₀p₂) = ρ_s² at every E (Laviron 1983's semiquinone constant, p. 30)."""
    E = np.linspace(-0.3, 0.5, 801)
    for e2 in (0.35, LN16, LN4, 0.0, -0.2):
        h = 1e-6
        slope = (_z(E + h, 0.0, e2) - _z(E - h, 0.0, e2)) / (2 * h)
        assert np.allclose(slope, F_RT * _var(E, 0.0, e2), rtol=1e-7, atol=1e-9)
        a1 = F_RT * E
        p0, p1, p2 = np.ones_like(E), np.exp(a1), np.exp(a1 + F_RT * (E - e2))
        assert np.allclose(p1**2 / (p0 * p2), math.exp(F_RT * e2), rtol=1e-12)


def test_ln4_separation_is_two_independent_one_electron_sites():
    """ρ_s = 2: Var(N) = 2·y/(1 + y)², y = e^{f(E − E_m)}, two Langmuir sites at E_m, to
    round-off; peak 2× the one-electron peak, width 2·ln(3 + 2√2)·RT/F = 90.6 mV."""
    E = np.linspace(-0.4, 0.4, 4001)
    e_m = LN4 / 2
    y = np.exp(F_RT * (E - e_m))
    assert np.allclose(_var(E, 0.0, LN4), 2 * y / (1 + y) ** 2, rtol=1e-12, atol=1e-15)
    assert 2 * math.log(3 + 2 * math.sqrt(2)) / F_RT == pytest.approx(0.0906, abs=1e-4)


def test_one_peak_up_to_ln16_and_two_beyond():
    """The curvature of Var(N) at E_m has the sign of ρ_s − 4: one peak of height
    2/(ρ_s + 2) at E_m for E₂ − E₁ ≤ (RT/F)·ln 16, two peaks beyond."""
    E = np.linspace(-0.3, 0.5, 80001)
    for e2 in (-0.2, 0.0, LN4, 0.9 * LN16, LN16):
        var = _var(E, 0.0, e2)
        a = math.exp(F_RT * e2 / 2)
        assert len(_forward_peaks(E, var)) == 1, e2
        assert var.max() == pytest.approx(2 / (a + 2), rel=1e-6)
        assert E[np.argmax(var)] == pytest.approx(e2 / 2, abs=2e-5)
    for e2 in (1.1 * LN16, 0.1, 0.35):
        assert len(_forward_peaks(E, _var(E, 0.0, e2))) == 2, e2


# ------------------------------------------------------------------ the simulator
@pytest.mark.parametrize("e2", [0.35, 0.1, LN16, LN4, 0.0, -0.4])
def test_reversible_chain_is_the_oracle(e2):
    """The reversible chain's closed-form path equals the interval-averaged oracle to
    round-off (measured ≤ 1.7e-13 of the peak) on both sweeps."""
    res, wave = _run(e2)
    ref = _averaged(res.time, wave, 0.0, e2)
    assert np.max(np.abs(res.current - ref)) <= 1e-11 * np.max(np.abs(ref))


@pytest.mark.parametrize(
    "e2, tol",
    [(0.35, 2e-6), (LN4, 3e-6), (0.0, 5e-6), (-0.4, 3e-4)],
)  # fmt: skip
def test_fast_kinetic_chain_on_the_core_tends_to_the_oracle(e2, tol):
    """k_s = 1e6 s⁻¹ on the native core (layer block): within tol of the peak of the
    oracle (measured 9.5e-7 two peaks, 1.3e-6 at ln 4, 2.7e-6 merged; 1.8e-4 inverted,
    where the two-electron step runs through an intermediate at ~e^{-8} and lags more)."""
    res, wave = _run(e2, 1e6)
    assert res.metadata["surface_path"].startswith("native core")
    ref = _averaged(res.time, wave, 0.0, e2)
    assert np.max(np.abs(res.current - ref)) <= tol * np.max(np.abs(ref))


def test_kinetic_chain_deviation_is_the_kinetic_lag():
    """At E₂ − E₁ = 0 the deviation from the oracle scales as 1/k_s (measured 2.66e-4 at
    1e4, 2.66e-6 at 1e6: ratio 100.0), so it is the finite rate, not the integrator."""
    dev = {}
    for ks in (1e4, 1e6):
        res, wave = _run(0.0, ks)
        ref = _averaged(res.time, wave, 0.0, 0.0)
        dev[ks] = np.max(np.abs(res.current - ref)) / np.max(np.abs(ref))
    assert dev[1e4] / dev[1e6] == pytest.approx(100, rel=0.02)


@pytest.mark.parametrize(
    "e2, peaks, height, width_mV",
    [
        (0.35, 2, 1.0, None),  # two separate one-electron waves (Laviron 1979)
        (LN4, 1, 2.0, 90.6),  # two independent sites at E_m
        (0.0, 1, 8 / 3, None),  # merged: 2/(1 + 2) of F²vAΓ/RT
        (-0.4, 1, 4.0, 45.3),  # inverted: one two-electron couple
    ],
)
def test_simulated_chain_peaks_follow_the_closed_form(e2, peaks, height, width_mV):
    """Number of forward peaks, top height in one-electron peaks (to 5e-4: the 0.25 mV
    output grid) and, where the closed form gives it, the width (to 0.3 mV)."""
    res, _ = _run(e2)
    n = len(res.time) // 2
    E, i = res.potential[:n], res.current[:n]
    assert len(_forward_peaks(E, i)) == peaks
    assert i.max() / ONE_E_PEAK == pytest.approx(height, rel=5e-4)
    if width_mV is not None:
        assert 1e3 * _width(E, i) == pytest.approx(width_mV, abs=0.3)
