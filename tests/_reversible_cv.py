"""Reversible planar CV by semi-integration: the reference for the core's CV checks.

It gives the peak height, ΔE_p and E_mid of a reversible couple.

A Nernstian couple O + e⁻ ⇌ R, planar semi-infinite diffusion, R absent from the bulk,
start far positive of E⁰. With ξ = √(D_O/D_R) the surface concentration of O is fixed by
the potential alone: c_O(0)/c* = 1 − μ, μ(θ) = 1/(1 + ξ·e^θ), θ = F(E − E⁰)/RT (Nernst
plus c_R(0) = ξ·(c* − c_O(0)), which equal-time semi-integrals of the two fluxes give:
Bard & Faulkner 2001 §6.2.1, Oldham & Spanier's semi-integral form). The dimensionless
current χ = i/(nFAc*√(D_O·Fv/RT)) is the semi-derivative of μ in s = (Fv/RT)·t:
χ = d/ds ∫₀^s μ(σ)/√(π(s − σ)) dσ. Randles–Ševčík is χ_p = 0.4463 (equal D or not).

The semi-integral is a product-trapezoid convolution (μ piecewise linear on a uniform s
grid, the kernel integrated exactly: weights (4/3)[(n+1)^{3/2} − 2n^{3/2} + (n−1)^{3/2}]·√h,
second differences of (4/3)v^{3/2}, whose second derivative is v^{−1/2}), done by FFT; the
derivative is a central difference. Both are second order in h; `reversible_cv` runs at h
and h/2 and returns the Richardson value (4·f(h/2) − f(h))/3 of every peak quantity.

Checked (tests/test_core_weights.py): Nicholson & Shain 1964 Table II (p. 710, read on the
rendered PDF) ΔE_p = 57.8 mV at E_λ − E_1/2 = 300 mV, and χ_p = 0.4463 (their Table I).
"""

import numpy as np

F_RT = 96485.33212 / (8.314462618 * 298.15)  # 1/V, the core's T (solution.T_K)


def _chi(theta_start: float, s_lambda: float, h: float, xi: float):
    """θ(s) and χ(s) on a uniform s grid with step h (s_λ a grid node: the vertex)."""
    n_half = round(s_lambda / h)
    s = np.arange(2 * n_half + 1) * h
    theta = theta_start - np.minimum(s, 2 * s_lambda - s)  # down to the vertex, then back
    mu = 1.0 / (1.0 + xi * np.exp(theta))
    n = np.arange(len(s), dtype=float)
    w = (4.0 / 3.0) * ((n + 1) ** 1.5 - 2 * n**1.5 + np.abs(n - 1) ** 1.5)
    w[0] = 4.0 / 3.0
    w *= np.sqrt(h / np.pi)
    size = 2 * len(s)
    semi = np.fft.irfft(np.fft.rfft(mu, size) * np.fft.rfft(w, size), size)[: len(s)]
    return theta, np.gradient(semi, h)


def _peaks(theta, chi):
    """θ and χ of the cathodic (min θ side, χ > 0) and anodic (χ < 0) peaks, by parabola."""
    out = []
    for sign in (1.0, -1.0):
        k = int(np.argmax(sign * chi))
        a, b, c = sign * chi[k - 1 : k + 2]
        d = 0.5 * (a - c) / (a - 2 * b + c)  # vertex offset in grid steps
        out += [theta[k] + d * (theta[k + 1] - theta[k - 1]) / 2, sign * (b - 0.25 * (a - c) * d)]
    return out


def reversible_cv(lambda_mV: float, ratio_dr_do: float = 1.0, h: float = 2e-3) -> dict:
    """Peak potentials and E_mid (mV vs E⁰), E_1/2, ΔE_p and χ of both peaks, at 298.15 K.

    `lambda_mV` is E_1/2 − E_λ (the vertex past the cathodic wave); the scan starts at
    E_1/2 + 500 mV. ratio_dr_do = D_R/D_O.
    """
    xi = 1.0 / np.sqrt(ratio_dr_do)
    shift = np.log(xi)  # θ at E_1/2 is −ln ξ: E_1/2 − E⁰ = (RT/2F)·ln(D_R/D_O)
    th0, s_lam = 0.5 * F_RT - shift, (0.5 + lambda_mV * 1e-3) * F_RT
    runs = [_peaks(*_chi(th0, s_lam, hh, xi)) for hh in (h, h / 2)]
    tc, chic, ta, chia = [(4 * b - a) / 3 for a, b in zip(*runs)]
    to_mV = 1e3 / F_RT
    Epc, Epa = tc * to_mV, ta * to_mV
    return dict(Epc_mV=Epc, Epa_mV=Epa, dEp_mV=Epa - Epc, Emid_mV=(Epa + Epc) / 2,
                Ehalf_mV=-shift * to_mV, chi_c=chic, chi_a=chia)  # fmt: skip
