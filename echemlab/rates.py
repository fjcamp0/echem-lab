"""
rates.py — the rate laws shared by the native core and its boundary blocks (echem-lab 2.0).

One copy of each law, with its closed-form derivatives, for `solution.py` (the transfers'
`TransferBlock`) and the blocks of `mixed.py`; there were three copies before. `surface.py`'s
own paths still keep their copies, so their results can be compared with these laws
before the copies go.

Every law the C = 0 Kirchhoff root can evaluate extends monotonically outside a bounded
domain: the exponentials are capped (only their common prefactor, so the ratio k_ox/k_red
stays exact), and the Marcus table clamps its argument instead of refusing it.

Inputs:  scalars (SI, V, s⁻¹, m/s, mol m⁻³); no model objects.
Outputs: rate factors or rates with their partial derivatives, as floats.
"""

from __future__ import annotations

import math

from scipy.interpolate import CubicSpline

from .surface import EXP_CAP, _marcus_spline


def capped_pair(a_ox: float, a_red: float, s_ox: float, s_red: float):
    """(e^a_ox, e^a_red, d/dE, d/dE) with only the common prefactor capped at e^EXP_CAP.

    s_ox, s_red are da/dE. Past the cap the larger exponent's prefactor is frozen, so its
    slope is taken off both factors: the larger factor stops growing and the other moves
    with the difference (the uncapped slope read 4e25 where the
    rate was flat). The ratio of the two factors is e^(a_ox - a_red) at any argument.
    """
    top = a_ox if a_ox >= a_red else a_red
    pref = math.exp(top if top < EXP_CAP else EXP_CAP)
    f_ox, f_red = pref * math.exp(a_ox - top), pref * math.exp(a_red - top)
    if top > EXP_CAP:
        s_top = s_ox if a_ox >= a_red else s_red
        s_ox, s_red = s_ox - s_top, s_red - s_top
    return f_ox, f_red, s_ox * f_ox, s_red * f_red


def butler_volmer(E: float, E0: float, alpha: float, nf: float):
    """Butler–Volmer factors (k_ox/k⁰, k_red/k⁰) at E and their E-derivatives (V⁻¹).

    nf = n·F/RT (V⁻¹); exponents (1 - α)·nf·(E - E0) and -α·nf·(E - E0), capped as
    `capped_pair`.
    """
    arg = nf * (E - E0)
    return capped_pair((1 - alpha) * arg, -alpha * arg, (1 - alpha) * nf, -alpha * nf)


class MarcusTable:
    """Marcus–Hush–Chidsey factors from a spline of ln(k_red/k⁰) on |η| ≤ eta_max (kT).

    Outside the table the argument is clamped: both factors keep their edge values and
    their derivatives are 0, so the current stays bounded and monotone in E (surface.py's own
    table raises "overpotential outside the Marcus rate table" there). k_ox/k_red =
    e^η inside the table, to rounding, however L is approximated.
    """

    def __init__(self, lam_kT: float, eta_max: float):
        self.eta_max = float(eta_max)
        self.spline: CubicSpline = _marcus_spline(lam_kT, eta_max)
        self.dspline = self.spline.derivative()

    def factors(self, E: float, E0: float, nf: float):
        """(k_ox/k⁰, k_red/k⁰, d/dE, d/dE) at E, η = nf·(E - E0) clamped to the table."""
        eta = nf * (E - E0)
        inside = -self.eta_max <= eta <= self.eta_max
        eta = min(max(eta, -self.eta_max), self.eta_max)
        L = float(self.spline(eta))
        f_red, f_ox = math.exp(L), math.exp(L + eta)
        if not inside:
            return f_ox, f_red, 0.0, 0.0
        dL = float(self.dspline(eta))
        return f_ox, f_red, nf * (dL + 1.0) * f_ox, nf * dL * f_red


def langmuir_exchange(k_ads: float, k_des: float, c: float, free: float, gamma: float):
    """Uptake into the surface, k_ads·c·free - k_des·Γ (mol m⁻² s⁻¹), and its partials.

    k_ads in m³ mol⁻¹ s⁻¹ (per site), c mol m⁻³, free the free sites (mol m⁻², or 1 for
    Henry), k_des s⁻¹. Returns (up, ∂/∂c, ∂/∂free, ∂/∂Γ).
    """
    return k_ads * c * free - k_des * gamma, k_ads * free, k_ads * c, -k_des


def dissolution(k: float, c_sat: float, c: float, gamma: float, g_eps: float, reprecipitate: bool):
    """Solubility-limited loss k·(S₀ - c)·g(Γ/Γ_ε) of a solid (mol m⁻² s⁻¹) and its partials.

    g is the C¹ smoothstep 3u² - 2u³ on [0, 1] (mixed.DISSOLUTION_GATE); without
    reprecipitation the drive is max(S₀ - c, 0). Returns (r, ∂r/∂Γ, ∂r/∂c); r leaves the
    surface for the solution.
    """
    u = gamma / g_eps
    if u >= 1.0:
        g, dg = 1.0, 0.0
    elif u <= 0.0:
        g, dg = 0.0, 0.0
    else:
        g, dg = u * u * (3.0 - 2.0 * u), 6.0 * u * (1.0 - u) / g_eps
    drive, d_dc = c_sat - c, -1.0
    if drive < 0 and not reprecipitate:  # no growth without reprecipitation
        drive, d_dc = 0.0, 0.0
    return k * drive * g, k * drive * dg, k * d_dc * g
