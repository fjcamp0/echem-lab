"""
analytical.py — closed forms echem-lab used to take from Soft Potato.

The Cottrell transient, the Randles–Ševčík peak current, the steady-state limiting currents of
a microsphere and a microhemisphere, and the non-linear Cottrell fit with a background. Moved
into echem-lab when Soft Potato left its runtime dependencies; each is the formula
Soft Potato 3.4.2 implements (softpotato.analytical), with its 298.15 K and its CODATA F and R,
so values are unchanged; the Cottrell fit reaches the same optimum, solved exactly
(tests/test_analytical.py checks them against the formulas and, with the `crosscheck` extra,
against Soft Potato itself).

Inputs:  SI units throughout (s, m², m²/s, mol/m³ = mM, m, V/s).
Outputs: currents in A (magnitudes, except randles_sevcik's cathodic sign); CottrellFit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.constants import R as GAS_CONSTANT
from scipy.constants import physical_constants

FARADAY = float(physical_constants["Faraday constant"][0])  # C/mol, as Soft Potato's
STANDARD_TEMPERATURE = 298.15  # K
# bounds of the Cottrell fit's D, m²/s, as Soft Potato's curve_fit bounds
D_MIN_M2_S, D_MAX_M2_S = 1e-18, 1.0
# Randles–Ševčík coefficient of the reversible peak, 0.4463 (Nicholson & Shain 1964,
# Table I, p. 708: √π·χ)
RS_REVERSIBLE = 0.4463


def cottrell(t, n: float = 1, D: float = 1e-9, c_bulk: float = 1.0, area: float = 1.0):
    """Planar Cottrell current |I(t)| = nFA√D c*/√(πt), A (Cottrell 1903, eq. 15,
    p. 398; Bard, Faulkner & White 2022, eq. 6.1.12, p. 263); inf at t = 0.
    A scalar for a scalar t."""
    t_arr = np.asarray(t, dtype=float)
    if np.any(t_arr < 0):
        raise ValueError("Cottrell: t must be ≥ 0")
    with np.errstate(divide="ignore"):
        inv = np.where(t_arr == 0.0, np.inf, 1.0 / np.sqrt(np.pi * np.maximum(t_arr, 0.0)))
    i = n * FARADAY * area * math.sqrt(D) * c_bulk * inv
    return float(i) if np.ndim(t) == 0 else i


def randles_sevcik(
    v, c_bulk: float = 1.0, D: float = 1e-9, area: float = 1.0, n: float = 1,
    T: float = STANDARD_TEMPERATURE,
):  # fmt: skip
    """Reversible planar peak current I_p = −0.4463·nFAc*·√(nFDv/RT), A (cathodic sign, as
    Soft Potato's default scan_direction); a scalar for a scalar v."""
    v_arr = np.asarray(v, dtype=float)
    if np.any(v_arr <= 0):
        raise ValueError("Randles–Ševčík: the scan rate must be > 0")
    ip = (
        -RS_REVERSIBLE
        * n
        * FARADAY
        * area
        * c_bulk
        * np.sqrt(n * FARADAY * D * v_arr / (GAS_CONSTANT * T))
    )
    return float(ip) if np.ndim(v) == 0 else ip


def microsphere_limiting_current(radius: float, n: float = 1, D: float = 1e-9,
                                 c_bulk: float = 1.0) -> float:  # fmt: skip
    """Steady-state limiting current of a sphere in bulk solution, 4πnFDc*r, A."""
    return 4.0 * math.pi * n * FARADAY * D * c_bulk * float(radius)


def microhemisphere_limiting_current(radius: float, n: float = 1, D: float = 1e-9,
                                     c_bulk: float = 1.0) -> float:  # fmt: skip
    """Steady-state limiting current of a hemisphere on an insulating plane, 2πnFDc*r, A."""
    return 2.0 * math.pi * n * FARADAY * D * c_bulk * float(radius)


@dataclass(frozen=True)
class CottrellFit:
    """A Cottrell fit: D (m²/s) and its standard error, the background (A), the fitted
    current on the input times, and the fit's statistics."""

    d: float
    d_stderr: float
    i_bg: float
    y_fit: np.ndarray
    rmse: float
    r_squared: float
    success: bool
    message: str
    nfev: int


def fit_cottrell(time, current, n: float = 1, area: float = 1.0,
                 c_bulk: float = 1.0) -> CottrellFit:  # fmt: skip
    """Least squares of I(t) = s·nFAc*·√(D/(πt)) + I_bg on t > 0, s the sign of the mean
    current: the model Soft Potato 3.4.2's fit_cottrell(method="nonlinear",
    fit_background=True) fits, and the same optimum, D bounded below by 1e-18 m²/s.

    The model is linear in a = s·nFAc*√(D/π) and I_bg, so the optimum is solved exactly
    (numpy lstsq on [t^−½, 1], D held in [1e-18, 1] m²/s) instead of iterated: Soft
    Potato's curve_fit did not converge
    on data within ~1e-5 of the Cottrell form (1.x manual §12). The standard error of D is
    the linearised one, σ_D = 2D·σ_a/|a|, with σ_a from s²(XᵀX)⁻¹, the covariance curve_fit
    reports at the optimum. rmse over the points, R² against their mean."""
    t = np.asarray(time, dtype=float).ravel()
    y = np.asarray(current, dtype=float).ravel()
    if t.size != y.size or t.size < 2:
        raise ValueError("Cottrell fit: time and current need the same length, ≥ 2 points")
    if not (np.all(np.isfinite(t)) and np.all(np.isfinite(y))):
        raise ValueError("Cottrell fit: time and current must be finite")
    if np.any(t <= 0):
        raise ValueError("Cottrell fit: every time must be > 0")
    if n <= 0 or area <= 0 or c_bulk <= 0:
        raise ValueError("Cottrell fit: n, area and c_bulk must be > 0")
    pre = n * FARADAY * area * c_bulk / math.sqrt(math.pi)
    sign = -1.0 if np.mean(y) < 0 else 1.0
    x = 1.0 / np.sqrt(t)
    X = np.column_stack([x, np.ones_like(x)])
    if np.linalg.matrix_rank(X) < 2:  # one distinct time: D and I_bg cannot be told apart
        raise ValueError("Cottrell fit: needs at least two distinct times")
    (a, bg), *_ = np.linalg.lstsq(X, y, rcond=None)
    # a bound that holds: D at it, I_bg refitted alone (the objective is a parabola in a)
    a_min, a_max = pre * math.sqrt(D_MIN_M2_S), pre * math.sqrt(D_MAX_M2_S)
    if not a_min <= sign * a <= a_max:
        a = sign * min(max(sign * a, a_min), a_max)
        bg = float(np.mean(y - a * x))
    d = (a / pre) ** 2
    y_fit = a * x + bg
    res = y - y_fit
    ss_res = float(np.sum(res**2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    dof = t.size - 2
    if dof > 0:  # two points: no residual freedom, the error is undefined
        pinv = np.linalg.pinv(X)  # (XᵀX)⁻¹ = X⁺X⁺ᵀ by SVD, not by inverting XᵀX
        cov = ss_res / dof * (pinv @ pinv.T)
        d_err = 2.0 * d * math.sqrt(max(float(cov[0, 0]), 0.0)) / abs(a)
    else:
        d_err = math.nan
    return CottrellFit(
        d=float(d),
        d_stderr=float(d_err),
        i_bg=float(bg),
        y_fit=y_fit,
        rmse=math.sqrt(ss_res / t.size),
        r_squared=1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0,
        success=True,
        message="Optimal parameters found (linear least squares in √D and I_bg).",
        nfev=0,
    )
