"""
edge.py — how far a real disc is from the 1D planar model: the edge effect.

A planar electrode is simulated in 1D, which ignores the extra (radial) diffusion at the
rim of a disc. Where the disc's radius is known (Electrode.disc_radius_mm), the excess
current a real disc of that radius would give over the planar model is estimated from
two published closed forms, both read from the papers:

- CV / LSV: Aoki, Akimoto, Tokuda, Matsuda & Osteryoung, J. Electroanal. Chem. 171 (1984)
  219, eq. (10): maximum current of a reversible wave at a disc against p =
  (nFa²v/RTD)^½, within 0.23 % for any p; eq. (9), 0.351p, is the planar (linear
  diffusion) value. The paper's own reading: edge contribution 10, 5, 3, 1 % at
  p = 17, 33, 55, 150.
- CA: Shoup & Szabo, J. Electroanal. Chem. 140 (1982) 237, eq. (8): f(τ), τ = 4Dt/a²,
  within 0.6 % at all times; the planar (Cottrell) value in the same units is
  (π^½/2)τ^-½.

Both assume a diffusion-limited (CA) or reversible (CV) reaction with equal diffusion
coefficients; for other kinetics or mechanisms the number is an estimate of the scale of
the effect, which the app says.

Inputs:  the model, electrode and waveform of a run.
Outputs: EdgeEstimate (excess as a fraction, the dimensionless parameter, the source), or
         None when the geometry is exact (sphere, hemisphere, cylinder), the radius is
         unknown (area given) or the model is surface-confined.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .mechanism import MechanismSpec
from .params import CM2_S_TO_M2_S, Chemistry, Electrode, Waveform

# F/RT at 298.15 K, the temperature Soft Potato simulates at (engine.F_RT_25C).
F_RT_25C = 96485.33212 / (8.314462618 * 298.15)


def f_of(model) -> float:
    """F/RT (1/V) at the model's temperature (T_K; 25 °C for a model without one)."""
    return 96485.33212 / (8.314462618 * float(getattr(model, "T_K", 298.15)))


# Above this excess the app warns; below it shows the number only. 5 % is p ≈ 33 in
# Aoki's reading; the paper calls p ≈ 16 (a = 0.1 mm at 0.5 V/s, ~10 %) "substantially
# linear", so 5 % flags a model error a careful user would want to know about before
# reading D or k⁰ from a peak current (i_p ∝ √D: a 5 % excess biases D by ~10 %).
WARN_EXCESS = 0.05

AOKI_1984 = (
    "Aoki, Akimoto, Tokuda, Matsuda & Osteryoung, J. Electroanal. Chem. 171 (1984) 219, eq. (10)"
)
SHOUP_1982 = "Shoup & Szabo, J. Electroanal. Chem. 140 (1982) 237, eq. (8)"


def aoki_ratio(p: float) -> float:
    """Disc maximum current over the planar peak current at p = (nFa²v/RTD)^½ (Aoki eq. 10/9)."""
    if not (math.isfinite(p) and p > 0):
        raise ValueError("p must be finite and positive")
    disc = 0.34 * math.exp(-0.66 * p) + 0.66 - 0.13 * math.exp(-11 / p) + 0.351 * p
    return disc / (0.351 * p)


def shoup_szabo_f(tau: float) -> float:
    """Dimensionless chronoamperometric current I/4nFDca at a disc, τ = 4Dt/a² (eq. 8)."""
    if not (math.isfinite(tau) and tau > 0):
        raise ValueError("τ must be finite and positive")
    s = tau**-0.5
    return 0.7854 + 0.8862 * s + 0.2146 * math.exp(-0.7823 * s)


def shoup_szabo_ratio(tau: float) -> float:
    """Disc current over the Cottrell (planar) current at the same τ."""
    return shoup_szabo_f(tau) / (math.sqrt(math.pi) / 2 * tau**-0.5)


@dataclass
class EdgeEstimate:
    """Edge-effect estimate for one run."""

    excess: float  # (disc - planar) / planar, as a fraction
    parameter: str  # "p = 93.6" or "τ = 0.0012"
    source: str
    exact_model: bool  # False when kinetics or mechanism differ from the paper's case

    @property
    def warn(self) -> bool:
        """True when the planar model misses more than WARN_EXCESS of the current."""
        return self.excess > WARN_EXCESS


def _diffusing(model) -> tuple[float, int, bool]:
    """(D in m²/s, n, whether the paper's case applies exactly) for the edge estimate.

    Worst case where there is a choice: the largest D among bulk species and the smallest
    n make p (and τ⁻¹) smallest, so the edge effect largest.
    """
    if isinstance(model, Chemistry):
        d = model.D_red_cm2_s if model.c_ox_mM == 0 else model.D_ox_cm2_s
        exact = (model.mechanism == "E" and model.kinetics == "nernst"
                 and model.D_ox_cm2_s == model.D_red_cm2_s)  # fmt: skip
        return d * CM2_S_TO_M2_S, model.n, exact
    spec: MechanismSpec = model
    ds = [s.D_cm2_s for s in spec.species if s.c_mM > 0]
    # max() over NaN depends on order: any unfilled D means no estimate.
    if not all(math.isfinite(x) for x in ds):
        raise ValueError("a bulk species has no diffusion coefficient yet")
    return max(ds) * CM2_S_TO_M2_S, min(t.n for t in spec.transfers), False


def _positive(*values: float) -> bool:
    """True when every value is a finite, strictly positive number."""
    return all(isinstance(x, (int, float)) and math.isfinite(x) and x > 0 for x in values)


def estimate(model, electrode: Electrode, wave: Waveform) -> EdgeEstimate | None:
    """Edge-effect excess of a disc of the electrode's radius, or None if not applicable."""
    if electrode.geometry != "planar" or electrode.disc_radius_mm is None:
        return None
    if not isinstance(model, (Chemistry, MechanismSpec)):
        return None  # surface-confined: nothing diffuses to the rim
    try:
        d, n, exact = _diffusing(model)
    except (ValueError, AttributeError):
        return None  # an incomplete builder mechanism: no estimate rather than a crash
    a = electrode.disc_radius_mm * 1e-3
    # A half-typed input (zero or NaN rate, duration, radius or n) gives no estimate, not a
    # crash: the run itself reports what is wrong.
    if wave.is_pulse:  # no edge estimate for pulses: their scan rate is unused
        return None
    time_scale = wave.duration_s if wave.technique == "CA" else wave.scan_rate_V_s
    if not _positive(d, n, a, time_scale):
        return None
    if wave.technique == "CA":
        # Largest excess at the end of the transient: the diffusion layer is thickest.
        tau = 4 * d * wave.duration_s / a**2
        return EdgeEstimate(shoup_szabo_ratio(tau) - 1, f"τ = 4Dt/a² = {tau:.3g}",
                            SHOUP_1982, exact)  # fmt: skip
    p = math.sqrt(n * f_of(model) * a**2 * wave.scan_rate_V_s / d)
    return EdgeEstimate(aoki_ratio(p) - 1, f"p = (nFa²v/RTD)^½ = {p:.3g}", AOKI_1984, exact)
