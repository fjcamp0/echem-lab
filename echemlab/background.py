"""
background.py — a background the model does not contain, fitted jointly with it.

A measured CV can carry current the mechanism does not simulate: a steady foreign faradaic
wave (residual O₂ reduction) or a capacitance that varies with potential. A baseline
subtracted from the data before the fit is the wrong tool for it: a line through both sides
of a peak, as Diagnose draws one to *measure* that peak, also removes the forward wave's
diffusional tail, which the model simulates, and biases the fit.

Design: the background is a few extra *linear* terms solved by variable projection together
with each sweep's C_dl at every residual evaluation, against i_meas − i_F(θ), so the model's
own current in the windows is never taken for background:

    i = i_F(θ) + C_dl·dE/dt + B(E) + ΔC(E)·dE/dt

- B(E), the *faradaic* part, a polynomial in E of degree 0–2, the same on forward and
  reverse legs (a steady current does not follow the sweep direction);
- ΔC(E), the *capacitive* part, a polynomial of degree 1–2 **without a constant term**
  (C_dl is that constant: a free one too would count the double layer twice), multiplied
  by dE/dt, so it changes sign with the sweep.

The background windows, placed by the user outside the waves, add their points to the fit
(even on a segment or outside a window not otherwise fitted): they are where the
background is best seen, and the model is subtracted there as everywhere. The overlap
check (overlap_fractions) says how much of the model's own current lies in them.

The capacitance itself is either the ideal double layer, C_dl·dE/dt, or a constant phase
element (CPE), Q·d^αE/dt^α, admittance Q·s^α, Q in F s^(α−1), 0.5 ≤ α ≤ 1. The CPE replaces
C_dl; its basis column is exact for the piecewise-linear programme (Allagui et al., Sci.
Rep. 6 (2016) 38568, eq. 22 for one ramp; the superposition over the vertices is Montella,
J. Electroanal. Chem. 667 (2012) 38–47, eqs. 13–16 for R_Ω > 0, of which ψ_α is the τ = R_uQ
→ 0 limit):

    ψ_α(t) = Σ_k Δv_k·(t − t_k)^(1−α) / Γ(2 − α)   (t ≥ t_k),

with Δv_k the change of sweep rate at the knot t_k (the start, every vertex), the electrode
at rest before t = 0. Q enters linearly and is projected per sweep as C_dl is (or once
for all sweeps, `share_Q`); α is one optimiser variable shared by all sweeps. ΔC(E)
of the background then multiplies ψ_α instead of dE/dt. With α *held* at 1 the fit keeps
today's np.gradient column (fit._prepare), so existing fits reproduce to rounding; a fitted α
uses ψ_α up to 1 included.

Inputs:  a Background (windows per segment, degrees), a sweep's E, dE/dt and segments; a
         CPE and a sweep's Waveform and time axis.
Outputs: the window mask, the basis columns, overlap fractions; the CPE column and current.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.special import gamma

from .params import Waveform
from .surface import _segments

# Choices of the faradaic part B(E), by name: polynomial degree (None = not fitted).
FARADAIC = {"none": None, "constant": 0, "linear": 1, "quadratic": 2}
# Choices of the potential-dependent capacitance ΔC(E): degree, never a constant term.
CAPACITIVE = {"none": None, "linear": 1, "quadratic": 2}
# Overlap check (a UI heuristic, not a physical threshold): the model's
# own current in a background window above these fractions of its largest |current| on
# that segment is reported; the second one as a strong warning.
OVERLAP_WARN = 0.05
OVERLAP_STRONG = 0.10
# The capacitance of a fit: the ideal double layer or a constant phase element.
CAPACITANCE_KINDS = ("double_layer", "cpe")
# Fit name of the CPE exponent, one shared optimiser variable. Its range: α = 1 is a
# capacitor; at α = ½ the element is Warburg-like and below it no longer looks capacitive.
ALPHA_KEY = "CPE.alpha"
ALPHA_BOUNDS = (0.5, 1.0)
# What a CPE fit records about the CPE's memory and the α = 1 column.
CPE_NOTES = (
    "CPE memory from the start of each sweep's programme, every cycle it holds, electrode at "
    "rest before t = 0: a file cut to fewer cycles than were run misses the earlier ones",
    "the column: with α held at 1 the data's dE/dt (np.gradient), as for C_dl; otherwise ψ_α of "
    "the programme, which at α = 1 differs from np.gradient only at the start and vertex "
    "samples (incoming rate there)",
    "Q is in µF s^(α−1); a C_eff read from it depends on the excitation (Allagui et al., "
    "Sci. Rep. 6 (2016) 38568, eqs. 9 and 21 differ; eq. 9 as corrected, Sci. Rep. 7 (2017) "
    "46828) and is not reported",
)


def record_name(table: dict, degree) -> str:
    """The name of a degree in FARADAIC or CAPACITIVE."""
    return next(k for k, v in table.items() if v == degree)


@dataclass(frozen=True)
class Background:
    """A background fitted with the model: windows per segment and the parts fitted."""

    # {segment: ((E_low, E_high), ...)} in V: where only background is expected. Segments
    # numbered as fit.Sweep.segments (recording order).
    windows: dict[int, tuple[tuple[float, float], ...]] = field(default_factory=dict)
    faradaic: int | None = 1  # degree of B(E), FARADAIC
    capacitive: int | None = None  # degree of ΔC(E), CAPACITIVE
    # The data had a blank subtracted: what is left is a *difference* of capacitances,
    # which may be negative, so C_dl is then not held ≥ 0.
    after_blank: bool = False

    def validate(self) -> None:
        """Raise ValueError for an unknown degree, no part, or a malformed window."""
        if self.faradaic not in FARADAIC.values():
            raise ValueError(f"background faradaic part: one of {list(FARADAIC)}")
        if self.capacitive not in CAPACITIVE.values():
            raise ValueError(f"background capacitive part: one of {list(CAPACITIVE)}")
        if self.faradaic is None and self.capacitive is None:
            raise ValueError("a background needs a faradaic or a capacitive part")
        if not self.windows:
            raise ValueError("a background needs at least one window, placed outside the waves")
        for k, wins in self.windows.items():
            if isinstance(k, bool) or int(k) != k or int(k) < 1:
                raise ValueError(f"background windows are keyed by segment (1, 2, ...), not {k!r}")
            if not wins:
                raise ValueError(f"background: segment {k} has an empty list of windows")
            for w in wins:
                if not (len(w) == 2 and all(map(math.isfinite, w)) and w[0] < w[1]):
                    raise ValueError(
                        f"background: segment {k} window {w!r} needs E_low < E_high in V"
                    )

    def n_terms(self) -> int:
        """Basis columns: faradaic degree + 1, plus the capacitive degree."""
        return (0 if self.faradaic is None else self.faradaic + 1) + (self.capacitive or 0)

    def describe(self) -> str:
        """One line, as messages and records say it."""
        parts = []
        if self.faradaic is not None:
            parts.append(f"{record_name(FARADAIC, self.faradaic)} faradaic")
        if self.capacitive is not None:
            parts.append(f"{record_name(CAPACITIVE, self.capacitive)} capacitive")
        wins = "; ".join(
            f"segment {k} in " + ", ".join(f"[{lo:g}, {hi:g}]" for lo, hi in ws)
            for k, ws in sorted(self.windows.items())
        )
        return f"background {' + '.join(parts)}, windows {wins}" + (
            " (after the blank)" if self.after_blank else ""
        )

    def record(self) -> dict:
        """What manifests and fit.yaml hold: names, windows (string keys), after_blank."""
        return {
            "faradaic": record_name(FARADAIC, self.faradaic),
            "capacitive": record_name(CAPACITIVE, self.capacitive),
            "windows_V": {
                str(int(k)): [[float(lo), float(hi)] for lo, hi in ws]
                for k, ws in sorted(self.windows.items())
            },
            "after_blank": bool(self.after_blank),
        }


def from_record(body: dict) -> Background:
    """A Background from record()'s dict (fit.yaml), checked; ValueError if malformed."""
    if not isinstance(body, dict):
        raise ValueError("background maps faradaic, capacitive, windows_V, after_blank")
    unknown = set(body) - {"faradaic", "capacitive", "windows_V", "after_blank"}
    if unknown:
        raise ValueError(f"unknown background keys: {sorted(unknown)}")
    far, cap = body.get("faradaic", "linear"), body.get("capacitive", "none")
    if far not in FARADAIC or cap not in CAPACITIVE:
        raise ValueError(
            f"background: faradaic one of {list(FARADAIC)}, capacitive one of {list(CAPACITIVE)}"
        )
    raw = body.get("windows_V")
    if not isinstance(raw, dict):
        raise ValueError("background windows_V maps a segment to a list of [E_low, E_high]")
    windows = {}
    for k, ws in raw.items():
        try:
            n = int(k)
        except (TypeError, ValueError):
            raise ValueError(f"background: segment {k!r} is not a number") from None
        if n != float(k) or n < 1:
            raise ValueError(f"background: a segment is a whole number ≥ 1, not {k!r}")
        if not isinstance(ws, list) or not all(isinstance(w, list) and len(w) == 2 for w in ws):
            raise ValueError(f"background: segment {n} needs a list of [E_low, E_high]")
        windows[n] = tuple((float(w[0]), float(w[1])) for w in ws)
    after = body.get("after_blank", False)
    if not isinstance(after, bool):
        raise ValueError("background after_blank is true or false")
    bg = Background(windows, FARADAIC[far], CAPACITIVE[cap], after)
    bg.validate()
    return bg


@dataclass(frozen=True)
class CPE:
    """A constant phase element in place of C_dl: its exponent and how Q is shared.

    alpha: the exponent, the start value when ALPHA_KEY is fitted, else held. share_Q: one Q
    for every sweep, projected jointly ("same electrode"); False gives each sweep
    its own Q, as C_dl.
    """

    alpha: float = 0.9
    share_Q: bool = False

    def validate(self) -> None:
        """Raise ValueError for α outside ALPHA_BOUNDS or a non-boolean share_Q."""
        lo, hi = ALPHA_BOUNDS
        if not (isinstance(self.alpha, (int, float)) and lo <= float(self.alpha) <= hi):
            raise ValueError(f"CPE alpha must lie in [{lo:g}, {hi:g}], not {self.alpha!r}")
        if not isinstance(self.share_Q, bool):
            raise ValueError("CPE share_Q is true or false")

    def record(self) -> dict:
        """What fit.yaml holds under `capacitance`."""
        return {"kind": "cpe", "alpha": float(self.alpha), "share_Q": bool(self.share_Q)}


def cpe_from_record(body) -> CPE | None:
    """fit.yaml's `capacitance` back: None for the double layer, else a checked CPE."""
    if not isinstance(body, dict):
        raise ValueError("capacitance maps kind (double_layer or cpe), alpha, share_Q")
    unknown = set(body) - {"kind", "alpha", "share_Q"}
    if unknown:
        raise ValueError(f"unknown capacitance keys: {sorted(unknown)}")
    kind = body.get("kind", "double_layer")
    if kind not in CAPACITANCE_KINDS:
        raise ValueError(f"capacitance kind: one of {list(CAPACITANCE_KINDS)}")
    if kind == "double_layer":
        if set(body) - {"kind"}:
            raise ValueError("a double-layer capacitance takes no alpha or share_Q")
        return None
    alpha = body.get("alpha", CPE.alpha)
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise ValueError(f"CPE alpha is a number, not {alpha!r}")
    cpe = CPE(float(alpha), body.get("share_Q", False))
    cpe.validate()
    return cpe


def cpe_labels(labels: list[str]) -> list[str]:
    """basis' labels with a CPE: a capacitive coefficient multiplies ψ_α, so it is a ΔQ in
    F s^(α−1), not a ΔC in F: dC1_F becomes dQ1_F_s^(a-1)."""
    return [lab.replace("dC", "dQ", 1)[:-2] + "_F_s^(a-1)" if lab.startswith("dC") else lab
            for lab in labels]  # fmt: skip


def cpe_knots(wave: Waveform) -> tuple[np.ndarray, np.ndarray]:
    """(t_k, Δv_k) of a CV/LSV programme: each change of sweep rate, from rest at t = 0.

    The knots are surface._segments' (legs summed one by one, as the simulations do), so the
    column and the simulated current share one time axis.
    """
    t_k, dv, before = [], [], 0.0
    for t0, _, _, rate in _segments(wave):
        t_k.append(t0)
        dv.append(rate - before)
        before = rate
    return np.array(t_k), np.array(dv)


def cpe_column(wave: Waveform, t: np.ndarray, alpha: float, cycles_before: int = 0) -> np.ndarray:
    """ψ_α(t) = Σ_k Δv_k·(t − t_k)^(1−α)/Γ(2 − α) (V s^−α): the CPE current per unit Q.

    Exact for the piecewise-linear programme from rest (Allagui et al. 2016 eq. 22 for one
    ramp, superposed over the knots as Montella 2012 eqs. 13–16). At α = 1 it is the
    programmed dE/dt, a knot sample taking the incoming rate (0 at t = 0): the limit α → 1⁻,
    where (t − t_k)^(1−α) is 0 at the knot, so a fitted α meets no jump at its bound. A fit
    with α held at 1 uses the data's np.gradient instead (CPE_NOTES).

    cycles_before: `wave` is one cycle cut from a longer recording and that many cycles
    of the same programme ran before it, from rest; t = 0 is the start of the cut. The knots
    of the earlier cycles keep their memory, as in the uncut file.
    """
    t = np.asarray(t, float)
    if cycles_before:
        whole = replace(wave, n_cycles=wave.n_cycles + cycles_before)
        t_k, dv = cpe_knots(whole)
        legs = len(wave.cycle_path()) - 1  # legs per cycle, as surface._segments counts them
        own = cycles_before * legs
        t_k = t_k - t_k[own]  # the cut's own start knot lands exactly on 0
        # and its own knots are exactly the cut programme's, as the simulation's: a sample
        # on one must not see the reversal early by a rounding of the shift
        t_k[own:] = cpe_knots(wave)[0]
    else:
        t_k, dv = cpe_knots(wave)
    lag = t[:, None] - t_k[None, :]
    # strictly after the knot: numpy's 0.0**0 = 1 would count the knot at α = 1 only
    powers = np.where(lag > 0, np.abs(lag) ** (1.0 - alpha), 0.0)
    return powers @ dv / gamma(2.0 - alpha)


def cpe_current(wave: Waveform, t: np.ndarray, Q: float, alpha: float) -> np.ndarray:
    """Current (A) of a CPE (Q in F s^(α−1)) under the programme, R_u = 0: Q·ψ_α(t)."""
    CPE(alpha).validate()
    return Q * cpe_column(wave, t, alpha)


def window_mask(E: np.ndarray, seg: np.ndarray, bg: Background) -> np.ndarray:
    """Points inside a background window of their own segment."""
    out = np.zeros(E.size, bool)
    for k, wins in bg.windows.items():
        on = seg == int(k)
        for lo, hi in wins:
            out |= on & (E >= lo) & (E <= hi)
    return out


def empty_windows(E: np.ndarray, seg: np.ndarray, bg: Background) -> list[str]:
    """'segment k [lo, hi]' of every window holding no point of its segment."""
    out = []
    for k, wins in sorted(bg.windows.items()):
        on = seg == int(k)
        for lo, hi in wins:
            if not (on & (E >= lo) & (E <= hi)).any():
                out.append(f"segment {k} [{lo:g}, {hi:g}] V")
    return out


def basis(E: np.ndarray, dEdt: np.ndarray, bg: Background) -> tuple[np.ndarray, list[str]]:
    """Basis columns (n points × bg.n_terms()) and their labels.

    E is centred and scaled to x ∈ [−1, 1] over the sweep's own range, so the columns are
    of comparable size and the projection well conditioned. Faradaic: x⁰…x^d (amperes per
    coefficient); capacitive: x¹…x^d · dE/dt (farads per coefficient). With a CPE, `dEdt`
    is its column ψ_α and the capacitive coefficients are in F s^(α−1).
    """
    lo, hi = float(np.min(E)), float(np.max(E))
    half = (hi - lo) / 2 or 1.0
    x = (E - (lo + hi) / 2) / half
    cols, labels = [], []
    if bg.faradaic is not None:
        for m in range(bg.faradaic + 1):
            cols.append(x**m)
            labels.append(f"B{m}_A")
    for m in range(1, (bg.capacitive or 0) + 1):
        cols.append(x**m * dEdt)
        labels.append(f"dC{m}_F")
    return np.column_stack(cols), labels


def overlap_fractions(faradaic: np.ndarray, seg: np.ndarray, wmask: np.ndarray) -> dict[int, float]:
    """{segment: max |model current| in its windows / max |model current| on it}."""
    out = {}
    for k in np.unique(seg[wmask]):
        on = seg == k
        peak = float(np.max(np.abs(faradaic[on]))) if on.any() else 0.0
        if peak > 0:
            out[int(k)] = float(np.max(np.abs(faradaic[on & wmask]))) / peak
    return out


def overlap_warnings(name: str, fractions: dict[int, float], when: str) -> list[str]:
    """Warnings for windows that hold more than OVERLAP_WARN of the model's own current."""
    out = []
    for k, frac in sorted(fractions.items()):
        if frac >= OVERLAP_WARN:
            strong = "Strong warning: " if frac >= OVERLAP_STRONG else ""
            out.append(
                f"{strong}{name}, segment {k}: the model's own current in the background "
                f"windows reaches {100 * frac:.0f} % of its largest on that segment ({when}). "
                "The windows are not outside the waves: the background can absorb part of "
                "the wave (on a reverse sweep, the forward wave's diffusional tail). Move "
                "them further from the peaks, or check that the parameters hold when they move."
            )
    return out
