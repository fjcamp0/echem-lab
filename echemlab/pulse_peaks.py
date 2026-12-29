"""
pulse_peaks.py — the peak of a differential pulse (DPV, δi) or square-wave (SWV, Δi)
voltammogram, measured or simulated: E_p, i_p and the full width at half height
W½, above a linear baseline drawn between two windows.

A thin adapter over peaks.py: the baseline (`peaks.baseline`), the
Savitzky–Golay smoothing (`peaks.smooth`) and the vertex parabola (`peaks._vertex_fit`)
run unchanged on the pulse datum against its x-axis. What a pulse needs and a CV does not:

- the sign of the peak is not the sign of the scan. A DPV datum δi ≈ (di/dE)·ΔE_pulse
  has the sign of the pulse (`Pulse.pulse_V`), whichever way the base potential moves, so
  a DPV with `pulse_against_scan` reads a peak of the opposite sign to its scan. An SWV
  Δi = i_f − i_r has the sign of the direction its forward pulses go: the scan's.
- a cyclic SWV (CSWV, Bard §8.5.4, p. 381) is two sweeps, out and back, split at the turn
  of the staircase; the return sweep's pulses follow it (p. 376's definition of the forward
  pulse, which §8.5.4 does not restate), so its peak has the opposite sign.
- an SWV run with a stacked residual (`Pulse.residual` "stacked") reports i_f and i_r
  alternating: Δi is rebuilt from them (`datum_of`), as the app's plot does.
- the width is the full width at half height, both sides of the peak (W½, Bard eq. 8.4.10),
  not a CV's one-sided E_p − E_p/2.

No scan rate, charge, R_u correction or switching point: those are CV quantities
(measure_cv, series.peaks) and a pulse datum has none of them.

Diagnostics (closed forms for a reversible couple at planar diffusion, no solver):

- `dpv_width`: W½ of Bard eq. 8.4.7's bracket at a finite pulse, solved in closed form;
  ΔE → 0 gives 2 ln(3 + 2√2)·RT/nF = 3.525 RT/nF = 90.58/n mV at 25 °C, which Bard
  prints rounded as 3.52 RT/nF, "90.4, 45.2, and 30.1 mV" for n = 1, 2, 3 (eq. 8.4.10,
  PDF p. 430, printed p. 374; read on the rendered page).
- `dpv_peak_offset`: E_p − E_1/2 = −ΔE/2 on the base-potential axis (Bard eq. 8.4.8,
  PDF p. 429, printed p. 373), so E_p is linear in the pulse with slope −½
  (`ep_pulse_line`).
- `swv_width`: W½ of the net SWV peak from Bard eq. 8.5.3 (the superposition sum, with
  Q_0 = 1, the erratum tests/test_pulse_techniques.py confirms against Table 8.5.1),
  sampled on a fine potential grid. At nΔE_p = 50 mV and nΔE_s = 10 mV it gives the
  125 mV Lovrić quotes (Lovrić 2010, in Scholz (ed.), Electroanalytical Methods, 2nd ed.,
  ch. II.3, printed p. 130; read on the rendered page), for the simple reaction II.3.1,
  citing Lovrić and Branica 1987 (his ref. [88]); the 100 mV in the same sentence is the
  mixed reaction II.3.5, a different case. The SWV net peak sits at E_1/2
  (Bard 2022 §8.5.2, PDF p. 436, printed p. 380), the discrete staircase moving it off
  E_1/2 by an amount that depends on nΔE_sw and nΔE_s: in the scan direction below
  nΔE_sw ≈ 75 mV, against it from ≈ 100 mV, by several mV at large steps (`swv_peak`).

Inputs:  x (V) and the datum (A, IUPAC: anodic positive) of a DPV or SWV, with its
         Waveform or its technique and signs; or a pulse.PulseResult / engine SimResult.
Outputs: one dict per sweep (`measure`), the closed-form references, the E_p-pulse line.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.signal import fftconvolve, find_peaks

from .peaks import (
    MIN_PROMINENCE,
    POINTED,
    WINDOW_MARGIN_V,
    WINDOWED,
    BaselineSpec,
    _vertex_fit,
    auto_after_window,
    auto_points,
    auto_window,
    baseline,
    smooth,
)
from .peaks import F as FARADAY
from .peaks import R as GAS

TECHNIQUES = ("DPV", "SWV")
# A line fitted between a window before the peak and one after it (peaks.baseline's
# "two_sided").
DEFAULT_BASELINE = BaselineSpec(method="two_sided")
MIN_POINTS = 10  # fewer data than this in a sweep: no peak is read
AMBIGUOUS_PROMINENCE = 0.25  # another extreme this prominent: two waves (peaks.py's rule)
# 2 ln(3 + 2√2): the DPV half-width at ΔE → 0 in units of RT/nF (Bard eq. 8.4.10 prints
# 3.52); derived from eq. 8.4.7's bracket in dpv_width
DPV_WIDTH_LIMIT = 2.0 * math.log(3.0 + 2.0 * math.sqrt(2.0))
SWV_SPAN = 14.0  # nf·|E − E_1/2| each side swv_width starts and ends at (e^-14 ≈ 1e-6)
SWV_OFFSETS = 16  # tread offsets swv_width interleaves to sample the net peak finely
SWV_MAX_TREADS = 200_000  # swv_peak's bound (~0.1 µV steps at n = 1): its cost stays < 1 s
COLUMNS = ["sweep", "Ep_V", "ip_A", "W_half_V", "E_half_lo_V", "E_half_hi_V", "scan", "sign",
           "n_peaks", "baseline", "status", "warning"]  # fmt: skip
SWEEPS = ("out", "return")


@dataclass(frozen=True)
class Sweep:
    """One sweep of pulse data: its x (V) and datum (A) in time order, the scan
    direction of x (±1) and the sign its peak is expected to have (±1, or 0: unknown)."""

    tag: str
    x: np.ndarray
    y: np.ndarray
    scan: float
    sign: float


def f_of(T_K: float = 298.15) -> float:
    """F/RT (1/V)."""
    return FARADAY / (GAS * T_K)


# ---------------------------------------------------------------- signs and sweeps
def peak_sign(wave) -> float:
    """The sign of the first sweep's peak, from a DPV or SWV Waveform (IUPAC): the DPV
    pulse's sign (with or against the scan), or the SWV scan direction."""
    _check_technique(wave.technique)
    p = wave.pulse
    if wave.technique == "DPV":
        return math.copysign(1.0, float(p.pulse_V))
    return p.direction(float(wave.E_start))


def _check_technique(technique: str) -> None:
    """ValueError unless DPV or SWV (NPV is a wave, not a peak)."""
    if technique not in TECHNIQUES:
        raise ValueError(f"pulse peaks are read on DPV or SWV, not {technique}")


def datum_of(potential, current, wave) -> tuple[np.ndarray, np.ndarray]:
    """(x, datum) of a run as engine.run reports it: for an SWV with a stacked residual,
    i_f and i_r alternate in time order (pulse.arrange), so Δi = i_f − i_r is rebuilt
    and x is each tread's; otherwise the run's own potential and current."""
    E, i = np.asarray(potential, float), np.asarray(current, float)
    if wave.technique == "SWV" and wave.pulse.residual == "stacked":
        if E.size % 2:
            raise ValueError("a stacked SWV run has an even number of samples (i_f, i_r)")
        return E[0::2], i[0::2] - i[1::2]
    return E, i


def split(x, y, sign: float = 0.0) -> list[Sweep]:
    """The sweeps of pulse data in time order: one, or two when x turns once (a cyclic
    SWV: the return starts after the turning tread, as pulse.pulse_programme lays it out).
    `sign` is the first sweep's peak sign (0: unknown); a return sweep gets the opposite.
    More than one turn is refused: a pulse scan goes out, and at most back."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = np.sign(np.diff(x))
    d = d[d != 0]
    if d.size == 0:
        raise ValueError("the pulse data do not move in potential")
    turns = np.flatnonzero(d[1:] != d[:-1])
    if turns.size > 1:
        raise ValueError("pulse data turn more than once: give one sweep, or one out and back")
    if turns.size == 0:
        return [Sweep("out", x, y, float(d[0]), sign)]
    k = int(np.argmax(x) if d[0] > 0 else np.argmin(x))  # the turning tread
    return [Sweep("out", x[: k + 1], y[: k + 1], float(d[0]), sign),
            Sweep("return", x[k + 1 :], y[k + 1 :], float(-d[0]), -sign)]  # fmt: skip


# ---------------------------------------------------------------- measuring
def _vertex3(x: np.ndarray, y: np.ndarray, j: int) -> tuple[float, float]:
    """(E_p, y_p) of the parabola through points j−1, j, j+1 (Bard Table 8.5.1's rule), for
    data too coarse for peaks._vertex_fit's ±10 mV; the grid point when it has no top."""
    if j == 0 or j == y.size - 1:
        return float(x[j]), float(y[j])
    e, v = x[j - 1 : j + 2] - x[j], y[j - 1 : j + 2]
    if len(set(e.tolist())) < 3:
        return float(x[j]), float(y[j])
    a, b, c = np.polyfit(e, v, 2)
    if a >= 0:
        return float(x[j]), float(y[j])
    s = -b / (2 * a)
    if not min(e[0], e[2]) <= s <= max(e[0], e[2]):
        return float(x[j]), float(y[j])
    return float(x[j] + s), float(c + b * s + a * s * s)


def _cross(x: np.ndarray, y: np.ndarray, j: int, level: float, step: int) -> float | None:
    """x where y falls to `level` walking from index j by `step` (±1), linear between the
    two points that bracket it; None if the data end first."""
    k = j
    while 0 <= k + step < y.size:
        if y[k + step] <= level:
            a, b = k, k + step
            if y[a] == y[b]:
                return float(x[b])
            return float(x[a] + (level - y[a]) * (x[b] - x[a]) / (y[b] - y[a]))
        k += step
    return None


def _baseline(sw: Sweep, ism: np.ndarray, spec: BaselineSpec, tag: str, sign: float):
    """peaks.baseline of one sweep: windows and points are placed along the scan; a
    polynomial (modpoly, imodpoly) is told which way the peak points."""
    method, window, after = spec.sweep(tag)
    orient = sw.scan if method in WINDOWED or method in POINTED or method == "none" else sign
    return baseline(sw.x, ism, orient, method, window, after, spec.poly_order, spec.points(tag))


def _auto_sign(sw: Sweep, ism: np.ndarray, spec: BaselineSpec, tag: str) -> float:
    """+1 or −1: the side of the larger excursion above the requested baseline, or, for a
    polynomial (which needs the sign) or a baseline that cannot be drawn, above the line
    through the sweep's two end points."""
    method = spec.sweep(tag)[0]
    try:
        if method in WINDOWED or method in POINTED or method == "none":
            base = _baseline(sw, ism, spec, tag, sw.scan)
        else:
            raise ValueError("a polynomial baseline needs the sign")
    except ValueError:
        x0, x1 = float(sw.x[0]), float(sw.x[-1])
        base = ism[0] + (ism[-1] - ism[0]) * (sw.x - x0) / (x1 - x0)
    probe = ism - base
    return 1.0 if probe.max() >= -probe.min() else -1.0


def _measure_sweep(sw: Sweep, spec: BaselineSpec, smooth_V: float, detail: bool) -> dict:
    """Peak descriptors of one sweep (COLUMNS)."""
    tag = "f" if sw.tag == "out" else "r"
    method = spec.sweep(tag)[0]
    out: dict = {"sweep": sw.tag, "scan": sw.scan, "baseline": method, "status": "ok"}
    if sw.x.size < MIN_POINTS:
        out["status"] = f"fewer than {MIN_POINTS} data in the sweep"
        return out
    ism = smooth(sw.x, sw.y, smooth_V)
    sign = sw.sign
    try:
        if sign == 0:  # unknown: the side of the larger excursion above the baseline
            sign = _auto_sign(sw, ism, spec, tag)
        base = _baseline(sw, ism, spec, tag, sign)
    except ValueError as exc:  # a window with too few data, a point off the sweep: this
        out["status"] = f"no baseline: {exc}"  # sweep only (a CSWV's other one is read)
        return out
    corr = ism - base
    out["sign"] = sign
    if detail:
        out.update(x=sw.x, y=sw.y, y_smooth=ism, base=base)
    y = sign * corr
    rng = float(np.ptp(y)) or 1.0
    idx, props = find_peaks(y, prominence=MIN_PROMINENCE * rng)
    if not len(idx):
        out["status"] = "no peak"
        return out
    prom = props["prominences"]
    j = int(idx[np.argmax(prom)])
    out["n_peaks"] = int((prom >= AMBIGUOUS_PROMINENCE * prom.max()).sum())
    ep, ip = _vertex_fit(sw.x, corr, j, sw.scan)
    if ep == float(sw.x[j]):  # too few points within ±10 mV: three-point parabola
        ep, yp = _vertex3(sw.x, y, j)
        ip = sign * yp
    if not (np.isfinite(ip) and sign * ip > 0):
        out["status"] = "peak on the wrong side of the baseline (choose another baseline)"
        return out
    out.update(Ep_V=ep, ip_A=ip)
    warns = []
    half = sign * ip / 2
    lo = _cross(sw.x, y, j, half, -1)
    hi = _cross(sw.x, y, j, half, +1)
    if lo is None or hi is None:
        out["W_half_V"] = math.nan
        warns.append("the datum does not fall to half height on both sides of the peak "
                     "inside the data: no W½ (widen the scan)")  # fmt: skip
    else:
        out["E_half_lo_V"], out["E_half_hi_V"] = min(lo, hi), max(lo, hi)
        out["W_half_V"] = abs(hi - lo)
    if out["n_peaks"] > 1:
        warns.append(f"{out['n_peaks']} peaks of comparable prominence: the largest is read")
    if method in WINDOWED:
        method_, window, after = spec.sweep(tag)
        wins = [window if window is not None else auto_window(sw.x, sw.scan)]
        if method_ == "two_sided":
            wins.append(after if after is not None else auto_after_window(sw.x, sw.scan))
        for a, b in wins:
            if a - WINDOW_MARGIN_V <= ep <= b + WINDOW_MARGIN_V:
                warns.append(f"peak at {ep:.3f} V is within {WINDOW_MARGIN_V * 1e3:.0f} mV of "
                             f"its baseline window {a:.3f}–{b:.3f} V: move the window off the "
                             "peak")  # fmt: skip
    if method in POINTED:
        pts = spec.points(tag)
        for p in pts if pts is not None else auto_points(sw.x, sw.scan):
            if abs(ep - p) <= WINDOW_MARGIN_V:
                warns.append(f"peak at {ep:.3f} V is within {WINDOW_MARGIN_V * 1e3:.0f} "
                             f"mV of its baseline point at {p:.3f} V: move it")  # fmt: skip
    if warns:
        out["warning"] = "; ".join(warns)
    return out


def measure(x, datum, technique: str, *, sign: float | None = None, pulse_V: float | None = None,
            spec: BaselineSpec = DEFAULT_BASELINE, smooth_V: float = 0.0,
            detail: bool = False) -> list[dict]:  # fmt: skip
    """Peak descriptors (COLUMNS) of each sweep of a DPV or SWV datum against its x, in
    time order: x the base potential (DPV) or the tread (SWV), V; datum δi or Δi, A,
    IUPAC sign. The peak's sign: `sign` if given (±1, the first sweep's); else for DPV
    the sign of `pulse_V`, for SWV the scan direction; for a DPV without `pulse_V`, the
    side of the larger excursion. `spec`: peaks.BaselineSpec (its forward settings for
    the first sweep, its reverse ones for a CSWV return); `smooth_V`: Savitzky–Golay
    span (V; 0 = none), for noisy measured data; `spec.crop` keeps each sweep's data
    inside (lo, hi) V after the split. Non-finite points are dropped."""
    _check_technique(technique)
    spec.validate()
    x, y = np.asarray(x, float), np.asarray(datum, float)
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError("x and the datum are 1-D arrays of the same length")
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size < 2:
        raise ValueError("pulse peaks need at least two finite data")
    if sign is not None:
        if sign not in (1, -1):
            raise ValueError("sign is +1 (anodic peak) or −1 (cathodic peak)")
        s0 = float(sign)
    elif technique == "DPV":
        s0 = 0.0 if pulse_V is None else math.copysign(1.0, float(pulse_V))
    else:
        s0 = None  # SWV: the scan direction, known once the data are split
    sweeps = split(x, y, 0.0 if s0 is None else s0)
    if s0 is None:
        sweeps = [Sweep(s.tag, s.x, s.y, s.scan, s.scan) for s in sweeps]
    if spec.crop is not None:  # the analysis range, applied per sweep after the split
        lo, hi = spec.crop  # (a crop first could join the sweeps at a false turn: peaks.py)
        sweeps = [Sweep(s.tag, s.x[m], s.y[m], s.scan, s.sign)
                  for s in sweeps for m in [(s.x >= lo) & (s.x <= hi)]]  # fmt: skip
    return [_measure_sweep(s, spec, smooth_V, detail) for s in sweeps]


def measure_wave(x, datum, wave, *, spec: BaselineSpec = DEFAULT_BASELINE,
                 smooth_V: float = 0.0, detail: bool = False) -> list[dict]:  # fmt: skip
    """`measure` with the technique and the peak's sign read from the Waveform."""
    return measure(x, datum, wave.technique, sign=peak_sign(wave), spec=spec,
                   smooth_V=smooth_V, detail=detail)  # fmt: skip


def measure_run(sim, wave, **kw) -> list[dict]:
    """`measure_wave` on a pulse.PulseResult (its x and datum) or an engine SimResult
    (potential and current; a stacked SWV rebuilt to Δi by `datum_of`)."""
    if hasattr(sim, "datum"):
        return measure_wave(sim.x, sim.datum, wave, **kw)
    x, d = datum_of(sim.potential, sim.current, wave)
    return measure_wave(x, d, wave, **kw)


def table(rows: list[dict]):
    """The rows as a DataFrame with COLUMNS in order (the app's and the API's table)."""
    import pandas as pd

    return pd.DataFrame(rows).reindex(columns=COLUMNS)


# ---------------------------------------------------------------- closed forms
def dpv_width(pulse_V: float, n: int = 1, T_K: float = 298.15) -> float:
    """W½ (V) of a reversible DPV peak at pulse ΔE: Bard eq. 8.4.7's bracket
    P(1 − σ²)/((σ + P)(1 + Pσ)), σ = exp(nfΔE/2), falls to half its top (P = 1) at the
    roots of σP² − (1 + 4σ + σ²)P + σ = 0, whose product is 1, so W½ = 2 ln P₊/nf.
    ΔE → 0: DPV_WIDTH_LIMIT·RT/nF (eq. 8.4.10). The effective-bulk approximation of §8.4.2:
    a stationary electrode without renewal is close to it when t_pulse ≪ the period."""
    nf = n * f_of(T_K)
    s = math.exp(nf * abs(float(pulse_V)) / 2)
    b = 1 + 4 * s + s * s
    p = (b + math.sqrt(b * b - 4 * s * s)) / (2 * s)
    return 2 * math.log(p) / nf


def dpv_peak_offset(pulse_V: float) -> float:
    """E_p − E_1/2 (V) of a reversible DPV on the base-potential axis: −ΔE/2 (Bard eq.
    8.4.8, ΔE signed); halfway through the pulse, base + ΔE/2, it is 0."""
    return -0.5 * float(pulse_V)


def _swv_net(u_start: float, du: float, da: float, n_treads: int) -> tuple[np.ndarray, np.ndarray]:
    """(u, Δψ) of a reversible SWV on dimensionless treads u = nf(E − E_1/2), going down
    from u_start (Bard eqs. 8.5.1-8.5.6, cathodic positive, Q_0 = 1)."""
    k = np.arange(n_treads)
    u = u_start - k * du
    half = np.empty(2 * n_treads)
    half[0::2], half[1::2] = u - da, u + da  # forward pulse with the scan (down), reverse up
    th = np.exp(np.clip(half, -700, 700))
    Q = th / (1 + th)
    dQ = np.concatenate([[1.0], Q[:-1]]) - Q
    kern = 1.0 / np.sqrt(np.arange(1, half.size + 1))
    psi = fftconvolve(dQ, kern)[: half.size]  # O(N log N): fine steps stay cheap
    return u, psi[0::2] - psi[1::2]


def swv_peak(amplitude_V: float, step_V: float, n: int = 1,
             T_K: float = 298.15) -> tuple[float, float]:  # fmt: skip
    """(W½, E_p − E_1/2) in V of a reversible SWV net peak scanned towards negative
    potentials (Bard eq. 8.5.3, Q_0 = 1): the net current of SWV_OFFSETS staircases
    shifted by fractions of a step against E_1/2 is one function of E − E_1/2 sampled
    finely; W½ from its half-height crossings, E_p from the parabola at its top. The
    discrete staircase puts E_p off E_1/2 by an amount that depends on nΔE_sw and nΔE_s
    (n enters only through nΔE): in the scan direction below nΔE_sw ≈ 75 mV (−0.48 mV at
    50/10 mV, −1.0 mV at 25/10 mV, n = 1), against it from ≈ 100 mV (+0.99 mV in
    n(E − E_1/2) at 100/20 mV, i.e. +0.49 mV at n = 2 and 50/10 mV); a larger nΔE_s
    widens the offset either way. Bard's §8.5.2 says at E_1/2."""
    nf = n * f_of(T_K)
    du, da = nf * float(step_V), nf * float(amplitude_V)
    if not (du > 0 and da >= 0):
        raise ValueError("the SWV step must be > 0 and the amplitude ≥ 0")
    span = SWV_SPAN + da
    n_treads = int(math.ceil(2 * span / du)) + 1
    if n_treads > SWV_MAX_TREADS:
        raise ValueError(f"the SWV reference needs {n_treads} treads at this step "
                         f"(limit {SWV_MAX_TREADS}): use a larger step")  # fmt: skip
    us, ys = [], []
    for k in range(SWV_OFFSETS):
        u, y = _swv_net(span + du * k / SWV_OFFSETS, du, da, n_treads)
        us.append(u)
        ys.append(y)
    u, y = np.concatenate(us), np.concatenate(ys)
    o = np.argsort(u)
    u, y = u[o], y[o]
    j = int(np.argmax(y))
    lo, hi = _cross(u, y, j, y[j] / 2, -1), _cross(u, y, j, y[j] / 2, +1)
    return (hi - lo) / nf, _vertex3(u, y, j)[0] / nf


def swv_width(amplitude_V: float, step_V: float, n: int = 1, T_K: float = 298.15) -> float:
    """W½ (V) of a reversible SWV net peak (swv_peak)."""
    return swv_peak(amplitude_V, step_V, n, T_K)[0]


def reference(wave, n: int = 1, T_K: float = 298.15) -> dict:
    """The reversible closed forms for this DPV or SWV at n electrons: W½ (V) and
    E_p − E_1/2 (V, on the datum's x-axis; SWV: of the first sweep, in its direction),
    with their sources."""
    _check_technique(wave.technique)
    p = wave.pulse
    if wave.technique == "DPV":
        return {"W_half_V": dpv_width(p.pulse_V, n, T_K),
                "Ep_minus_E_half_V": dpv_peak_offset(p.pulse_V),
                "source": "Bard, Faulkner & White 2022, eqs. 8.4.7, 8.4.8 and 8.4.10"}  # fmt: skip
    width, offset = swv_peak(p.amplitude_V, p.step_V, n, T_K)
    s = p.direction(float(wave.E_start))
    return {"W_half_V": width, "Ep_minus_E_half_V": -s * offset,
            "source": "Bard, Faulkner & White 2022, eq. 8.5.3 (Q_0 = 1) and §8.5.2"}  # fmt: skip


def ep_pulse_line(pulse_V, Ep_V) -> dict:
    """Least-squares line E_p = a + b·ΔE across DPVs at several pulses: slope b (reversible:
    −½, Bard eq. 8.4.8), intercept a (the E_1/2 it implies, V), r² and the points used."""
    x, y = np.asarray(pulse_V, float), np.asarray(Ep_V, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size < 2 or np.ptp(x) == 0:
        raise ValueError("the E_p-pulse line needs two distinct pulses with a peak")
    b, a = np.polyfit(x, y, 1)
    res = y - (a + b * x)
    ss = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(np.sum(res**2)) / ss if ss > 0 else math.nan
    return {"slope": float(b), "intercept_V": float(a), "r2": r2, "n": int(x.size),
            "expected_slope": -0.5}  # fmt: skip
