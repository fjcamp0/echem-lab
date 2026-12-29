"""Peak diagnostics of a CV: is the response surface-confined or diffusion-controlled?

Measures, on a forward sweep and the reverse sweep that follows it (deltaep.sweep_pair: the
first two legs, or the second and third of a three-segment scan whose leading leg is the
shorter, as in 0 → -0.3 → 0.8 → 0 V for a couple at 0.4 V), the peak
potential and current above a chosen baseline, the half-peak width E_p - E_p/2, the tail
I(E_p ± 100 mV)/I_p, the charge of each sweep above its baseline, and ΔE_p. Across a scan-rate
series it adds the log-log slopes of I_p and Q and the slopes of E_p against log v. The same
function runs on measured and on simulated (fitted) curves, so data and model are compared in
the same space.

Reference values for n = 1 at 298.15 K (REFERENCE): a reversible Langmuir layer has
E_p - E_p/2 = 45.3 mV (half of 3.53 RT/nF, Laviron 1979), a tail of 0.0784 at 100 mV past the
peak, ΔE_p → 0, I_p ∝ v and a charge independent of v. Nernstian planar diffusion has
E_p - E_p/2 = 2.20 RT/nF = 56.5 mV (Matsuda and Ayabe 1955, eq. 22), ΔE_p of 57.8-62.9 mV
for a switch 300-65 mV past E_1/2 (Nicholson and Shain 1964, Table II; diffusion_dep),
I_p ∝ v^½ and a charge that falls as v^-½; its tail at 100 mV past the peak is taken from the
simulation in tests/test_peaks.py.

Baselines (one per sweep, never shared between sweeps: the charging current changes sign;
the forward and the reverse sweep can use different methods, BaselineSpec.method_r):
  none       zero.
  constant   median current in a potential window before the peak.
  linear     straight line fitted in that window and extrapolated under the peak.
  two_sided  straight line fitted in two windows, one before and one after the peak. For a
             sweep with no clean stretch before its peak (a reverse sweep that starts on the
             forward wave's tail), the line is interpolated under the peak, not extrapolated.
  modpoly    pybaselines modified polynomial (iterative peak exclusion), order poly_order.
  imodpoly   pybaselines improved modpoly (also iterative, less biased by noise).
  two_point  straight line through the smoothed current at two potentials of the sweep
             (BaselineSpec.points_f/points_r; two clicks on the Fit tab's working plot),
             automatic at the middles of the two automatic windows. A point outside the
             sweep is an error; a peak within WINDOW_MARGIN_V of a point is flagged.
An analysis range (BaselineSpec.crop) keeps only the points of each sweep inside it, applied
AFTER the sweeps are found on the whole recorded potential: it leaves out processes at the
edges (a second wave rising to the vertex, O2 reduction) that a polynomial would otherwise
anchor on. Cropping the whole CV first would join the sweeps at a false vertex, with a jump
of current that the smoothing turns into a peak (seen on a film at 1 V/s).

Each sweep carries warnings (f_warning, r_warning, joined with "; ") when its measurement is
suspect: a peak within WINDOW_MARGIN_V of a baseline window or of the analysis range's edge,
a charge of the wrong sign for the sweep or a negative tail (the baseline lies above the
wave; flagged only below -3σ of the sweep's noise, σ = 1.4826·MAD of i - i_smooth, recorded
as tail_noise = σ/|I_p| in detail mode), or a result that moves when the analysis range is
widened by CROP_PROBE_V (I_p by more than CROP_PROBE_IP_REL, or E_p by more than
CROP_PROBE_EP_V). Passing them does not validate a baseline; failing one shows it is wrong.
arpls (penalised least squares) was tried and left out: on a layer peak over a sloping
background it recovered between 3 % and 94 % of the peak depending on its smoothness.
No baseline knows which part of a slow diffusion tail is background: the decisive baseline
is a blank measured without the redox species. Positions (E_p, ΔE_p) barely depend on it;
I_p, the width, the tail and Q do. Comparing two methods shows how much.

Which sweeps: by default deltaep.sweep_pair's first-cycle pair; `pair=k` reads
segment k (forward) and k + 1 (reverse) of deltaep.segment_bounds, which share its turns.
The user chooses it where the potential alone cannot tell (0 → -0.5 → 0.5 → 0 V with the
wave at 0.25 V: sweep_pair reads legs 1-2, the wave is on 2-3).

Several waves per sweep (measure_waves): each wave is measured by measure_cv inside
its own potential range (intersected with the analysis range) with its own baseline spec;
ranges left empty are found from the forward sweep's most prominent peaks (auto_ranges).
The forward and reverse peaks found in one range are that wave's pair: ΔE_p, E₁/₂ and the
I_p ratio per wave. Each row's `pairing` says "paired", or why the pair is suspect: a
missing partner, a second peak in a sweep's range (AMBIGUOUS_PROMINENCE), ranges that
overlap, or two waves that found the same peak. One wave with no range is measure_cv
exactly, so the single-peak results are unchanged.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from scipy.signal import find_peaks, savgol_filter

from .deltaep import TURN_TOL_V, _merge_steps, segment_bounds, sweep_pair

F = 96485.33212
R = 8.314462618
BASELINES = ("none", "constant", "linear", "two_sided", "modpoly", "imodpoly", "two_point")
WINDOWED = ("constant", "linear", "two_sided")  # methods drawn from potential windows
POINTED = ("two_point",)  # methods drawn through two potentials (BaselineSpec.points_*)
# Most waves per sweep measure_waves takes (the app offers as many).
MAX_WAVES = 4
# A second extreme in a sweep's range whose prominence is at least this fraction of the
# measured peak's makes the wave's pairing ambiguous: two waves overlap in that range.
AMBIGUOUS_PROMINENCE = 0.25
TAIL_DELTA_V = 0.100
# A negative tail is flagged only below -TAIL_NOISE_SIGMAS·σ, σ = 1.4826·median|i - i_smooth|
# over the sweep (the MAD of the noise, robust to the peak itself): after a phase jump the
# true tail is ~0 and noise alone set its sign (2 of the 3 example files).
TAIL_NOISE_SIGMAS = 3.0
MAD_TO_SIGMA = 1.4826  # σ of a normal distribution per median absolute deviation
# A local extreme counts as a peak if it stands out by this fraction of the sweep's current
# range: where the current keeps rising to the vertex, the absolute maximum is not a peak.
MIN_PROMINENCE = 0.03
# Default baseline window: this fraction of the sweep's span, starting after the first part
# (the start or switching transient), in the direction of the sweep.
AUTO_WINDOW = (0.02, 0.15)
# Half-width of the window where a parabola locates Ep and Ip (V): narrower than the
# narrowest peak (a reversible layer's half-width is 45 mV at n = 1).
PEAK_FIT_V = 0.010
# ΔE_p of Nernstian planar diffusion against the switching potential, from
# Nicholson and Shain, Anal. Chem. 36 (1964) 706–723 (correction Anal. Chem. 36 (1964) 1212):
# Table I, p. 708 (cathodic peak at (E - E_1/2)n =
# -28.50 mV) and Table II, p. 710 (anodic peak [E_p(anodic) - E_1/2]n against the switch
# (E_1/2 - E_λ)n), both in mV at 25 °C, so n·ΔE_p = 28.50 + Table II. Both potentials are
# carried in units of RT/F at the tables' 25 °C (NS_RT_F_MV), so the line scales with T.
NS_CATHODIC_PEAK_MV = 28.50
NS_SWITCH_MV = (65.0, 70.0, 75.0, 80.0, 100.0, 150.0, 200.0, 300.0)
NS_ANODIC_PEAK_MV = (34.4, 33.7, 33.3, 32.9, 32.0, 30.7, 29.8, 29.3)
NS_RT_F_MV = R * 298.15 / F * 1e3  # 25.69 mV, the tables' 25 °C
# Tail of Nernstian planar diffusion 100 mV past the peak, n = 1 (see reference()).
DIFFUSION_TAIL_N1 = 0.601
# Temperature range (K around 298.15) where DIFFUSION_TAIL_N1 is offered.
TAIL_T_TOL_K = 5.0
# log10 v rounded to this many decimals counts distinct scan rates (0.1 % apart or more).
RATE_DECIMALS = 3
# Widening of the analysis range used to test a sweep's dependence on it, and the changes
# that flag it. On a film at 1 V/s, moving the upper edge by 20 mV changed a polynomial
# baseline's I_p by 40 %.
CROP_PROBE_V = 0.020
CROP_PROBE_IP_REL = 0.10
CROP_PROBE_EP_V = 0.005
# Fewest points a sweep keeps inside the analysis range.
MIN_SWEEP_POINTS = 10
# A peak this close to (or inside) its constant/linear baseline window is suspect: the
# window then sits on the wave itself and the extrapolated line can create a false extreme
# (seen at 0.05-1 V/s with a reverse window on the steep anodic tail).
WINDOW_MARGIN_V = 0.020


def diffusion_dep(switch_past_V: float, n: int = 1, T_K: float = 298.15) -> float:
    """ΔE_p (V) of Nernstian planar diffusion with the switch switch_past_V beyond E_1/2.

    Nicholson and Shain 1964, Table II (p. 710) plus the Table I cathodic peak (p. 708),
    interpolated linearly in the switch. Past the last printed switch (300/n mV) its value
    (57.8/n mV at 25 °C) is held: the paper prints no further row. NaN closer than the first
    printed switch (65/n mV), where the paper gives no value, or for a non-finite switch
    distance that is not +inf. switch_past_V is measured in the forward sweep's direction.
    """
    if math.isnan(switch_past_V):
        return math.nan
    thermal_mV = R * T_K / F * 1e3
    x = n * switch_past_V * 1e3 / thermal_mV * NS_RT_F_MV  # switch on the tables' mV axis
    if x < NS_SWITCH_MV[0]:
        return math.nan
    anodic = float(np.interp(min(x, NS_SWITCH_MV[-1]), NS_SWITCH_MV, NS_ANODIC_PEAK_MV))
    return (NS_CATHODIC_PEAK_MV + anodic) / NS_RT_F_MV * thermal_mV / n * 1e-3


def reference(n: int = 1, T_K: float = 298.15,
              switch_past_V: float = math.inf) -> dict[str, dict[str, float]]:  # fmt: skip
    """Ideal diagnostics of a reversible Langmuir layer and of Nernstian planar diffusion.

    switch_past_V: how far beyond E_1/2 the CV switched (V, in the forward direction); the
    diffusion ΔE_p follows it (diffusion_dep). The default, a far switch, gives the last
    printed row, 57.8/n mV at 25 °C.
    """
    f = R * T_K / (n * F)
    x = TAIL_DELTA_V / f  # nF·100 mV / RT
    return {
        "layer": {
            "Ep_half_V": 1.763 * f,  # half of the FWHM 3.53 RT/nF (Laviron 1979)
            "tail": 4 * math.exp(x) / (1 + math.exp(x)) ** 2,  # sech² peak, normalised
            "dEp_V": 0.0,
            "dlogIp_dlogv": 1.0,
            "dlogQ_dlogv": 0.0,
        },
        "diffusion": {
            # 2.20 RT/nF: Matsuda and Ayabe, Z. Elektrochem. 59 (1955) 494–503, eq. 22, p. 498
            "Ep_half_V": 2.20 * f,
            # I(Ep + 100 mV)/Ip of a Nernstian planar-diffusion CV, measured on the engine
            # (0.601) and confirmed by an independent Abel-convolution solution (0.6023).
            # No closed form, and the 100 mV offset is not scaled
            # with n or T (n = 2: 0.432; n = 1 at 323 K: 0.625): only n = 1 near 25 °C.
            "tail": DIFFUSION_TAIL_N1 if n == 1 and abs(T_K - 298.15) <= TAIL_T_TOL_K else math.nan,
            # follows the switching potential (Nicholson and Shain 1964, Table II)
            "dEp_V": diffusion_dep(switch_past_V, n, T_K),
            "dlogIp_dlogv": 0.5,
            "dlogQ_dlogv": -0.5,
        },
    }


@dataclass(frozen=True)
class BaselineSpec:
    """How to draw each sweep's baseline; a window None is chosen with AUTO_WINDOW."""

    method: str = "linear"  # forward sweep; also the reverse one unless method_r is set
    window_f: tuple[float, float] | None = None  # V, forward sweep, before its peak
    window_r: tuple[float, float] | None = None  # V, reverse sweep, before its peak
    poly_order: int = 1
    method_r: str | None = None  # reverse sweep; None = the same as method
    after_f: tuple[float, float] | None = None  # V, forward sweep, after its peak (two_sided)
    after_r: tuple[float, float] | None = None  # V, reverse sweep, after its peak (two_sided)
    crop: tuple[float, float] | None = None  # V, analysis range of each sweep (recorded E)
    points_f: tuple[float, float] | None = None  # V, forward sweep, two_point's potentials
    points_r: tuple[float, float] | None = None  # V, reverse sweep, two_point's potentials

    def sweep(self, tag: str) -> tuple[str, tuple | None, tuple | None]:
        """(method, window before the peak, window after it) of sweep 'f' or 'r'."""
        if tag == "f":
            return self.method, self.window_f, self.after_f
        return self.method_r or self.method, self.window_r, self.after_r

    def points(self, tag: str) -> tuple[float, float] | None:
        """The two potentials of sweep 'f' or 'r' for two_point; None = automatic."""
        return self.points_f if tag == "f" else self.points_r

    def validate(self) -> None:
        """Raise ValueError for an unknown method or a malformed window or range."""
        for m in (self.method, self.method_r or self.method):
            if m not in BASELINES:
                raise ValueError(f"baseline must be one of {BASELINES}")
        for w in (self.window_f, self.window_r, self.after_f, self.after_r, self.crop,
                  self.points_f, self.points_r):  # fmt: skip
            if w is not None and not (len(w) == 2 and all(map(math.isfinite, w)) and w[0] < w[1]):
                raise ValueError("a window or range is (lower, upper) in V with lower < upper")
        if not isinstance(self.poly_order, int) or self.poly_order < 0:
            raise ValueError("poly_order must be an integer ≥ 0")


def auto_window(e: np.ndarray, direction: float) -> tuple[float, float]:
    """Window AUTO_WINDOW of the sweep's span, measured from its start in its direction."""
    start, span = float(e[0]), float(abs(e[-1] - e[0]))
    a, b = (start + direction * k * span for k in AUTO_WINDOW)
    return (min(a, b), max(a, b))


def auto_after_window(e: np.ndarray, direction: float) -> tuple[float, float]:
    """Window AUTO_WINDOW of the sweep's span, measured back from its end."""
    end, span = float(e[-1]), float(abs(e[-1] - e[0]))
    a, b = (end - direction * k * span for k in AUTO_WINDOW)
    return (min(a, b), max(a, b))


def auto_points(e: np.ndarray, direction: float) -> tuple[float, float]:
    """two_point's automatic potentials: the middles of the two automatic windows."""
    lo = sum(auto_window(e, direction)) / 2
    hi = sum(auto_after_window(e, direction)) / 2
    return (min(lo, hi), max(lo, hi))


def smooth(e: np.ndarray, i: np.ndarray, smooth_V: float) -> np.ndarray:
    """Quadratic Savitzky–Golay over smooth_V of potential (at least 5 points, odd)."""
    if smooth_V <= 0 or e.size < 7:
        return i
    step = abs(float(e[-1] - e[0])) / (e.size - 1) or TURN_TOL_V
    win = max(5, int(round(smooth_V / step)) | 1)
    win = min(win, e.size if e.size % 2 else e.size - 1)
    return savgol_filter(i, win, 2)


def _in_window(e: np.ndarray, w: tuple[float, float]) -> np.ndarray:
    """Points of e inside window w; ValueError with fewer than 3."""
    m = (e >= w[0]) & (e <= w[1])
    if m.sum() < 3:
        raise ValueError(f"fewer than 3 points in the baseline window {w[0]:.3f}–{w[1]:.3f} V")
    return m


def baseline(e: np.ndarray, i: np.ndarray, direction: float, method: str,
             window: tuple[float, float] | None, after: tuple[float, float] | None = None,
             poly_order: int = 1, points: tuple[float, float] | None = None
             ) -> np.ndarray:  # fmt: skip
    """Baseline current of one sweep on its own potentials (A); windows None are automatic."""
    if method == "none":
        return np.zeros_like(i)
    if method == "two_point":
        p = points if points is not None else auto_points(e, direction)
        lo, hi = float(np.min(e)), float(np.max(e))
        for x in p:
            if not lo <= x <= hi:
                raise ValueError(f"the baseline point {x:.3f} V is outside the sweep "
                                 f"({lo:.3f}–{hi:.3f} V)")  # fmt: skip
        o = np.argsort(e, kind="stable")
        y0, y1 = np.interp(p, e[o], i[o])  # i is the smoothed current (_sweep)
        return y0 + (y1 - y0) / (p[1] - p[0]) * (e - p[0])
    if method in WINDOWED:
        m = _in_window(e, window if window is not None else auto_window(e, direction))
        if method == "constant":
            return np.full_like(i, float(np.median(i[m])))
        if method == "two_sided":
            m = m | _in_window(e, after if after is not None else auto_after_window(e, direction))
        k, c = np.polyfit(e[m], i[m], 1)
        return k * e + c
    from pybaselines import Baseline  # optional at import time of the package

    o = np.argsort(e, kind="stable")
    fitter = Baseline(x_data=e[o])
    y = direction * i[o]  # pybaselines expects peaks pointing up
    fit = fitter.modpoly if method == "modpoly" else fitter.imodpoly
    base, _ = fit(y, poly_order=poly_order)
    out = np.empty_like(i)
    out[o] = direction * base
    return out


def _vertex_fit(e: np.ndarray, y: np.ndarray, j: int, direction: float) -> tuple[float, float]:
    """Ep and Ip from a parabola fitted within ±PEAK_FIT_V of point j.

    The single highest point is biased upwards by noise, and every quantity measured at
    Ip/2 inherits that bias. Falls back to point j if the fit has no maximum inside the
    window (too few points, or a curvature of the wrong sign).

    Only the run of points around j along which E keeps moving in the sweep direction is
    used: with R_u the corrected potential can fold back, and points from the fold then fall
    within ±PEAK_FIT_V of E_p too (they pulled I_p from 1 to 0.64 µA).
    """
    near = np.abs(e - e[j]) <= PEAK_FIT_V
    lo, hi = j, j
    while lo > 0 and near[lo - 1] and direction * (e[lo] - e[lo - 1]) >= 0:
        lo -= 1
    while hi < e.size - 1 and near[hi + 1] and direction * (e[hi + 1] - e[hi]) >= 0:
        hi += 1
    m = slice(lo, hi + 1)
    if hi - lo + 1 >= 5:
        a, b, c = np.polyfit(e[m] - e[j], y[m], 2)
        if a * y[j] < 0:  # opens towards the baseline: a true extreme
            x = -b / (2 * a)
            if abs(x) <= PEAK_FIT_V:
                return float(e[j] + x), float(c - b * b / (4 * a))
    return float(e[j]), float(y[j])


def _sweep(e_rec: np.ndarray, i: np.ndarray, v: float, direction: float,
           spec: BaselineSpec, tag: str, smooth_V: float, detail: bool,
           Ru_ohm: float = 0.0) -> dict:  # fmt: skip
    """Peak descriptors of one recorded sweep; direction +1 anodic, -1 cathodic.

    The sweep is a monotonic stretch of the RECORDED potential. With R_u > 0 the
    descriptors of potential (E_p, width, tail, baseline windows) use E - i·R_u, which need
    not be monotonic, while the charge is integrated over the recorded potential in time
    order: Q = ∫ i dE_rec / (direction·v) = ∫ i dt (the corrected potential does not move
    at v, so integrating over it would be wrong).
    """
    e_rec, i = _merge_steps(e_rec, i)
    ism = smooth(e_rec, i, smooth_V)
    e = e_rec - ism * Ru_ohm if Ru_ohm > 0 else e_rec
    method, window, after = spec.sweep(tag)
    points = spec.points(tag)
    base = baseline(e, ism, direction, method, window, after, spec.poly_order, points)
    corr = ism - base
    out: dict = {"status": "ok"}
    if detail:
        out.update(E=e, I=i, I_smooth=ism, base=base, E_recorded=e_rec)
    out["Q_C"] = float(np.trapezoid(corr, e_rec) / (direction * v))
    y = direction * corr
    rng = float(np.ptp(y)) or 1.0
    idx, props = find_peaks(y, prominence=MIN_PROMINENCE * rng)
    if not len(idx):
        out["status"] = "no peak"
        return out
    prom = props["prominences"]
    j = int(idx[np.argmax(prom)])
    # other extremes nearly as prominent: two waves share this range (measure_waves)
    out["n_peaks"] = int((prom >= AMBIGUOUS_PROMINENCE * prom.max()).sum())
    ep, ip = _vertex_fit(e, corr, j, direction)
    if not (np.isfinite(ip) and direction * ip > 0):
        # a local extreme on the wrong side of the baseline (an offset with baseline "none",
        # or a baseline above the wave): its I_p, width, tail and slopes would mean nothing
        out["status"] = "peak on the wrong side of the baseline (choose another baseline)"
        return out
    # E_p on the recorded potential too: the analysis range is set on it, so its edges are
    # compared with this, not with E - i·R_u
    out.update(Ep_V=ep, Ip_A=ip, Ep_recorded_V=float(e_rec[j]))
    warns = []
    if method in WINDOWED:
        wins = [window if window is not None else auto_window(e, direction)]
        if method == "two_sided":
            wins.append(after if after is not None else auto_after_window(e, direction))
        for lo, hi in wins:
            if lo - WINDOW_MARGIN_V <= ep <= hi + WINDOW_MARGIN_V:
                warns.append(
                    f"peak at {ep:.3f} V is within {WINDOW_MARGIN_V * 1e3:.0f} mV of its baseline "
                    f"window {lo:.3f}–{hi:.3f} V: it may be an artefact of the baseline; move "
                    "the window off the wave or use another baseline"
                )
    if method in POINTED:
        for x in points if points is not None else auto_points(e, direction):
            if abs(ep - x) <= WINDOW_MARGIN_V:
                warns.append(
                    f"peak at {ep:.3f} V is within {WINDOW_MARGIN_V * 1e3:.0f} mV of its "
                    f"baseline point at {x:.3f} V: move the point off the wave"
                )
    if not direction * out["Q_C"] > 0:
        warns.append("charge of the wrong sign for this sweep: the baseline lies above the wave")
    # half-peak potential on the side the sweep comes from (time order), interpolated
    h = next((k for k in range(j, -1, -1) if y[k] <= abs(ip) / 2), None)
    if h is not None and h < j:
        e_half = float(np.interp(abs(ip) / 2, [y[h], y[h + 1]], [e[h], e[h + 1]]))
        out["Ep_half_V"] = abs(ep - e_half)
    e_tail = ep + direction * TAIL_DELTA_V
    # first point past e_tail after the peak, in time order; k - 1 is then before it, so the
    # pair brackets e_tail. No test on the sweep's end points: a folded E - i·R_u can cross
    # e_tail inside the sweep while both ends lie on one side.
    after = np.flatnonzero(direction * (e[j:] - e_tail) >= 0)
    if after.size and after[0] > 0:
        k = j + int(after[0])
        k0 = k - 1
        de = e[k] - e[k0]
        frac = (e_tail - e[k0]) / de if de else 0.0
        out["tail"] = float((corr[k0] + frac * (corr[k] - corr[k0])) / ip)
        # σ of the raw points against the smoothed ones: conservative for a smoothed tail
        sigma = MAD_TO_SIGMA * float(np.median(np.abs(i - ism)))
        if detail:
            out["tail_noise"] = sigma / abs(ip)
        if out["tail"] * abs(ip) < -TAIL_NOISE_SIGMAS * sigma:
            warns.append("negative tail: the baseline crosses the wave after the peak")
    if warns:
        out["warning"] = "; ".join(warns)
    return out


def measure_cv(E, i, v: float, spec: BaselineSpec = BaselineSpec(), Ru_ohm: float = 0.0,
               smooth_V: float = 0.004, detail: bool = False,
               pair: int | None = None) -> dict:  # fmt: skip
    """Peak descriptors of the first cycle of a CV; keys prefixed f_ (forward), r_ (reverse).

    The sweeps are found on the RECORDED potential by deltaep.sweep_pair, as in
    deltaep.measured_peaks: forward is the first leg, or the second one when a three-segment
    scan's leading leg is shorter than its return to E_start (0 → -0.3 → 0.8 → 0 V reads
    the oxidation and the reduction after it); reverse is the leg after the forward one, up
    to the next turn. Later cycles are not read, and "sweeps" says which legs were ("1-2" or
    "2-3"). `pair=k` reads segments k and k + 1 instead (sweep_bounds). E - i·R_u, when
    R_u > 0, and the analysis range are applied within each sweep afterwards, so a fold of
    the corrected potential or a crop is never taken for a switching point. Currents are
    IUPAC (anodic > 0); Ip and Q keep their sign.
    """
    spec.validate()
    E, i = np.asarray(E, float), np.asarray(i, float)
    ok = np.isfinite(E) & np.isfinite(i)
    E, i = E[ok], i[ok]
    out = _measure(E, i, v, spec, Ru_ohm, smooth_V, detail, pair)
    if spec.crop is not None and out.get("status") != "too few points or no scan rate":
        _probe_crop(out, E, i, v, spec, Ru_ohm, smooth_V, pair)
    return out


def sweep_bounds(E: np.ndarray, pair: int | None = None
                 ) -> tuple[int, int, int, float, str] | str:  # fmt: skip
    """(start, switch, end, direction, label) of the two sweeps read, or why not.

    pair None: deltaep.sweep_pair (label "1-2" or "2-3"). pair k: segment k of
    deltaep.segment_bounds as the forward sweep and k + 1 as the reverse one (label
    "k-(k+1)"); its turns are sweep_pair's, so the automatic choice is one of these.
    """
    if pair is None:
        p = sweep_pair(E)
        if isinstance(p, str):
            return p
        return (*p, "1-2" if p[0] == 0 else "2-3")
    segs = segment_bounds(E)
    if isinstance(pair, bool) or not isinstance(pair, int) or not 1 <= pair < len(segs):
        return f"no segments {pair}-{pair + 1} in this file (it has {len(segs)})"
    (a, b), (_, c) = segs[pair - 1], segs[pair]
    return a, b, c, (1.0 if E[b] > E[a] else -1.0), f"{pair}-{pair + 1}"


def _probe_crop(out: dict, E, i, v: float, spec: BaselineSpec, Ru_ohm: float,
                smooth_V: float, pair: int | None = None) -> None:  # fmt: skip
    """Warn on each sweep whose E_p or I_p moves when the analysis range is widened."""
    lo, hi = spec.crop
    wide = replace(spec, crop=(lo - CROP_PROBE_V, hi + CROP_PROBE_V))
    alt = _measure(E, i, v, wide, Ru_ohm, smooth_V, False, pair)
    for tag in ("f", "r"):
        if out.get(f"{tag}_status") != "ok":
            continue
        if alt.get(f"{tag}_status") != "ok":
            msg = f"no peak once the analysis range is widened by {CROP_PROBE_V * 1e3:.0f} mV"
        else:
            dip = abs(alt[f"{tag}_Ip_A"] / out[f"{tag}_Ip_A"] - 1)
            dep = abs(alt[f"{tag}_Ep_V"] - out[f"{tag}_Ep_V"])
            if dip <= CROP_PROBE_IP_REL and dep <= CROP_PROBE_EP_V:
                continue
            msg = (f"depends on the analysis range: widened by {CROP_PROBE_V * 1e3:.0f} mV, "
                   f"I_p changes {dip:.0%} and E_p {dep * 1e3:.1f} mV")  # fmt: skip
        prev = out.get(f"{tag}_warning")
        out[f"{tag}_warning"] = f"{prev}; {msg}" if prev else msg


def _vertex_current(E, i, k_s: int, k_v: int, k_e: int, smooth_V: float) -> float:
    """Current at the switching point, smoothed as the sweeps are, for E - i·R_u there.

    The sweeps' current is merged per staircase step and smoothed with smooth()'s window;
    the raw vertex point is not, so a spike there moved the switch by its own i·R_u and
    could push diffusion_dep below Table II (NaN reference).
    The pair is merged as one run, so a vertex plateau is one averaged step, and the
    Savitzky–Golay window is centred on the vertex, an interior point in time: a quadratic
    fitted at the forward sweep's edge follows its last point almost entirely. The window
    is narrowed to the points available on the shorter side; with fewer than 2 there, or
    smoothing off, the merged (or raw) vertex value is returned.
    """
    if smooth_V <= 0:
        return float(i[k_v])
    seg = E[k_s : k_e + 1]
    et, jt = _merge_steps(seg, i[k_s : k_e + 1])
    # merged index of the vertex: the steps that start at or before it, less one
    idx = int(np.count_nonzero(np.diff(seg[: k_v - k_s + 1]) != 0))
    half = min(idx, jt.size - 1 - idx)
    if idx < 6 or half < 2:
        return float(jt[idx])
    step = abs(float(et[idx] - et[0])) / idx or TURN_TOL_V  # the forward sweep's spacing
    win = min(max(5, int(round(smooth_V / step)) | 1), 2 * half + 1)
    lo = idx - win // 2
    return float(savgol_filter(jt[lo : lo + win], win, 2, mode="interp")[win // 2])


def _measure(E, i, v: float, spec: BaselineSpec, Ru_ohm: float, smooth_V: float,
             detail: bool, pair: int | None = None) -> dict:  # fmt: skip
    """measure_cv on finite arrays, without the analysis-range probe."""
    out: dict = {"v_Vs": v, "status": "ok"}
    if E.size < 20 or not (math.isfinite(v) and v > 0):
        out["status"] = "too few points or no scan rate"
        return out
    bounds = sweep_bounds(E, pair)
    if isinstance(bounds, str):
        out["status"] = bounds
        return out
    k_s, k_v, k_e, sign, out["sweeps"] = bounds
    for tag, (a, b, d) in {"f": (k_s, k_v, sign), "r": (k_v, k_e, -sign)}.items():
        es, js = E[a : b + 1], i[a : b + 1]
        if spec.crop is not None:
            keep = (es >= spec.crop[0]) & (es <= spec.crop[1])
            cut = [x for x in spec.crop if (es < x).any() and (es > x).any()]  # edges that cut
            es, js = es[keep], js[keep]
            if es.size < MIN_SWEEP_POINTS:
                out[f"{tag}_status"] = (f"fewer than {MIN_SWEEP_POINTS} points in the analysis "
                                        "range")  # fmt: skip
                continue
        res = _sweep(es, js, v, d, spec, tag, smooth_V, detail, Ru_ohm)
        if spec.crop is not None and res.get("status") == "ok":
            ep_rec = res["Ep_recorded_V"]
            near = [x for x in cut if abs(ep_rec - x) < WINDOW_MARGIN_V]
            if near:
                msg = (f"peak at {ep_rec:.3f} V (recorded potential) is within "
                       f"{WINDOW_MARGIN_V * 1e3:.0f} mV of the analysis range's edge at "
                       f"{near[0]:.3f} V")  # fmt: skip
                res["warning"] = f"{res['warning']}; {msg}" if res.get("warning") else msg
        out.update({f"{tag}_{k}": x for k, x in res.items()})
    if out.get("f_status") == "ok" and out.get("r_status") == "ok":
        out["dEp_V"] = abs(out["f_Ep_V"] - out["r_Ep_V"])
        out["E_half_V"] = (out["f_Ep_V"] + out["r_Ep_V"]) / 2
        out["Ip_ratio"] = abs(out["r_Ip_A"] / out["f_Ip_A"])
        # how far past E_1/2 the sweep turned, on the potential the peaks were read on
        e_switch = float(E[k_v]) - _vertex_current(E, i, k_s, k_v, k_e, smooth_V) * Ru_ohm
        out["switch_past_V"] = sign * (e_switch - out["E_half_V"])
    else:
        out["status"] = "missing peak"
    return out


def with_range(spec: BaselineSpec, rng: tuple[float, float] | None) -> BaselineSpec:
    """spec measured inside a wave's potential range: its crop becomes the range, cut to
    the analysis range already set; ValueError when the two do not overlap."""
    if rng is None:
        return spec
    lo, hi = float(min(rng)), float(max(rng))
    if spec.crop is not None:
        lo, hi = max(lo, spec.crop[0]), min(hi, spec.crop[1])
    if not lo < hi:
        raise ValueError(f"the wave's range {min(rng):.3f}–{max(rng):.3f} V lies outside the "
                         "analysis range")  # fmt: skip
    return replace(spec, crop=(lo, hi))


def _top_peaks(e_rec: np.ndarray, corr: np.ndarray, n: int) -> np.ndarray:
    """Recorded potentials of the n most prominent extremes of a sweep's corrected current,
    sorted (e_rec is monotonic, so its ends give the direction)."""
    direction = 1.0 if e_rec[-1] > e_rec[0] else -1.0
    y = direction * corr
    idx, props = find_peaks(y, prominence=MIN_PROMINENCE * (float(np.ptp(y)) or 1.0))
    top = idx[np.argsort(props["prominences"])[::-1][:n]]
    return np.sort(e_rec[top])


def auto_ranges(E, i, v: float, n: int, spec: BaselineSpec = BaselineSpec(),
                Ru_ohm: float = 0.0, smooth_V: float = 0.004, pair: int | None = None
                ) -> list[tuple[float, float]] | str:  # fmt: skip
    """n adjacent potential ranges, one per wave, or why they cannot be found.

    The n most prominent peaks of the forward sweep (above spec's baseline, inside its
    analysis range) set the waves; with as many reverse peaks, each cut lies halfway
    between the mid-points of neighbouring (forward, reverse) pairs, else halfway between
    forward peaks. The outer ranges run to the ends of the sweeps read. The baseline and
    the peaks are measured as the waves will be (with E − i·R_u when R_u > 0, the axis of
    the spec's windows and points), but the cuts are placed at the peaks' RECORDED
    potentials, the axis the ranges crop.
    """
    m = measure_cv(E, i, v, spec, Ru_ohm, smooth_V, detail=True, pair=pair)
    if "f_E" not in m:
        return str(m.get("f_status") or m.get("status"))
    found, ends = {}, []
    for tag in ("f", "r"):
        if f"{tag}_E" not in m:
            continue
        e = np.ravel(m[f"{tag}_E_recorded"])
        found[tag] = _top_peaks(e, np.ravel(m[f"{tag}_I_smooth"] - m[f"{tag}_base"]), n)
        ends += [float(e.min()), float(e.max())]
    if found["f"].size < n:
        return f"{found['f'].size} peak(s) in the forward sweep for {n} waves"
    pos = found["f"]
    if found.get("r", np.empty(0)).size == n:
        pos = (pos + found["r"]) / 2
    edges = [min(ends), *((pos[:-1] + pos[1:]) / 2), max(ends)]
    return [(float(edges[k]), float(edges[k + 1])) for k in range(n)]


def pairing(row: dict) -> str:
    """'paired', or what is wrong with a wave's (forward, reverse) pair, from its own row."""
    f, r = row.get("f_status") == "ok", row.get("r_status") == "ok"
    if not (f or r):
        return "no peak"
    if not r:
        return "missing partner: no reverse peak"
    if not f:
        return "missing partner: no forward peak"
    extra = [name for tag, name in (("f", "forward"), ("r", "reverse"))
             if row.get(f"{tag}_n_peaks", 1) > 1]  # fmt: skip
    if extra:
        return f"ambiguous: another peak in the {' and '.join(extra)} sweep's range"
    return "paired"


def _cross_pairing(rows: list[dict]) -> None:
    """Add to each wave's pairing what only the other waves show: ranges that overlap, or
    two waves that measured the same peak."""
    for a in rows:
        why = []
        for b in rows:
            if b is a:
                continue
            ra, rb = a.get("wave_range_V"), b.get("wave_range_V")
            if ra is not None and rb is not None and ra[0] < rb[1] and rb[0] < ra[1]:
                why.append(f"range overlaps wave {b['wave']}")
            for tag, name in (("f", "forward"), ("r", "reverse")):
                ea, eb = a.get(f"{tag}_Ep_V"), b.get(f"{tag}_Ep_V")
                if (a.get(f"{tag}_status") == b.get(f"{tag}_status") == "ok"
                        and abs(ea - eb) <= WINDOW_MARGIN_V):  # fmt: skip
                    why.append(f"same {name} peak as wave {b['wave']}")
        if why:
            p = a["pairing"]
            head = "ambiguous" if p == "paired" else p
            a["pairing"] = f"{head}; {'; '.join(why)}"


def measure_waves(E, i, v: float, specs, ranges=None, Ru_ohm: float = 0.0,
                  smooth_V: float = 0.004, detail: bool = False,
                  pair: int | None = None) -> list[dict]:  # fmt: skip
    """One row per wave: measure_cv inside the wave's range with the wave's own spec.

    specs: one BaselineSpec per wave (its crop is the analysis range); ranges: one
    (lo, hi) per wave in V on the recorded potential, None = found by auto_ranges (on the
    first wave's spec); when they cannot be found only those waves get the status. Each
    row adds `wave` (1-based), `wave_range_V` and `pairing`. One wave without a range is
    measure_cv itself, unchanged.
    """
    specs = list(specs)
    n = len(specs)
    if not 1 <= n <= MAX_WAVES:
        raise ValueError(f"from 1 to {MAX_WAVES} waves")
    ranges = [None] * n if ranges is None else list(ranges)
    if len(ranges) != n:
        raise ValueError("one range (or None) per wave")
    if n == 1 and ranges[0] is None:
        out = measure_cv(E, i, v, specs[0], Ru_ohm, smooth_V, detail, pair)
        out.update(wave=1, wave_range_V=None)
        out["pairing"] = pairing(out)
        return [out]
    missing = None
    if any(r is None for r in ranges):
        try:
            found = auto_ranges(E, i, v, n, specs[0], Ru_ohm, smooth_V, pair)
        except ValueError as exc:  # the waves with a range still count
            found = str(exc)
        if isinstance(found, str):
            missing = f"waves not found: {found}"  # only the waves with no range of their own
        else:
            ranges = [r if r is not None else a for r, a in zip(ranges, found)]
    rows = []
    for k, (spec, rng) in enumerate(zip(specs, ranges), start=1):
        if rng is None:  # a given range is measured all the same
            rows.append({"v_Vs": v, "status": missing, "wave": k, "wave_range_V": None,
                         "pairing": "no peak"})  # fmt: skip
            continue
        rng = (float(min(rng)), float(max(rng)))
        try:
            m = measure_cv(E, i, v, with_range(spec, rng), Ru_ohm, smooth_V, detail, pair)
        except ValueError as exc:
            m = {"v_Vs": v, "status": str(exc)}
        m.update(wave=k, wave_range_V=rng)
        m["pairing"] = pairing(m)
        rows.append(m)
    _cross_pairing(rows)
    return rows


SLOPES = {
    "dlogIp_dlogv": ("f_Ip_A", True),
    "dlogQ_dlogv": ("f_Q_C", True),
    "dEpf_dlogv_V": ("f_Ep_V", False),
    "dEpr_dlogv_V": ("r_Ep_V", False),
}


def series_slopes(rows: list[dict]) -> dict[str, float]:
    """Slopes against log10 v over the rows with a finite value.

    Only sweeps whose peak was measured (status "ok") count: Q exists for a sweep with no
    peak, or with one on the wrong side of the baseline, but a charge trend from them would
    read as a peak diagnostic. NaN with fewer than 3 points or
    fewer than 2 distinct scan rates (replicates at one rate have no slope; polyfit would
    raise on an all-equal axis). Logarithmic slopes use |I_p|
    and |Q|: a scan that starts with a reduction has negative forward values and the same
    trends.
    """
    out = {}
    for name, (key, log_y) in SLOPES.items():
        pts = [(r["v_Vs"], r.get(key)) for r in rows if r.get(key[:2] + "status") == "ok"]
        pts = [(v, abs(y) if log_y else y) for v, y in pts
               if y is not None and np.isfinite(y) and (not log_y or y != 0) and v > 0]  # fmt: skip
        x = np.log10([p[0] for p in pts])
        if len(pts) < 3 or np.unique(np.round(x, RATE_DECIMALS)).size < 2:
            out[name] = math.nan
            continue
        y = np.array([p[1] for p in pts])
        out[name] = float(np.polyfit(x, np.log10(y) if log_y else y, 1)[0])
    return out


def series_flags(rows: list[dict]) -> dict[str, int]:
    """Per slope in SLOPES, how many of the points it uses carry a baseline-window warning.

    The slopes are computed from flagged peaks too; a trends table read on its own has to
    say so.
    """
    out = {}
    for name, (key, log_y) in SLOPES.items():
        warn = key[:2] + "warning"  # f_Ip_A -> f_warning
        out[name] = sum(
            1 for r in rows
            if r.get(warn) and r.get(key[:2] + "status") == "ok"
            and (y := r.get(key)) is not None and np.isfinite(y)
            and (not log_y or y != 0) and r["v_Vs"] > 0
        )  # fmt: skip
    return out


# Labels of verdict(), from the layer side to the diffusion side and beyond.
VERDICTS = ("beyond layer", "layer", "between", "diffusion", "beyond diffusion")
# Fraction of the layer-diffusion interval a value may pass an ideal by and still take its
# label (verdict()).
BEYOND_MARGIN = 1 / 6


def verdict(value: float, key: str, ref: dict) -> str:
    """Where a value lies between the ideal reversible layer and Nernstian diffusion.

    x = (value - diffusion)/(layer - diffusion): "layer" for 2/3 < x ≤ 1 + BEYOND_MARGIN,
    "between" for 1/3 ≤ x ≤ 2/3, "diffusion" for −BEYOND_MARGIN ≤ x < 1/3, "beyond
    diffusion" below (wider, more separated, more tail or a smaller slope than Nernstian
    diffusion) and "beyond layer" above. The margin keeps an ideal case measured a little off
    (a layer's width at 44.6 mV for 45.3) on its own side. Both ideals are REVERSIBLE: slow
    electron transfer or R_u also widen and separate the peaks, so "beyond diffusion" on ΔE_p
    or the width means "not ideal", not "diffusion". "" when the value or a reference is not
    finite. key is a key of reference()[case].
    """
    lay, dif = ref["layer"][key], ref["diffusion"][key]
    if not (math.isfinite(value) and math.isfinite(lay) and math.isfinite(dif)):
        return ""
    x = (value - dif) / (lay - dif)  # 0 = diffusion, 1 = layer
    if x < -BEYOND_MARGIN:
        return "beyond diffusion"
    if x > 1 + BEYOND_MARGIN:
        return "beyond layer"
    return "layer" if x > 2 / 3 else "diffusion" if x < 1 / 3 else "between"


def compare(values: dict[str, float], key: str, ref: dict, min_valid: int = 3) -> dict:
    """Verdict common to several baselines' values of one quantity (NaN = not valid).

    Returns n_valid, min, max, one verdict per baseline and the conclusion: the shared
    verdict, "depends on the baseline", "fewer than {min_valid} valid baselines", or "no
    reference" when the ideal values are not defined (the diffusion tail for n ≠ 1).
    """
    valid = {b: v for b, v in values.items() if v is not None and math.isfinite(v)}
    if not (math.isfinite(ref["layer"][key]) and math.isfinite(ref["diffusion"][key])):
        return {"n_valid": len(valid),
                "min": min(valid.values()) if valid else math.nan,
                "max": max(valid.values()) if valid else math.nan,
                "verdicts": {}, "conclusion": "no reference"}  # fmt: skip
    per = {b: verdict(v, key, ref) for b, v in valid.items()}
    got = set(per.values())
    if len(valid) < min_valid:
        conclusion = f"fewer than {min_valid} valid baselines"
    elif len(got) == 1:
        conclusion = got.pop()
    else:
        conclusion = "depends on the baseline"
    return {
        "n_valid": len(valid),
        "min": min(valid.values()) if valid else math.nan,
        "max": max(valid.values()) if valid else math.nan,
        "verdicts": per,
        "conclusion": conclusion,
    }


# --- Nicholson's reverse-peak ratio -------------------------------------------------
# Nicholson, Anal. Chem. 38 (1966) 1406, eq. 1:
# i_rev/i_fwd = (i_rev)0/(i_fwd)0 + 0.485 (i_sp)0/(i_fwd)0
# + 0.086, every current read from the zero-current axis, i_sp at the switching potential.
NICHOLSON_SP = 0.485
NICHOLSON_OFFSET = 0.086
# Nicholson's validity: the switch at least 60/n mV past the forward peak (V·n).
NICHOLSON_SWITCH_V = 0.060
# How the background was removed before reading currents from the zero axis; anything else
# (None) is computed with a warning (warn and compute: the background may
# have been removed outside the app or be negligible; the value is then unchecked).
BACKGROUND_REMOVED = ("blank subtracted",)


def _zero_axis_peak(e: np.ndarray, ism: np.ndarray, direction: float) -> tuple[float, float] | None:
    """(E_p, I_p) of the most prominent extreme of a sweep in its direction, from the zero
    axis (parabolic vertex, as _sweep), or None when the sweep has no resolved extreme."""
    if e.size < 3:
        return None
    y = direction * ism
    idx, props = find_peaks(y, prominence=MIN_PROMINENCE * (float(np.ptp(y)) or 1.0))
    if not len(idx):
        return None
    return _vertex_fit(e, ism, int(idx[np.argmax(props["prominences"])]), direction)


def nicholson(E, i, v: float, n: int = 1, background: str | None = None,
              Ru_ohm: float = 0.0, smooth_V: float = 0.004, pair: int | None = None,
              crop: tuple[float, float] | None = None) -> dict:  # fmt: skip
    """Nicholson's (1966) ratio of the reverse to the forward peak current of one CV wave.

    Keys prefixed nic_: status, ratio, Ip_rev_A (the Nicholson-estimated reverse peak,
    ratio × the zero-axis forward peak, signed as the reverse sweep), Ip_fwd0_A,
    Ip_rev0_A and I_switch0_A (the zero-axis readings), switch_past_mV (how far the switch
    lies past the forward peak), background and warning. The sweeps are measure_cv's
    (`pair`), each smoothed apart, E − i·R_u for the potentials when R_u > 0. Written for a
    reduction first and mirrored for an oxidation first: currents are taken in each sweep's
    own direction. No forward or no resolved reverse extreme is a status, not a value.
    Warnings: background not removed (the zero axis is then wrong), a switch closer than
    60/n mV, and a reverse extreme still on the forward side of zero (outside the printed
    prescription, unvalidated). kτ is never checked: Nicholson's range is 0.05–1.25.
    `crop` (recorded potential, the analysis range): both peaks are looked for inside it, as
    measure_cv's are (otherwise another wave could be read); i_sp stays the current
    at the switch, wherever the range ends.
    """
    out: dict = {"nic_status": "ok", "nic_background": background or "not removed"}
    E, i = np.asarray(E, float), np.asarray(i, float)
    ok = np.isfinite(E) & np.isfinite(i)
    E, i = E[ok], i[ok]
    if E.size < 20 or not (math.isfinite(v) and v > 0):
        out["nic_status"] = "too few points or no scan rate"
        return out
    bounds = sweep_bounds(E, pair)
    if isinstance(bounds, str):
        out["nic_status"] = bounds
        return out
    a, b, c, sign, _ = bounds
    sweeps = []
    for lo, hi in ((a, b), (b, c)):
        e_rec, cur = _merge_steps(E[lo : hi + 1], i[lo : hi + 1])
        if e_rec.size < MIN_SWEEP_POINTS:
            out["nic_status"] = f"fewer than {MIN_SWEEP_POINTS} points in a sweep"
            return out
        ism = smooth(e_rec, cur, smooth_V)
        e = e_rec - ism * Ru_ohm if Ru_ohm > 0 else e_rec
        if crop is None:
            sweeps.append((e, ism, e, ism))
            continue
        # the peaks are read on the cropped sweep, smoothed apart, as measure_cv crops
        # before smoothing (points outside would move the vertex fit)
        keep = (e_rec >= crop[0]) & (e_rec <= crop[1])
        ic = smooth(e_rec[keep], cur[keep], smooth_V)
        ec = e_rec[keep] - ic * Ru_ohm if Ru_ohm > 0 else e_rec[keep]
        sweeps.append((e, ism, ec, ic))
    (e_f, i_f, ec_f, ic_f), (_, _, ec_r, ic_r) = sweeps
    fwd = _zero_axis_peak(ec_f, ic_f, sign)
    if fwd is None or not sign * fwd[1] > 0:
        out["nic_status"] = "no forward peak above the zero-current axis"
        return out
    rev = _zero_axis_peak(ec_r, ic_r, -sign)
    if rev is None:
        out["nic_status"] = "no resolved reverse peak"
        return out
    fwd0, sp0, rev0 = sign * fwd[1], sign * float(i_f[-1]), -sign * rev[1]
    ratio = rev0 / fwd0 + NICHOLSON_SP * sp0 / fwd0 + NICHOLSON_OFFSET
    past = sign * (float(e_f[-1]) - fwd[0])
    out.update(nic_ratio=float(ratio), nic_Ip_rev_A=float(-sign * ratio * fwd0),
               nic_Ip_fwd0_A=float(fwd[1]), nic_Ip_rev0_A=float(rev[1]),
               nic_I_switch0_A=float(i_f[-1]), nic_switch_past_mV=past * 1e3)  # fmt: skip
    warns = []
    if background not in BACKGROUND_REMOVED:
        warns.append("background not removed: Nicholson reads every current from the "
                     "zero-current axis, so on raw data the ratio is wrong (subtract a "
                     "blank)")  # fmt: skip
    if past < NICHOLSON_SWITCH_V / n:
        warns.append(f"switch only {past * 1e3:.0f} mV past the forward peak, under the "
                     f"{NICHOLSON_SWITCH_V * 1e3 / n:.0f} mV the equation needs")  # fmt: skip
    if rev0 <= 0:
        warns.append("the reverse peak is still on the forward side of zero: outside the "
                     "printed prescription, unvalidated")  # fmt: skip
    if warns:
        out["nic_warning"] = "; ".join(warns)
    return out


# --- Per cycle ------------------------------------------------------------------------
# Changes from cycle to cycle: (column, key, kind) with kind "ratio" (this cycle over the
# previous one and over the first) or "shift" (this cycle minus the previous one, V).
CYCLE_CHANGES = (("Q_fwd", "f_Q_C", "ratio"), ("Ip_fwd", "f_Ip_A", "ratio"),
                 ("Ep_fwd", "f_Ep_V", "shift"))  # fmt: skip
FIRST_CYCLE_NOTE = "first cycle, often anomalous (Shaw 1996)"


def cycle_pairs(E, pair: int | None = None) -> list[int | None]:
    """Forward segment of each cycle: `pair` (None = sweep_pair's) for the first, then
    every second segment while a reverse one follows it (each cycle has two turns)."""
    E = np.asarray(E, float)
    E = E[np.isfinite(E)]
    if E.size < 2:  # an empty curve is measure_waves' status
        return [pair]
    bounds = sweep_bounds(E, pair)
    if isinstance(bounds, str):
        return [pair]
    first = pair if pair is not None else (1 if bounds[4] == "1-2" else 2)
    n_seg = len(segment_bounds(E))
    return [pair, *range(first + 2, n_seg, 2)]


def measure_cycles(E, i, v: float, specs, ranges=None, Ru_ohm: float = 0.0,
                   smooth_V: float = 0.004, detail: bool = False,
                   pair: int | None = None) -> list[dict]:  # fmt: skip
    """measure_waves on every cycle: one row per cycle and wave, with `cycle` (1-based).

    Cycle 1 is measure_waves(pair=pair) unchanged; cycle c reads the pair 2(c − 1)
    segments later. Rows of a file with several cycles carry `cycle_note` on the first one
    (flagged, not dropped) and the changes of CYCLE_CHANGES from the previous and the first
    cycle of the same wave (cycle_changes).
    """
    pairs = cycle_pairs(E, pair)
    rows = []
    for c, p in enumerate(pairs, start=1):
        for m in measure_waves(E, i, v, specs, ranges, Ru_ohm, smooth_V, detail, p):
            m["cycle"] = c
            rows.append(m)
    cycle_changes(rows)
    return rows


def cycle_changes(rows: list[dict]) -> None:
    """Add to each row the change of CYCLE_CHANGES from the previous and the first cycle of
    its wave (NaN when either value is missing), and the first-cycle note."""
    if len({r.get("cycle", 1) for r in rows}) < 2:
        return
    by_wave: dict[int, dict[int, dict]] = {}
    for r in rows:
        by_wave.setdefault(int(r.get("wave", 1)), {})[int(r.get("cycle", 1))] = r
    for cycles in by_wave.values():
        first = cycles[min(cycles)]
        for c, r in cycles.items():
            if c == min(cycles):
                r["cycle_note"] = FIRST_CYCLE_NOTE
                continue
            prev = cycles.get(c - 1, {})
            for name, key, kind in CYCLE_CHANGES:
                x = r.get(key) if r.get(key[:2] + "status") == "ok" else None
                for tag, ref in (("prev", prev), ("first", first)):
                    y = ref.get(key) if ref.get(key[:2] + "status") == "ok" else None
                    if x is None or y is None:
                        val = math.nan
                    elif kind == "ratio":
                        val = x / y if y else math.nan
                    else:
                        val = x - y
                    suffix = "_V" if kind == "shift" else ""
                    r[f"{name}_vs_{tag}{suffix}"] = val


def cycle_retention(rows: list[dict], from_cycle: int = 2, key: str = "f_Q_C") -> dict:
    """Charge kept per cycle, r = exp(b) from a least-squares line of ln Q against the cycle
    number over cycles ≥ from_cycle, with its ±1σ, and the cycles used.

    Q is taken in its sweep's direction (anodic forward: Q; cathodic: −Q), never as |Q|: a
    charge of the wrong sign or zero gives NaN and says so. Needs three
    cycles with a measured peak; for a layer lost by first order at rate k under identical
    cycles, r = exp(−k·T_cycle). Default from cycle 2: the first is often anomalous.
    """
    pts = [(int(r["cycle"]), r[key], r.get(key[:2] + "Ip_A"))
           for r in rows
           if r.get("cycle", 1) >= from_cycle and r.get(key[:2] + "status") == "ok"
           and r.get(key) is not None and np.isfinite(r[key])]  # fmt: skip
    out = {"retention": math.nan, "retention_err": math.nan, "loss_per_cycle": math.nan,
           "n_cycles": len(pts), "from_cycle": from_cycle, "note": ""}  # fmt: skip
    if len(pts) < 3:
        out["note"] = f"fewer than 3 cycles with a peak from cycle {from_cycle}"
        return out
    x = np.array([p[0] for p in pts], float)
    # each sweep's direction from its peak current (anodic > 0)
    # status "ok" guarantees sign(I_p) = the sweep direction
    q = np.array([p[1] * math.copysign(1.0, p[2]) for p in pts])
    if (q <= 0).any():
        out["note"] = "a charge of the wrong sign or zero: no retention"
        return out
    fit = np.polyfit(x, np.log(q), 1, cov=len(pts) > 3)
    (b, _), cov = fit if len(pts) > 3 else (fit, None)
    r = math.exp(b)
    out.update(retention=r, loss_per_cycle=1 - r,
               retention_err=r * math.sqrt(cov[0, 0]) if len(pts) > 3 else math.nan)  # fmt: skip
    return out


# --- Trends against pH ------------------------------------------------------------------
PH_SLOPES = {"dEhalf_dpH_V": "E_half_V", "dEpf_dpH_V": "f_Ep_V", "dEpr_dpH_V": "r_Ep_V"}
PH_DECIMALS = 2  # pH values equal to two decimals are one pH


def ph_reference(m: float, n: int, T_K: float = 298.15) -> float:
    """Nernstian slope of E against pH for m H⁺ per n e⁻, V/pH: −(ln10·RT/F)·(m/n)."""
    return -math.log(10) * R * T_K / F * m / n


def ph_slopes(rows: list[dict]) -> dict[str, float]:
    """Slopes of E₁/₂, E_p fwd and E_p rev against pH (V/pH), and the points behind each.

    Rows need a finite `pH`; E₁/₂ needs both peaks measured, E_p its sweep's. NaN with
    fewer than 3 points or 2 distinct pH values, as the scan-rate trends.
    """
    out = {}
    for name, key in PH_SLOPES.items():
        need = ("f_status", "r_status") if key == "E_half_V" else (key[:2] + "status",)
        pts = [(r["pH"], r[key]) for r in rows
               if all(r.get(s) == "ok" for s in need) and r.get(key) is not None
               and r.get("pH") is not None and np.isfinite(r["pH"])
               and np.isfinite(r[key])]  # fmt: skip
        out[f"n_{name}"] = len(pts)
        x = np.array([p[0] for p in pts], float)
        if len(pts) < 3 or np.unique(np.round(x, PH_DECIMALS)).size < 2:
            out[name] = math.nan
            continue
        out[name] = float(np.polyfit(x, [p[1] for p in pts], 1)[0])
    return out
