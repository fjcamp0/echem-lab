"""
deltaep.py — standard rate constant from the peak separation ΔE_p of a CV.

Solution (Nicholson 1965, Matsuda & Ayabe 1955): ΔE_p·n is a function of one kinetic
parameter, ψ = γ^α·k⁰/(π·D_O·a)^½ with γ = (D_O/D_R)^½ and a = nFv/RT (Nicholson), which is
Matsuda and Ayabe's Λ = k⁰/(D_O^(1-α)·D_R^α·a)^½ divided by √π. Surface (Laviron 1979):
ΔE_p·n is a function of m = (RT/F)(k_s/nv). Read ΔE_p at several scan rates, invert the
function, and each scan rate gives k⁰ (cm/s) or k_s (s⁻¹).

The function is not taken from a printed table: it is a working curve computed here for
the α given and for the data's own window, so it holds for any α and switching potential.
Solution: the fixed-step integral equation of `integral_equation` (0.23 s for 28 ψ against
6.6 s on Soft Potato, ΔE_p within 0.006 mV of it and 0.003 mV of the native core at strict).
Layer: surface.simulate.
The printed tables (Nicholson Table I, Laviron Table 1) are the tests that validate
it (tests/test_deltaep.py): Nicholson's 13 pairs within 1.4 mV
(always slightly below, as two independent solvers found reading the paper), Laviron's
within 0.3 mV.

A ΔE_p near its reversible value carries no kinetic information (k⁰ only has a lower
bound), and ΔE_p is inflated by uncompensated resistance: measured curves can be corrected
point by point, E - i·R_u, before the peaks are read. That correction is approximate (the
drop also bends the effective sweep rate): measured on a simulated 300 Ω run it leaves
4.5 of 25.8 mV of widening.

Inputs:  α, n, T, D_O and D_R (solution), the window around E⁰′ (n·V), scan rates and ΔE_p;
         or measured E(t), i(t) arrays.
Outputs: working curves (log10 of ψ or 1/m against n·ΔE_p in V), per-scan-rate estimates
         with their status, and Matsuda–Ayabe's regime of each Λ.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from . import engine, integral_equation, series, surface
from .params import Electrode, Waveform
from .surface import SurfaceCouple, SurfaceModel

FARADAY = surface.FARADAY
GAS_CONSTANT = surface.GAS_CONSTANT
# Working-curve grids, log10 of ψ (solution) and of 1/m (surface): from far past the
# reversible limit down to totally irreversible peaks hundreds of mV apart.
PSI_LOG10 = np.linspace(-2.5, 2.0, 28)
INV_M_LOG10 = np.linspace(-1.5, 3.0, 28)
# ΔE_p is informative where it changes by at least this much per decade of ψ (or 1/m):
# then 1 mV of error on ΔE_p moves k⁰ by at most 10^(1/10) - 1 ≈ 26 %. Near the reversible
# limit the curve flattens and k⁰ only has a lower bound.
MIN_SLOPE_V_PER_DECADE = 0.010
# Matsuda & Ayabe's regime limits on Λ (Z. Elektrochem. 59, 1955, p. 500, §3): reversible
# for Λ ≥ 15, totally irreversible for Λ ≤ 10^(-2(1+α)). They were derived for the forward
# peak of a single sweep; applied to a CV by extension.
LAMBDA_REVERSIBLE = 15.0
LAMBDA_IRREVERSIBLE_EXP = -2.0

# Fixed simulation scales of the working curves: the curve is dimensionless, so only ψ or
# m matters; these values only make the runs well conditioned (the solution curve's own
# are integral_equation's).
_V_S = 1.0
_AREA_MM2 = 1.0
_GAMMA = 1.0e-10


def f_over(T_K: float = 298.15) -> float:
    """F/RT in V⁻¹."""
    return FARADAY / (GAS_CONSTANT * T_K)


# ---------------------------------------------------------------- working curves
T_REF_K = 298.15  # the curves are simulated at this temperature
# Windows are quantised to this (n·V at T_REF_K) to share cached curves: 1 mV moves ΔE_p by
# well under 0.1 mV even on a ±24 mV surface window (a 10 mV step biased k_s by 8 %).
WINDOW_STEP_V = 0.001


def to_reference(n_V: float, T_K: float) -> float:
    """An n·ΔE (V) at T_K as the same dimensionless nFΔE/RT at T_REF_K."""
    return float(n_V) * T_REF_K / T_K


def _window(
    n_start: float, n_vertex: float, T_K: float, n_vertex2: float | None = None
) -> tuple[float, float, float | None]:
    """Window at T_REF_K, rounded to WINDOW_STEP_V so close windows share one curve.

    n_vertex2: a three-segment scan's second vertex, or None. The working curve follows
    the measured path: a reverse peak beyond E_start is missed by a curve that stops there
    (ΔE_p 108 mV read as "beyond curve").
    """
    a, b = (
        round(to_reference(x, T_K) / WINDOW_STEP_V) * WINDOW_STEP_V for x in (n_start, n_vertex)
    )
    if not (math.isfinite(a) and math.isfinite(b)) or a == b:
        raise ValueError("the window around E_1/2 is empty")
    c = None
    if n_vertex2 is not None and math.isfinite(n_vertex2):
        c = round(to_reference(n_vertex2, T_K) / WINDOW_STEP_V) * WINDOW_STEP_V
        if (c - a) * (b - a) >= 0 or c == a:  # not beyond E_start: a two-segment scan
            c = None
    return a, b, c


@lru_cache(maxsize=32)
def solution_curve(
    alpha: float, n_start: float, n_vertex: float, n_vertex2: float | None = None
) -> pd.DataFrame:
    """n·ΔE_p (V) against log10 ψ for a Butler–Volmer E mechanism, D_O = D_R.

    n_start and n_vertex are n·(E - E_1/2) of the start and switching potentials, in V at
    T_REF_K (a reduction first has n_start > 0 > n_vertex); with D_O = D_R, E_1/2 = E⁰′.
    Computed by the integral equation (module docstring), read on the default CV grid.
    """
    # n = 1 in the runs: n·ΔE_p is the universal quantity
    return integral_equation.working_curve(alpha, n_start, n_vertex, n_vertex2, PSI_LOG10)


@lru_cache(maxsize=32)
def surface_curve(
    alpha: float, n_start: float, n_vertex: float, n_vertex2: float | None = None
) -> pd.DataFrame:
    """n·ΔE_p (V) against log10(1/m) for one Butler–Volmer couple on a Langmuir layer."""
    wave = Waveform(E_start=n_start, E_vertex=n_vertex, E_vertex2=n_vertex2, scan_rate_V_s=_V_S)
    area = engine.electrode_area_m2(Electrode(area_mm2=_AREA_MM2))
    rows = []
    for lim in INV_M_LOG10:
        ks = 10 ** (-lim) * f_over(T_REF_K) * _V_S  # m = (RT/F)(k_s/nv), n = 1
        model = SurfaceModel(
            couples=(SurfaceCouple(E0=0.0, ks_s=ks, alpha=alpha),), Gamma_mol_cm2=_GAMMA
        )
        sim = surface.simulate(model, area, wave)
        p = series.peaks(sim.time, sim.potential, sim.current, wave, "zero")
        rows.append({"log10_param": lim, "n_dEp_V": p["dEp_V"]})
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class Inversion:
    """log10 of ψ or 1/m read from n·ΔE_p, or a bound, with why."""

    log10_param: float
    status: str  # "ok", "lower bound", "beyond curve", "no ΔE_p"


def invert(curve: pd.DataFrame, n_dEp_V: float, increasing: bool) -> Inversion:
    """Read the curve backwards: the parameter whose n·ΔE_p is the measured one.

    increasing: n·ΔE_p grows with the parameter (surface, 1/m) or falls (solution, ψ).
    Only the informative part is used: the longest run of consecutive grid intervals, all
    finite, each changing by ≥ MIN_SLOPE_V_PER_DECADE (a missing point or a flat interval
    breaks the run, so interpolation never bridges either).
    """
    if not math.isfinite(n_dEp_V):
        return Inversion(math.nan, "no ΔE_p")
    c = curve.sort_values("log10_param")
    x, y = c["log10_param"].to_numpy(float), c["n_dEp_V"].to_numpy(float)
    sign = 1.0 if increasing else -1.0
    with np.errstate(invalid="ignore"):
        good = (
            np.isfinite(y[:-1])
            & np.isfinite(y[1:])
            & (sign * np.diff(y) / np.diff(x) >= MIN_SLOPE_V_PER_DECADE)
        )
    best, start = (0, -1), None  # (length, first interval) of the longest good run
    for k, g in enumerate([*good, False]):
        if g and start is None:
            start = k
        elif not g and start is not None:
            best = max(best, (k - start, start))
            start = None
    length, first = best
    if length < 2:  # two intervals at least, or there is no curve to speak of
        return Inversion(math.nan, "beyond curve")
    xs, ys = x[first : first + length + 1], y[first : first + length + 1]
    order = np.argsort(ys)
    if n_dEp_V < ys[order[0]]:
        # Too close to reversible: the parameter is at least the end of the informative part.
        return Inversion(float(xs[0] if increasing else xs[-1]), "lower bound")
    if n_dEp_V > ys[order[-1]]:
        return Inversion(math.nan, "beyond curve")
    # Monotone cubic through the run: linear interpolation on the 1/6-decade grid erred by
    # up to 2 % in the rate constant.
    from scipy.interpolate import PchipInterpolator

    return Inversion(float(PchipInterpolator(ys[order], xs[order])(n_dEp_V)), "ok")


# ---------------------------------------------------------------- estimates
def regime(Lambda: float, alpha: float) -> str:
    """Matsuda–Ayabe regime of a Λ."""
    if not math.isfinite(Lambda):
        return ""
    if Lambda >= LAMBDA_REVERSIBLE:
        return "reversible"
    if Lambda <= 10 ** (LAMBDA_IRREVERSIBLE_EXP * (1 + alpha)):
        return "totally irreversible"
    return "quasi-reversible"


def estimate_solution(
    rates,
    dEp_V,
    *,
    n: int,
    alpha: float,
    D_ox_cm2_s: float,
    D_red_cm2_s: float,
    n_start: float,
    n_vertex: float,
    T_K: float = 298.15,
    n_vertex2: float | None = None,
) -> pd.DataFrame:
    """k⁰ (cm/s) from ΔE_p at each scan rate; a lower bound where ΔE_p is near reversible.

    n_start, n_vertex: n·(E - E_1/2) (V, at T_K) of the start and switching potentials.
    With D_O ≠ D_R the equal-D curve holds around E_1/2 = E⁰′ - (RT/nF)·ln γ, not E⁰′
    (`window_from_E0` converts). ΔE_p and the window are scaled to T_REF_K, the
    temperature of the curve.
    """
    curve = solution_curve(round(alpha, 3), *_window(n_start, n_vertex, T_K, n_vertex2))
    gamma = math.sqrt(D_ox_cm2_s / D_red_cm2_s)
    rows = []
    for v, dep in zip(np.asarray(rates, float), np.asarray(dEp_V, float)):
        inv = invert(curve, to_reference(n * dep, T_K), increasing=False)
        a = n * f_over(T_K) * v
        psi = 10**inv.log10_param
        k0 = psi * math.sqrt(math.pi * D_ox_cm2_s * a) / gamma**alpha
        lam = math.sqrt(math.pi) * psi
        rows.append(
            {
                "scan rate (V/s)": v,
                "ΔE_p (V)": dep,
                "ψ": psi,
                "Λ": lam,
                "k⁰ (cm/s)": k0,
                "status": inv.status,
                "regime (Matsuda–Ayabe)": regime(lam, alpha) if inv.status == "ok" else "",
            }
        )
    return pd.DataFrame(rows)


def estimate_surface(
    rates,
    dEp_V,
    *,
    n: int,
    alpha: float,
    n_start: float,
    n_vertex: float,
    T_K: float = 298.15,
    n_vertex2: float | None = None,
) -> pd.DataFrame:
    """k_s (s⁻¹) from ΔE_p at each scan rate (Laviron 1979, m = (RT/F)(k_s/nv)).

    n_start, n_vertex: n·(E - E⁰′) (V, at T_K); scaled to T_REF_K with ΔE_p.
    """
    curve = surface_curve(round(alpha, 3), *_window(n_start, n_vertex, T_K, n_vertex2))
    rows = []
    for v, dep in zip(np.asarray(rates, float), np.asarray(dEp_V, float)):
        inv = invert(curve, to_reference(n * dep, T_K), increasing=True)
        m = 10 ** (-inv.log10_param)
        rows.append(
            {
                "scan rate (V/s)": v,
                "ΔE_p (V)": dep,
                "1/m": 1 / m,
                "k_s (s⁻¹)": m * n * f_over(T_K) * v,
                "status": inv.status,
            }
        )
    return pd.DataFrame(rows)


def window_from_E0(
    E_start: float,
    E_vertex: float,
    E0: float,
    n: int,
    D_ox_cm2_s: float,
    D_red_cm2_s: float,
    T_K: float = 298.15,
) -> tuple[float, float]:
    """n·(E - E_1/2) of a window given around E⁰′: E_1/2 = E⁰′ - (RT/nF)·ln γ."""
    shift = math.log(math.sqrt(D_ox_cm2_s / D_red_cm2_s)) / f_over(T_K)  # n·(E⁰′ - E_1/2)
    return n * (E_start - E0) + shift, n * (E_vertex - E0) + shift


def summary(table: pd.DataFrame, column: str) -> tuple[float, float, int]:
    """Geometric mean and factor spread of the 'ok' estimates, and how many there are."""
    vals = table.loc[table["status"] == "ok", column].to_numpy(float)
    vals = vals[np.isfinite(vals) & (vals > 0)]
    if vals.size == 0:
        return math.nan, math.nan, 0
    logs = np.log10(vals)
    spread = 10 ** float(np.std(logs, ddof=1)) if vals.size > 1 else math.nan
    return 10 ** float(np.mean(logs)), spread, int(vals.size)


# ---------------------------------------------------------------- measured curves
# A turn of the potential counts as the switch only once it has gone back this far from the
# running extreme: noise and staircase steps of a few mV do not reverse a sweep.
TURN_TOL_V = 0.005


def _turn(E: np.ndarray, k0: int, sign: float) -> int | None:
    """Index of the extreme where a sweep in direction `sign` from k0 first turns back."""
    best = k0
    for k in range(k0, E.size):
        if sign * (E[k] - E[best]) > 0:
            best = k
        elif sign * (E[best] - E[k]) > TURN_TOL_V:
            return best
    return None


def sweep_pair(E: np.ndarray) -> tuple[int, int, int, float] | str:
    """(start, switch, end, direction) of the two sweeps a CV's peaks are read on, or why not.

    Indices into the RECORDED potential E (finite values): the first sweep is E[start:switch
    + 1] in direction ±1 (anodic +1), the second E[switch:end + 1]. Turns are _turn's. Of
    the first cycle's legs, E_start → V1 → V2 (→ E_start), the pair read is (1, 2), except in
    a three-segment cycle (V2 past E_start by more than TURN_TOL_V) whose return leg V2 →
    E_start is longer, by more than TURN_TOL_V, than the leading leg E_start → V1: then
    (2, 3). That is the pair whose two sweeps share the longer stretch of potential, so a
    leading leg that runs away from the wave (0 → -0.3 → 0.8 → 0 V for a couple at 0.4 V)
    is skipped. The return leg is counted only up to E_start, so a multi-cycle file reads
    the same pair as its first cycle alone; the second sweep still runs to its next turn
    (or the end of the file). A string is returned when E has no first turn.
    """
    moved = np.flatnonzero(np.abs(E - E[0]) > TURN_TOL_V)
    if moved.size == 0:
        return "not a CV"
    sign = 1.0 if E[moved[0]] > E[0] else -1.0
    k1 = _turn(E, 0, sign)
    if k1 is None:
        return "not a CV (no switching point)"
    k2 = _turn(E, k1, -sign)
    if k2 is None:
        return 0, k1, E.size - 1, sign
    if -sign * (E[k2] - E[0]) > TURN_TOL_V:  # three segments: E_start between the vertices
        k3 = _turn(E, k2, sign)
        k3 = E.size - 1 if k3 is None else k3
        lead = abs(E[k1] - E[0])
        back = min(abs(E[k2] - E[0]), abs(E[k3] - E[k2]))  # return leg, up to E_start
        # 1 nV of slack: a difference of exactly TURN_TOL_V must not pass on round-off
        # (0.8 - 0.495 gives 0.30500000000000005).
        if back - lead > TURN_TOL_V + 1e-9:
            return k1, k2, k3, -sign
    return 0, k1, k2, sign


def segment_bounds(E: np.ndarray) -> list[tuple[int, int]]:
    """(first, last) index of every segment of a recorded scan, in recording order.

    The turns are _turn's, as in sweep_pair, so segment k here is leg k there (sweep_pair's
    (start, switch) is segment 1 or 2). Consecutive segments share their turning point:
    segment k is E[first:last + 1]. A partial first segment counts (0 → -0.3 → 0.8 → 0 V
    has three), and so does every later cycle of a multi-cycle file. A potential that never
    moves past TURN_TOL_V is one segment.
    """
    E = np.asarray(E, float)
    if E.size == 0:
        return []
    moved = np.flatnonzero(np.abs(E - E[0]) > TURN_TOL_V)
    if moved.size == 0:
        return [(0, E.size - 1)]
    sign = 1.0 if E[moved[0]] > E[0] else -1.0
    turns, k = [0], 0
    while (k := _turn(E, k, sign)) is not None:
        turns.append(k)
        sign = -sign
    turns.append(E.size - 1)
    return [(a, b) for a, b in zip(turns[:-1], turns[1:]) if b > a]


def segment_index(E: np.ndarray) -> np.ndarray:
    """Segment number (1, 2, ...) of every point; a turning point belongs to the segment it
    closes, so each point is in exactly one segment."""
    out = np.zeros(np.asarray(E).size, int)
    for k, (a, b) in enumerate(segment_bounds(E), start=1):
        out[a if k == 1 else a + 1 : b + 1] = k
    return out


# Samples of the first sweep's ramp, past TURN_TOL_V, whose line is run back to the start
# potential to find where the sweep began (a few steps: noise averages, curvature does not)
RAMP_FIT_SAMPLES = 20


def _sweep_start(lead: np.ndarray) -> int:
    """Index where the first sweep leaves a hold at the start: 0 without one.

    lead is the potential relative to the first sample, positive the sweep's way. A line
    through the ramp's first RAMP_FIT_SAMPLES past TURN_TOL_V, run back to lead = 0, lands
    on the hold's last sample; noise in the hold (0.5 mV against 5 mV) cannot move that the
    way the hold's own minimum would.
    """
    moved = np.flatnonzero(lead > TURN_TOL_V)
    if moved.size == 0:
        return 0
    m = int(moved[0])
    k = np.arange(m, min(m + RAMP_FIT_SAMPLES, lead.size))
    if k.size < 2:
        return 0
    slope, offset = np.polyfit(k, lead[k], 1)
    if not slope > 0:
        return 0
    return int(np.clip(np.rint(-offset / slope), 0, m))


def cycle_bounds(E: np.ndarray, e_start: float, e_vertex: float,
                 e_vertex2: float | None = None) -> tuple[list[tuple[int, int]], str]:  # fmt: skip
    """(first, last) index of every complete cycle of a recorded CV, and what was left out.

    The programme is the first cycle's (io.sweep_vertices): E_start → E_vertex → E_start, or
    E_start → E_vertex → E_vertex2 → E_start (three segments). Cycles are counted on
    segment_bounds' turns, so noise below TURN_TOL_V cannot add one. A two-segment cycle
    ends at its turn back at E_start; a three-segment one where its V2 → V1 leg next reaches
    E_start (the sample nearest it), or at the last sample when the file stops there.
    Consecutive cycles share that sample, as segments share their turns. A rest at the
    start (potential held at E_start) is not in cycle 1: it starts at the hold's last
    sample, where the sweep begins (_sweep_start). Counting stops at a cycle that does not end
    (a stopped scan) or does not turn within TURN_TOL_V of the first cycle's vertices (a
    changed programme); the note says which, "" when every sample is in a complete cycle.
    """
    E = np.asarray(E, float)
    segs = segment_bounds(E)
    n = len(segs)
    sign = 1.0 if e_vertex > e_start else -1.0
    turns = (e_vertex, e_start) if e_vertex2 is None else (e_vertex, e_vertex2)
    bounds: list[tuple[int, int]] = []
    first = _sweep_start(sign * (E[: segs[0][1] + 1] - E[0])) if n else 0
    start, c, note = first, 1, ""
    while True:
        f = 2 * c - 2  # 0-based segment of cycle c's leg to E_vertex; the next leg follows
        # a leg that is not the file's last must turn where the first cycle's did
        off = next(((k, e) for k, e in zip((f, f + 1), turns)
                    if k < n - 1 and abs(E[segs[k][1]] - e) > TURN_TOL_V), None)  # fmt: skip
        if off is not None:
            note = (f"cycle {c} turns at {E[segs[off[0]][1]]:.3f} V, not at the first "
                    f"cycle's {off[1]:.3f} V: it and later cycles left out")  # fmt: skip
            break
        end = None
        if e_vertex2 is None:
            if f + 1 < n and abs(E[segs[f + 1][1]] - e_start) <= TURN_TOL_V:
                end = segs[f + 1][1]
        elif f + 2 < n:  # the V2 → V1 leg: the cycle ends where it reaches E_start
            a, b = segs[f + 2]
            hit = np.flatnonzero(sign * (E[a : b + 1] - e_start) >= 0)
            if hit.size:
                end = a + int(hit[0])
                if abs(E[end - 1] - e_start) < abs(E[end] - e_start):
                    end -= 1  # the sample nearest E_start (hit[0] > 0: E[a] is V2)
            elif abs(E[b] - e_start) <= TURN_TOL_V:  # the file stops just short of it
                end = b
        if end is None:
            break
        bounds.append((start, end))
        start, c = end, c + 1
    if not note and np.ptp(E[start:]) > TURN_TOL_V:  # more than noise after the last cycle
        note = f"cycle {c} stops before it ends: left out"
    return bounds, note


def _merge_steps(E: np.ndarray, i: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One point per potential step: consecutive equal potentials (staircase) averaged."""
    edges = np.flatnonzero(np.diff(E) != 0) + 1
    starts = np.r_[0, edges]
    counts = np.diff(np.r_[starts, E.size])
    return E[starts], np.add.reduceat(i, starts) / counts


def measured_peaks(E, i, Ru_ohm: float = 0.0, smooth_V: float = 0.004) -> dict:
    """First-cycle peak potentials of a measured CV, read on the potential axis.

    The sweeps are found on the recorded potential (sweep_pair): a turn is an extreme the
    potential turns back from by more than TURN_TOL_V, so later cycles and noise cannot move
    them. The forward sweep is the first leg, or the second one when a three-segment scan's
    leading leg is the shorter (0 → -0.3 → 0.8 → 0 V reads 0.8 V and back); the reverse
    sweep is the leg after it. Within each sweep, staircase steps are merged, E - i·R_u is
    applied when R_u > 0, the current is smoothed over smooth_V of potential (Savitzky–Golay,
    quadratic) and the maximum read with series' prominence rule. Returns Ep_f_V, Ep_r_V,
    dEp_V, the window of the measured pair (E_start_V where its forward sweep starts,
    E_vertex_V, E_vertex2_V; recorded potentials), the legs it read (sweeps, "1-2" or
    "2-3") and a status.
    """
    from scipy.signal import savgol_filter

    E = np.asarray(E, float)
    i = np.asarray(i, float)
    ok = np.isfinite(E) & np.isfinite(i)
    E, i = E[ok], i[ok]
    out = {"Ep_f_V": math.nan, "Ep_r_V": math.nan, "dEp_V": math.nan, "status": "ok"}
    if E.size < 20:
        out["status"] = "too few points"
        return out
    pair = sweep_pair(E)
    if isinstance(pair, str):
        out["status"] = "not a CV (no switching point)"
        return out
    k_s, k_v, k_e, sign = pair
    # The working curve is simulated on this window: the measured pair's own start, so a
    # skipped leading leg does not enter it.
    out["E_start_V"], out["E_vertex_V"] = float(E[k_s]), float(E[k_v])
    out["sweeps"] = "1-2" if k_s == 0 else "2-3"
    # The reverse sweep's own end: past its start it is a three-segment scan's second vertex.
    beyond = -sign * (E[k_e] - E[k_s]) > TURN_TOL_V
    out["E_vertex2_V"] = float(E[k_e]) if beyond else math.nan

    def sweep_peak(a: int, b: int, direction: float):
        e, c = _merge_steps(E[a : b + 1], i[a : b + 1])
        if Ru_ohm > 0:
            e = e - c * Ru_ohm
        if e.size < 7:
            return None
        step = abs(e[-1] - e[0]) / (e.size - 1) or TURN_TOL_V
        win = max(5, int(round(smooth_V / step)) | 1)
        win = min(win, e.size if e.size % 2 else e.size - 1)
        return series._peak(e, direction * savgol_filter(c, win, 2))

    pf = sweep_peak(k_s, k_v, sign)
    if pf is None or not pf[1] > 0:
        out["status"] = "no forward peak"
        return out
    out["Ep_f_V"] = pf[0]
    pr = sweep_peak(k_v, k_e, -sign)
    if pr is None:
        out["status"] = "no reverse peak"
        return out
    out["Ep_r_V"] = pr[0]
    out["dEp_V"] = abs(pr[0] - pf[0])
    return out
