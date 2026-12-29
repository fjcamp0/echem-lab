"""
programme.py — the core's input and output of echem-lab 2.0: a programme of legs and the
observations read from it as linear functionals of the charges.

A technique compiles to (Programme, rows, x-axis). The programme is an ordered list of
legs (t0, t1, E at t0, dE/dt), contiguous in time from t = 0; E may jump between legs and
at t = 0 from the rest potential `E_start`, where the cell sits before the run (behind
R_u: at rest, `solution._at_rest`). `solution.simulate` integrates a programme leg by leg
(a `Waveform` is compiled to one by `from_waveform`, so 1.x callers are unchanged).

Observation rows, each a linear functional of the charges the core integrates
(`solution.ChargeReader`): q_F (every transfer and block), q_B (the block alone) and
q_C = C_dl·(E_eff − E_eff(0⁻)), E_eff(0⁻) = E_start.
"total" = q_F + q_C, "faradaic" = q_F.

- `Window(leg, start, end)`: mean current [q(end) − q(start)]/(end − start) inside one
  leg. A window that starts at its leg's start reads q(t0⁻), the previous leg's end (the
  rest state for the first leg), so it carries the charge a potential jump moves there
  (C_dl·ΔE at R_u = 0, a Dirac in current). `leg=None`: each end in the leg that contains
  it (a vertex in the leg that starts there), for ramps, where q is continuous
  (`ramp_windows`' bins).
- `Point(leg, t)`: the current sampled at t, the left limit inside its leg (so the end of
  a step is unambiguous). Read from the run's output at t, which the core assigns to that
  leg (`simulate(out_legs=...)`).
- `Charge(leg, t)`: chronocoulometry, q(t) − q(0⁻), the left limit inside its leg.
- `Difference(plus, minus)`: one row minus another, a pulse technique's current difference
  (DPV's δi, SWV's Δi; echemlab.pulse).

Compilers (core rows): `compile_waveform` reads a saved Waveform's `acquisition` block
(ramp by default, which is what every file without the block reads as) and calls
`compile_ramp` (CV/LSV, the interval-average bin rule as windows), `compile_staircase`
(CV/LSV as a staircase, averaged or sampled at γ with a window w), `compile_ca` (sampled CA)
and `compile_chronocoulometry`. Pulse techniques (NPV, DPV, SWV) compile in echemlab.pulse
(`from_waveform` builds their legs). `observe` evaluates rows on a run with charge=True; `run`
does both.

Inputs: Waveform or legs; a SimResult of `solution.simulate(charge=True)`.
Outputs: Programme, observation rows, their values (A for currents, C for charges).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import NamedTuple, Sequence

import numpy as np

from .params import Acquisition, Waveform

# A sweep bin narrower than this (V of sweep) is widened (surface's AVERAGE_MIN_BIN_V);
# the same value, so a ramp window is the interval-average bin to the bit.
from .surface import AVERAGE_MIN_BIN_V, _segments

QUANTITIES = ("total", "faradaic", "block")  # "block": q_B, a boundary block alone
JUMP_V = 1e-9  # a step of the applied E larger than this is a jump (V)
TIME_ULPS = 8  # round-off margin on leg times, in ulps of the larger time
# A window start is snapped to its leg's t0 within at most this (s), below the 1 ns that
# tells a window from the jump apart at any time (8 ulps reach 1.9 ns at 2^20 s)
SNAP_MAX_S = 0.5e-9


class Leg(NamedTuple):
    """One piece of a programme: E(t) = E0 + slope·(t − t0) on [t0, t1] (s, V, V/s)."""

    t0: float
    t1: float
    E0: float
    slope: float

    @property
    def E1(self) -> float:
        """Potential at the leg's end (V)."""
        return self.E0 + self.slope * (self.t1 - self.t0)

    def potential(self, t) -> np.ndarray:
        """E(t) on this leg (V), whatever t."""
        return self.E0 + self.slope * (np.asarray(t, float) - self.t0)


@dataclass(frozen=True)
class Programme:
    """Ordered legs from t = 0, contiguous in time, and the rest potential before t = 0."""

    legs: tuple[Leg, ...]
    E_start: float

    def __post_init__(self):
        object.__setattr__(self, "legs", tuple(Leg(*map(float, leg)) for leg in self.legs))
        object.__setattr__(self, "E_start", float(self.E_start))

    def validate(self) -> None:
        """Raise ValueError unless the legs start at 0, follow each other exactly and are
        finite with t1 > t0."""
        if not self.legs:
            raise ValueError("a programme needs at least one leg")
        if not math.isfinite(self.E_start):
            raise ValueError("E_start must be finite")
        if self.legs[0].t0 != 0.0:
            raise ValueError("the first leg must start at t = 0")
        for k, leg in enumerate(self.legs):
            if not all(math.isfinite(v) for v in leg):
                raise ValueError(f"leg {k}: every value must be finite")
            if not leg.t1 > leg.t0:
                raise ValueError(f"leg {k}: t1 must exceed t0")
            if k and leg.t0 != self.legs[k - 1].t1:
                raise ValueError(f"leg {k} must start where leg {k - 1} ends (t = "
                                 f"{self.legs[k - 1].t1!r} s), not at {leg.t0!r} s")  # fmt: skip

    @property
    def duration(self) -> float:
        """End of the last leg (s)."""
        return self.legs[-1].t1

    def ends(self) -> tuple[float, ...]:
        """Every potential a leg starts or ends at (V): the range the laws must reach."""
        return tuple(e for leg in self.legs for e in (leg.E0, leg.E1))

    def jumps(self) -> list[int]:
        """Legs whose start is a potential jump: from E_start at t = 0, from the previous
        leg's end after (more than 1 nV)."""
        prev = [self.E_start] + [leg.E1 for leg in self.legs[:-1]]
        return [k for k, (leg, e) in enumerate(zip(self.legs, prev)) if abs(leg.E0 - e) > JUMP_V]

    def leg_of(self, t) -> np.ndarray:
        """Leg index of each time: a vertex belongs to the leg that starts there, the end
        of the programme to the last leg (surface._segment_masks' convention)."""
        starts = np.array([leg.t0 for leg in self.legs])
        idx = np.searchsorted(starts, np.asarray(t, float), side="right") - 1
        return np.clip(idx, 0, len(self.legs) - 1)

    def potential(self, t, legs=None) -> np.ndarray:
        """E(t) (V), each time on its leg (`legs`, else `leg_of`)."""
        t = np.asarray(t, float)
        k = self.leg_of(t) if legs is None else np.asarray(legs, int)
        tab = np.array(self.legs)
        return tab[k, 2] + tab[k, 3] * (t - tab[k, 0])


def from_waveform(wave: Waveform) -> Programme:
    """A Waveform as legs: a CV/LSV's linear pieces (its steps when its acquisition is a
    staircase), CA one hold at E_step after the rest at E_start (the potential held before
    the step)."""
    wave.validate()
    if wave.is_pulse:
        from .pulse import pulse_programme  # pulse imports this module

        return pulse_programme(wave)[0]
    if wave.acquisition.mode == "staircase":
        return staircase(wave, wave.acquisition.step_V)
    if wave.technique == "CA":
        return Programme((Leg(0.0, wave.duration_s, wave.E_step, 0.0),), wave.E_start)
    return Programme(tuple(Leg(*s) for s in _segments(wave)), wave.E_start)


def as_programme(wave: Waveform | Programme) -> Programme:
    """The programme of a Waveform or a Programme, validated."""
    prog = wave if isinstance(wave, Programme) else from_waveform(wave)
    prog.validate()
    return prog


def staircase(wave: Waveform, step_V: float) -> Programme:
    """A CV or LSV as a staircase: one constant leg per step of `step_V`, Δt = ΔE/v,
    leg n held at E_ramp(t_n) = E at its end on the ramp, so the first
    step jumps from E_start to E_start ± ΔE. Each sweep must be a whole number of steps."""
    if wave.technique not in ("CV", "LSV"):
        raise ValueError("a staircase is built from a CV or LSV")
    if not (math.isfinite(step_V) and step_V > 0):
        raise ValueError("the step must be a finite potential > 0 V")
    wave.validate()
    dt = step_V / wave.scan_rate_V_s
    path = wave.cycle_path()  # as surface._segments: two or three sweeps per CV cycle
    cycles = wave.n_cycles if wave.technique == "CV" else 1
    legs, t0 = [], 0.0
    for _ in range(cycles):
        for a, b in zip(path, path[1:]):
            n = round(abs(b - a) / step_V)
            if n < 1 or abs(n * step_V - abs(b - a)) > 1e-9:
                raise ValueError(f"a sweep of {abs(b - a):g} V is not a whole number of "
                                 f"{step_V:g} V steps")  # fmt: skip
            sign = math.copysign(1.0, b - a)
            for j in range(1, n + 1):
                e = b if j == n else a + sign * j * step_V  # the vertex itself, exactly
                legs.append(Leg(t0, t0 + dt, e, 0.0))
                t0 = legs[-1].t1
    return Programme(tuple(legs), wave.E_start)


# ---------------------------------------------------------------------- rows
@dataclass(frozen=True)
class Window:
    """Mean current over [start, end] (s) in leg `leg` (None: by time, for ramps)."""

    leg: int | None
    start: float
    end: float


@dataclass(frozen=True)
class Point:
    """Current sampled at t (s), the left limit inside leg `leg`."""

    leg: int
    t: float


@dataclass(frozen=True)
class Charge:
    """Chronocoulometry: q(t) − q(0⁻) (C), the left limit inside leg `leg`."""

    leg: int
    t: float


@dataclass(frozen=True)
class Difference:
    """One row's value minus another's (a pulse technique's δi or Δi)."""

    plus: Window | Point
    minus: Window | Point


Row = Window | Point | Charge | Difference


def leaves(rows: Sequence[Row]) -> list[Row]:
    """The rows a run reads, a Difference's two sides in its place."""
    out: list[Row] = []
    for r in rows:
        out.extend((r.plus, r.minus) if isinstance(r, Difference) else (r,))
    return out


def ramp_windows(prog: Programme, t_out: np.ndarray) -> list[Window]:
    """The interval-average bin around each output time as a window
    (surface._interval_average): edges at the midpoints between distinct times, the first
    and last times closing the ends; a bin narrower than AVERAGE_MIN_BIN_V of sweep widened
    to it, centred, inside the programme. A repeated time gets the same window."""
    ts, back = np.unique(np.asarray(t_out, float), return_inverse=True)
    if ts.size < 2:
        raise ValueError("a ramp needs at least two distinct output times")
    v = max(abs(leg.slope) for leg in prog.legs)
    if v == 0:
        raise ValueError("a ramp needs a sweeping leg")
    mid = 0.5 * (ts[1:] + ts[:-1])
    lo = np.concatenate([ts[:1], mid])
    hi = np.concatenate([mid, ts[-1:]])
    end = prog.duration
    floor = min(AVERAGE_MIN_BIN_V / v, end)
    small = hi - lo < floor
    if small.any():
        lo[small] = np.clip(ts[small] - floor / 2, 0.0, end - floor)
        hi[small] = lo[small] + floor
    return [Window(None, float(lo[k]), float(hi[k])) for k in back.ravel()]


def staircase_rows(
    prog: Programme, mode: str = "averaged", gamma: float = 1.0, width_s: float = 0.0
) -> list[Row]:
    """One row per leg of a staircase: "averaged" = the whole step (a window from its
    start, so it carries the jump's charge); "sampled" = at t0 + γ·Δt, a point when
    `width_s` is 0, else the window of that width ending there."""
    if mode not in ("averaged", "sampled"):
        raise ValueError("mode must be 'averaged' or 'sampled'")
    if not 0.0 < gamma <= 1.0:
        raise ValueError("γ must lie in (0, 1]")
    rows: list[Row] = []
    for k, leg in enumerate(prog.legs):
        if mode == "averaged":
            rows.append(Window(k, leg.t0, leg.t1))
            continue
        t = leg.t1 if gamma == 1.0 else leg.t0 + gamma * (leg.t1 - leg.t0)
        if width_s <= 0:
            rows.append(Point(k, t))
            continue
        # t − t0 and t − w carry the round-off of the leg times (0.1 + 0.2 − 0.1 ≠ 0.2):
        # within a few ulps a window is the whole step before γ and starts at t0 itself, so
        # it carries the jump; 1 ns stays far outside that margin
        tol = min(time_ulps(t, leg.t0), SNAP_MAX_S)  # round-off of t − w: the scale of t
        if width_s > t - leg.t0 + tol:
            raise ValueError(f"the window ({width_s:g} s) is longer than the step before γ")
        start = t - width_s
        if abs(start - leg.t0) <= tol:
            start = leg.t0
        rows.append(Window(k, start, t))
    return rows


def time_ulps(*t: float) -> float:
    """The round-off margin (s) between leg times of the size of `t`: TIME_ULPS ulps of
    the largest (1.9 ns at 2^20 s ≈ 12 days; window starts cap it at SNAP_MAX_S)."""
    return TIME_ULPS * float(np.spacing(max(abs(float(x)) for x in t)))


def compile_ramp(wave: Waveform, t_out: np.ndarray) -> tuple[Programme, list[Row], np.ndarray]:
    """CV/LSV ramp: legs, the interval-average bin windows, x = E(t_out)."""
    if wave.technique == "CA":
        raise ValueError("a ramp is a CV or LSV")
    wave.require_ramp("compile_ramp")
    prog = from_waveform(wave)
    t = np.asarray(t_out, float)
    return prog, ramp_windows(prog, t), prog.potential(t)


def compile_staircase(
    wave: Waveform, step_V: float, mode: str = "averaged", gamma: float = 1.0,
    width_s: float = 0.0,
) -> tuple[Programme, list[Row], np.ndarray]:  # fmt: skip
    """CV/LSV as a staircase: legs, one row per step, x = the step potentials E_n."""
    prog = staircase(wave, step_V)
    return prog, staircase_rows(prog, mode, gamma, width_s), np.array([g.E0 for g in prog.legs])


def compile_waveform(
    wave: Waveform, t: np.ndarray | None = None, charge: bool = False
) -> tuple[Programme, list[Row], np.ndarray]:
    """A saved Waveform's programme, rows and x-axis, as its `acquisition` block says:
    a ramp → `compile_ramp` at the output times `t` (the interval-average bins, 1.x's rule); a
    staircase → `compile_staircase` with the block's ΔE, sampling, γ and window (one row
    per step; `t` is not used); a CA → `compile_ca` at `t`, or `compile_chronocoulometry`
    when `charge` or the waveform's `observation` is "charge"."""
    wave.validate()
    if wave.is_pulse:
        # one row per leg would read a pulse wrongly: its rows are echemlab.pulse's
        # (engine.run, surface.simulate and mixed.simulate compile them there)
        raise ValueError(PULSE_NOT_ROUTED.format(technique=wave.technique))
    if wave.technique == "CA":
        if t is None:
            raise ValueError("a CA is observed at given times t")
        if charge or wave.observation == "charge":
            return compile_chronocoulometry(wave, t)
        return compile_ca(wave, t)
    if charge:
        raise ValueError("chronocoulometry is compiled from a CA")
    acq = wave.acquisition
    if acq.mode == "staircase":
        ramp = replace(wave, acquisition=Acquisition())  # the ramp the steps follow
        return compile_staircase(ramp, acq.step_V, acq.sampling, acq.gamma, acq.window_s)
    if t is None:
        raise ValueError("a ramp is observed at given output times t")
    return compile_ramp(wave, t)


PULSE_NOT_ROUTED = (
    "{technique} is compiled by echemlab.pulse.compile_pulse (its sampled legs and "
    "differences), not by compile_waveform, which reads one row per leg"
)


def compile_ca(wave: Waveform, t: np.ndarray) -> tuple[Programme, list[Row], np.ndarray]:
    """Sampled CA: the hold leg, a point at each t (s, inside the hold), x = t."""
    prog, t = _ca(wave, t)
    return prog, [Point(0, float(tk)) for tk in t], t


def compile_chronocoulometry(
    wave: Waveform, t: np.ndarray
) -> tuple[Programme, list[Row], np.ndarray]:
    """Chronocoulometry: the hold leg, q(t_k) − q(0⁻) at each t, x = t."""
    prog, t = _ca(wave, t)
    return prog, [Charge(0, float(tk)) for tk in t], t


def _ca(wave: Waveform, t) -> tuple[Programme, np.ndarray]:
    """CA's programme and its checked times."""
    if wave.technique != "CA":
        raise ValueError("chronoamperometry and chronocoulometry are compiled from a CA")
    prog = from_waveform(wave)
    t = np.asarray(t, float)
    if t.ndim != 1 or np.any(t < 0) or np.any(t > prog.duration):
        raise ValueError(f"times must lie in [0, {prog.duration:g}] s")
    return prog, t


# ---------------------------------------------------------------------- evaluation
def sample_times(rows: Sequence[Row]) -> tuple[np.ndarray, np.ndarray] | None:
    """(times, legs) the run must output for the point rows, sorted; None without any.
    Two points at one instant cannot be told apart by the output grid: refused."""
    pts = sorted({(r.t, r.leg) for r in leaves(rows) if isinstance(r, Point)})
    if not pts:
        return None
    t = np.array([p[0] for p in pts])
    if np.any(np.diff(t) <= 0):
        raise ValueError("two point samples at one instant (in different legs)")
    return t, np.array([p[1] for p in pts], int)


def observe(sim, rows: Sequence[Row], quantity: str = "total") -> np.ndarray:
    """Value of each row on a run of `solution.simulate(charge=True)`: A for Window and
    Point, C for Charge; "total" includes the double layer, "faradaic" does not, "block"
    is the boundary block's own transfers (q_B; a layer beside a solution)."""
    if quantity not in QUANTITIES:
        raise ValueError(f"quantity must be one of {QUANTITIES}")
    reader = sim.charge_at
    if reader is None or not hasattr(reader, "charges"):
        raise ValueError("observations need a run with charge=True")
    index = {"faradaic": 0, "block": 1}
    if quantity == "total":
        pick, current = (lambda q: q[0] + q[2]), sim.current
    else:
        j = index[quantity]
        pick = lambda q: q[j]  # noqa: E731
        current = sim.current_faradaic if quantity == "faradaic" else sim.current_boundary
    if current is None:
        raise ValueError(f"the run has no {quantity} current (no boundary block)")

    def value(r) -> float:
        """One row's value (a Difference: its two sides')."""
        if isinstance(r, Difference):
            return value(r.plus) - value(r.minus)
        if isinstance(r, Window):
            if not r.end > r.start:
                raise ValueError("a window needs end > start")
            if r.leg is None:
                # a window from t = 0 (ramp_windows' first bin) reads q(0⁻), so it carries
                # the t = 0 projection's charge as the engine's interval average does
                q = reader.charges(np.array([r.start, r.end]), start=True)
            else:
                q = np.column_stack([reader.charges([r.start], r.leg, left=True)[:, 0],
                                     reader.charges([r.end], r.leg)[:, 0]])  # fmt: skip
            return (pick(q[:, 1]) - pick(q[:, 0])) / (r.end - r.start)
        if isinstance(r, Charge):
            return pick(reader.charges([r.t], r.leg)[:, 0])
        hit = np.flatnonzero((sim.time == r.t) & (sim.out_legs == r.leg))
        if hit.size != 1:
            raise ValueError(f"the run has no output at t = {r.t!r} s in leg {r.leg}")
        return current[hit[0]]

    out = np.empty(len(rows))
    for k, r in enumerate(rows):
        out[k] = value(r)
    return out


def run(spec, electrode, prog: Programme, rows: Sequence[Row], quantity: str = "total",
        **kwargs) -> tuple[np.ndarray, object]:  # fmt: skip
    """Simulate `prog` with charges (and the point rows' outputs) and observe `rows`;
    kwargs go to solution.simulate. Returns (values, SimResult)."""
    from . import solution  # solution imports this module

    samples = sample_times(rows)
    if samples is not None:
        kwargs["t_eval"], kwargs["out_legs"] = samples
    sim = solution.simulate(spec, electrode, prog, charge=True, **kwargs)
    return observe(sim, rows, quantity), sim


# ------------------------------------------------------------ a CPE on a programme
def cpe_knots(prog: Programme) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(t_j, ΔE_j, Δv_j) of a programme from rest at E_start: at each leg's start the jump
    of E (V) and the change of its slope (V/s), so E(t) = E_start + Σ_j [ΔE_j·H(t − t_j) +
    Δv_j·(t − t_j)₊]. A ramp has no jumps and these are background.cpe_knots' rates."""
    t_j = np.array([leg.t0 for leg in prog.legs])
    prev_e = np.array([prog.E_start] + [leg.E1 for leg in prog.legs[:-1]])
    prev_v = np.array([0.0] + [leg.slope for leg in prog.legs[:-1]])
    dE = np.array([leg.E0 for leg in prog.legs]) - prev_e
    dv = np.array([leg.slope for leg in prog.legs]) - prev_v
    return t_j, dE, dv


def cpe_charge(prog: Programme, t, alpha: float) -> np.ndarray:
    """Charge per unit Q (V s^(1−α)) a CPE passes from rest (t = 0⁻) to t, R_u = 0: the
    fractional integral of order 1 − α of E − E_start, Σ_j ΔE_j·τ^(1−α)/Γ(2 − α) +
    Δv_j·τ^(2−α)/Γ(3 − α), τ = t − t_j > 0. Continuous across a jump for α < 1 (a CPE
    takes no finite charge at once, unlike a capacitor); at α = 1 it is E − E_start."""
    from scipy.special import rgamma

    t = np.asarray(t, float)
    t_j, dE, dv = cpe_knots(prog)
    lag = t[..., None] - t_j
    pos = lag > 0
    tau = np.where(pos, lag, 1.0)  # 1.0 is a placeholder the mask zeroes
    terms = dE * tau ** (1.0 - alpha) * rgamma(2.0 - alpha)
    terms = terms + dv * tau ** (2.0 - alpha) * rgamma(3.0 - alpha)
    return np.where(pos, terms, 0.0).sum(axis=-1)


def cpe_current(prog: Programme, t, legs, alpha: float) -> np.ndarray:
    """Current per unit Q (V s^−α) of a CPE at t, R_u = 0, the left limit inside each
    time's leg (a Point's convention): Σ_j ΔE_j·τ^−α/Γ(1 − α) + Δv_j·τ^(1−α)/Γ(2 − α) over
    the knots of legs ≤ its own with τ = t − t_j > 0. A jump's own knot is left out at
    τ = 0, where the current is unbounded (τ^−α): a sample there reads 0, as the core's
    t = 0 sample and background.cpe_column's knot convention do."""
    from scipy.special import rgamma

    t = np.asarray(t, float)
    legs = np.asarray(legs, int)
    t_j, dE, dv = cpe_knots(prog)
    lag = t[..., None] - t_j
    pos = (lag > 0) & (np.arange(t_j.size) <= legs[..., None])
    tau = np.where(pos, lag, 1.0)
    terms = dE * tau ** (-alpha) * rgamma(1.0 - alpha) + dv * tau ** (1.0 - alpha) * rgamma(
        2.0 - alpha
    )
    return np.where(pos, terms, 0.0).sum(axis=-1)


def cpe_rows(prog: Programme, rows: Sequence[Row], alpha: float) -> np.ndarray:
    """Each row's value per unit Q of a CPE at R_u = 0 (0.5 ≤ α < 1), the closed form the
    "total" observation adds: a Window its charge difference over its width (the
    charge is continuous, so a window that starts at a jump needs no left limit), a Point
    the current inside its leg, a Charge q(t) − q(0⁻), a Difference its two sides'."""

    def value(r) -> float:
        """One row's value (a Difference: its two sides')."""
        if isinstance(r, Difference):
            return value(r.plus) - value(r.minus)
        if isinstance(r, Window):
            q = cpe_charge(prog, [r.start, r.end], alpha)
            return float((q[1] - q[0]) / (r.end - r.start))
        if isinstance(r, Charge):
            return float(cpe_charge(prog, [r.t], alpha)[0])
        return float(cpe_current(prog, [r.t], [r.leg], alpha)[0])

    return np.array([value(r) for r in rows], float)


def cpe_resolution(prog: Programme, rows: Sequence[Row]) -> float:
    """The shortest time (s) a CPE ladder must resolve on a programme: the shortest leg,
    each window's width, and each point's or charge's lag from its leg's start. A window
    counts with its width, not its lag from the jump: a branch with λ·lag ≫ 1 has relaxed
    by the window, but the early transient after each jump sets E_eff's history, which the
    faradaic part and the CPE's own memory read later (a lag rule saves branches and misses
    by 2e-5 of i_max on a blank, against 5e-7). Lags of 0 (a sample at a jump, read as 0)
    are left out."""
    times = [leg.t1 - leg.t0 for leg in prog.legs]
    for r in leaves(rows):
        if isinstance(r, Window):
            times.append(r.end - r.start)
        else:
            times.append(r.t - prog.legs[r.leg].t0)
    times = [x for x in times if x > 0]
    return float(min(times))
