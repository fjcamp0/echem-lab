"""
pulse.py — pulse techniques (NPV, DPV, SWV) as compilers to legs and observations on the
echem-lab 2.0 core.

A pulse technique is a programme of constant legs (programme.Leg, slope 0) and one
observation per datum, read from the charges the core integrates (programme.observe):

- S(leg), the sample of a leg: its current at the leg's end, the left limit inside the leg
  (`sampling` "sampled": programme.Point), or the mean over the last `window_s` seconds
  ("averaged": programme.Window, [q(t1) − q(t1 − w)]/w). A window as long as its leg
  starts at the leg's start and reads q there from the previous leg's end, so it carries
  the charge the jump moves (C_dl·ΔE at R_u = 0).
- NPV datum S(pulse); DPV δi = S(pulse) − S(base) (Bard eq. 8.4.7); SWV i_f = S(forward),
  i_r = S(reverse) and Δi = i_f − i_r (Bard §8.5.1, "a set of three voltammograms").
- x-axis: the pulse potential E_k (NPV), the base potential E_k (DPV; base + ΔE/2 is a
  display option), the tread E_k (SWV).

Signs are echem-lab's (IUPAC, anodic positive): Bard plots cathodic currents up, so a
reductive DPV or SWV reads a negative δi or Δi peak here.

Inputs:  a Waveform with technique NPV, DPV or SWV and its params.Pulse block; for `run`,
         a MechanismSpec, an Electrode and optionally a BoundaryBlock (a layer or film).
Outputs: the Programme, the observation rows and x (`compile_pulse`), and the data
         (`run`: PulseResult with the datum, i_f and i_r, x, sample times and the SimResult).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import programme as pg
from .params import Numerics, Waveform

SWV_COMPONENTS = ("forward", "reverse")


@dataclass(frozen=True)
class PulseLayout:
    """Which legs a pulse programme samples, per datum (leg indices into the programme)."""

    x: np.ndarray  # the datum's x-axis potential (V)
    plus: np.ndarray  # NPV: the pulse; DPV: the pulse; SWV: the forward half-cycle
    minus: np.ndarray | None  # DPV: the base; SWV: the reverse half-cycle; NPV: None


def pulse_programme(wave: Waveform) -> tuple[pg.Programme, PulseLayout]:
    """The legs of an NPV, DPV or SWV (params.Pulse's docstring) and its sampled legs."""
    wave.validate()
    p, tech, E1 = wave.pulse, wave.technique, float(wave.E_start)
    s = p.direction(E1)
    n = p.n_data(E1)
    k = np.arange(n)
    E = E1 + s * k * p.step_V
    rest = float(p.E_base) if tech == "NPV" else E1
    if tech == "SWV" and p.cyclic:  # CSWV: back down the treads to E_start
        E = np.concatenate([E, E[-2::-1]])
    pairs: list[tuple[float, float, float, float]] = []  # (E_a, t_a, E_b, t_b) per datum
    for j, e in enumerate(E):
        if tech == "NPV":
            pairs.append((rest, p.t_base_s, e, p.t_pulse_s))
        elif tech == "DPV":
            pairs.append((e, p.t_base_s, e + p.pulse_V, p.t_pulse_s))
        else:
            # the pulses follow the scan direction of their half of a cyclic scan
            sj = s if j < n else -s
            pairs.append((e + sj * p.amplitude_V, p.t_pulse_s,
                          e - sj * p.amplitude_V, p.t_pulse_s))  # fmt: skip
    legs, t = [], 0.0
    if p.t_quiet_s > 0:
        legs.append(pg.Leg(0.0, p.t_quiet_s, rest, 0.0))
        t = p.t_quiet_s
    first = []
    for Ea, ta, Eb, tb in pairs:
        first.append(len(legs))
        legs.append(pg.Leg(t, t + ta, Ea, 0.0))
        legs.append(pg.Leg(legs[-1].t1, legs[-1].t1 + tb, Eb, 0.0))
        t = legs[-1].t1  # each leg starts exactly where the last ends (Programme.validate)
    a = np.array(first, int)
    if tech == "NPV":
        layout = PulseLayout(E, a + 1, None)
    elif tech == "DPV":
        layout = PulseLayout(E, a + 1, a)
    else:
        layout = PulseLayout(E, a, a + 1)
    prog = pg.Programme(tuple(legs), rest)
    prog.validate()
    return prog, layout


def sample(prog: pg.Programme, leg: int, sampling: str, window_s: float) -> pg.Row:
    """S(leg): a point at the leg's end ("sampled"), or the window of `window_s` seconds
    ending there ("averaged"), started at t0 itself when it reaches it within round-off."""
    g = prog.legs[leg]
    if sampling == "sampled":
        return pg.Point(leg, g.t1)
    tol = min(pg.time_ulps(g.t1, g.t0), pg.SNAP_MAX_S)
    # Pulse.validate allows w up to the leg (1 + 1e-12): the same margin here, so a window
    # it accepts compiles
    if window_s > (g.t1 - g.t0) * (1 + 1e-12) + tol:
        raise ValueError(f"the window ({window_s:g} s) is longer than leg {leg}")
    start = g.t1 - window_s
    # below the round-off of t1, checked before the snap to t0, which would otherwise turn
    # a collapsed window on a leg shorter than the round-off into the whole leg
    if not start < g.t1:
        raise ValueError(f"the window ({window_s:g} s) is below the round-off of its leg's "
                         f"end time ({g.t1:g} s)")  # fmt: skip
    if start - g.t0 <= tol:
        start = g.t0
    return pg.Window(leg, start, g.t1)


def compile_pulse(
    wave: Waveform, part: str = "datum"
) -> tuple[pg.Programme, list[pg.Row], np.ndarray]:
    """(programme, rows, x) of a pulse technique: one row per datum. `part` "datum" (NPV
    i, DPV δi, SWV Δi), or for SWV "forward" (i_f) or "reverse" (i_r); for DPV "pulse" or
    "base", the two samples δi subtracts."""
    prog, lay = pulse_programme(wave)
    p = wave.pulse

    def rows_of(legs):
        """S(leg) of each leg."""
        return [sample(prog, int(k), p.sampling, p.window_s) for k in legs]

    plus = rows_of(lay.plus)
    names = {"SWV": ("forward", "reverse"), "DPV": ("pulse", "base")}.get(wave.technique, ())
    if part == "datum":
        if lay.minus is None:
            return prog, plus, lay.x
        rows = [pg.Difference(a, b) for a, b in zip(plus, rows_of(lay.minus))]
        return prog, rows, lay.x
    if part not in names:
        raise ValueError(f"{wave.technique} has no part {part!r}; choose datum"
                         + "".join(f", {n}" for n in names))  # fmt: skip
    return prog, plus if part == names[0] else rows_of(lay.minus), lay.x


def sample_time(row: pg.Row) -> float:
    """When a datum is complete (s): the later of its samples' ends."""
    if isinstance(row, pg.Difference):
        return max(sample_time(row.plus), sample_time(row.minus))
    return row.end if isinstance(row, pg.Window) else row.t


@dataclass
class PulseResult:
    """A pulse run: x (V), the datum (A; NPV i, DPV δi, SWV Δi), the two samples a
    difference subtracts (SWV i_f and i_r; DPV pulse and base; None for NPV), the time
    each is complete (s), the faradaic datum, and the core's SimResult."""

    x: np.ndarray
    datum: np.ndarray
    plus: np.ndarray
    minus: np.ndarray | None
    time: np.ndarray
    time_plus: np.ndarray
    time_minus: np.ndarray | None
    datum_faradaic: np.ndarray
    sim: object


def run(spec, electrode, wave: Waveform, Cdl_F: float = 0.0, numerics: Numerics = Numerics(),
        boundary=None, quantity: str = "total", **cell) -> PulseResult:  # fmt: skip
    """Simulate a pulse technique on the core and observe it (`quantity` as
    programme.observe: "total" includes the double layer's charge q_C). `cell`: an R_u law
    (`resistance`) and `R_p_ohm` for solution.simulate."""
    from dataclasses import replace

    # a phase-path block (a Frumkin layer past g = 2) runs too: its switch inside a
    # constant leg is time-driven, flagged by surface.simulate (phase_constant_legs)
    prog, rows, x = compile_pulse(wave)
    parts = pg.leaves(rows)
    native = replace(numerics, engine="native")
    values, sim = pg.run(spec, electrode, prog, parts, quantity, Cdl_F=Cdl_F,
                         numerics=native, boundary=boundary, **cell)  # fmt: skip
    if any(isinstance(r, pg.Difference) for r in rows):
        plus, minus = values[0::2], values[1::2]
        datum = plus - minus
        tp = np.array([sample_time(r.plus) for r in rows])
        tm = np.array([sample_time(r.minus) for r in rows])
    else:
        plus, minus, datum = values, None, values
        tp, tm = np.array([sample_time(r) for r in rows]), None
    # observed on its own whatever `quantity`: "block" is the layer's part only
    faradaic = datum if quantity == "faradaic" else pg.observe(sim, rows, "faradaic")
    times = np.array([sample_time(r) for r in rows])
    return PulseResult(x, datum, plus, minus, times, tp, tm, faradaic, sim)


def data_axis(wave: Waveform) -> tuple[np.ndarray, np.ndarray]:
    """(time, x) of each datum as engine.run returns them without t_eval: the time each
    datum is complete; for a stacked SWV residual i_f and i_r alternate, each at its own
    sample time (fit._prepare stamps a file's data so)."""
    _, rows, x = compile_pulse(wave)
    times, _, x = arrange(wave, rows, x, np.zeros(len(pg.leaves(rows))))
    return times, x


def datum_index(times: np.ndarray, t) -> np.ndarray:
    """The datum each time reads: the one whose sample time is nearest (a fit stamps each
    datum at its own sample time, fit._prepare)."""
    t = np.asarray(t, float)
    end = float(times[-1]) * (1 + 1e-9)
    if t.ndim != 1 or t.size == 0 or not np.all(np.isfinite(t)) or t.min() < 0 or t.max() > end:
        # a NaN, negative or late time read a plausible datum
        raise ValueError("t_eval must be 1-D, non-empty, finite and inside the programme")
    k = np.searchsorted(times, t)
    k = np.clip(k, 1, len(times) - 1)
    left = np.abs(t - times[k - 1]) <= np.abs(times[k] - t)
    return np.where(left, k - 1, k)


def arrange(wave: Waveform, rows: list[pg.Row], x: np.ndarray,
            leaf_values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:  # fmt: skip
    """(time, data, x) as engine.run returns a pulse run without t_eval, from the value of
    each leaf row (programme.leaves(rows) order: plus, minus, plus, ... for differences):
    the datum at the time it is complete, or for a stacked SWV residual i_f and i_r
    alternating, each at its own sample time (data_axis)."""
    v = np.asarray(leaf_values, float)
    if not any(isinstance(r, pg.Difference) for r in rows):
        return np.array([sample_time(r) for r in rows]), v, np.asarray(x, float)
    plus, minus = v[0::2], v[1::2]
    if wave.technique == "SWV" and wave.pulse.residual == "stacked":
        times = np.concatenate([[sample_time(r.plus) for r in rows],
                                [sample_time(r.minus) for r in rows]])  # fmt: skip
        order = np.argsort(times, kind="stable")
        return times[order], np.concatenate([plus, minus])[order], np.concatenate([x, x])[order]
    return np.array([sample_time(r) for r in rows]), plus - minus, np.asarray(x, float)
