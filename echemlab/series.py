"""
series.py — simulate one model over a range of one parameter and read its peaks (CV,
LSV, DPV, SWV) or its Cottrell line (CA).

The classic diagnostic series: CVs at several scan rates (or concentrations, k0, R_u,
pH...), then peak current against v½, v or c. Diffusing species give |i_p| ∝ v½
(Randles–Ševčík), a reversible surface layer |i_p| = n²F²vAΓ/4RT ∝ v, so the slope of
log|i_p| against log v (0.5 or 1) tells which one the data look like.

Keys name what is swept: "W.scan_rate" for every model; for the simple Chemistry its
field names ("P.c_ox_mM", "P.k0_cm_s"...); for a MechanismSpec "c.<species>",
"pH" and its fittable keys (mechanism.param_keys); for a SurfaceModel its fittable keys
(surface.param_keys) and "pH" with a square scheme. E⁰ keys are left out: in a fixed
window they only move the wave.

Peaks are read on the first cycle. The forward peak is measured from zero current. The
reverse peak of a species in solution sits on the decaying forward current, so its
height comes from Nicholson's empirical relation (Anal. Chem. 38 (1966) 1406, eq. 1,
https://doi.org/10.1021/ac60242a030),
ipa/ipc = (ipa)₀/ipc + 0.485·(isp)₀/ipc + 0.086, with (ipa)₀ the reverse peak read from
zero and (isp)₀ the current at the switching potential. It maps that zero-axis reading
onto the extended-forward-curve baseline of Nicholson and Shain's EC working curve
(reversible electron transfer followed by a chemical step), within 1 % for kτ = 0.05-1.25
with the switch at least 60/n mV past the peak (2 % at kτ > 1 with the switch at 60/n mV;
Nicholson, Anal. Chem. 38 (1966) 1406). The E mechanism is its kτ → 0 end, which the letter does not
state separately; elsewhere (radial diffusion, other chemistry, a closer switch) it is an
estimate.
On a surface model the baseline is zero and the reverse peak is read directly.

A CA series reads each transient as I against t^-½ (`ca_line`): least squares over every
point after the step. A planar Nernstian E step gives the Cottrell line through zero,
slope nFAc√(D/π) (c becomes (C_O* - θC_R*)/(1+ξθ) when the step stops short of the
plateau), so slopes grow as √D and as c. The 1D model has no disc rim; for a disc of
known radius the row also carries the line Shoup & Szabo's eq. (8) predicts over the same
times (`edge.py`), whose intercept (≈ πnFDca at short times) and bent tail are what a
real disc adds.

A DPV or SWV series reads each row with pulse_peaks: E_p, i_p and W½
of the first sweep and of a cyclic SWV's return, above a line between two auto windows.
Its keys are the pulse block's (W.pulse_V, W.amplitude_V, W.t_pulse_s, W.step_V) and,
on SWV, the frequency W.frequency_Hz = 1/(2t_p). The same reading on the run's faradaic
datum gives the faradaic peak, and the capacitive datum (total − faradaic) under it the
background a C_dl adds, so the signal over the background can be read (background_A,
signal_to_background). A frequency series on a surface layer gives the SWV
quasi-reversible maximum: Δi_p/f against log f peaks at f_max = k_s/κ_max (qr_maximum,
kappa_max: Lovrić 2010, Table II.3.3). An NPV is a wave, with no peak: refused.

No Soft Potato call here: `run` takes the simulate function (engine.run, surface.simulate
or the app's cached wrappers), so this module only varies inputs and reads curves.

Inputs:  a model, Electrode, Waveform (CV, LSV, CA, DPV or SWV), a key and its values.
Outputs: SeriesResult: one row per value (CV/LSV: peak currents A, potentials V, ratio;
         CA: slope A·s½ and intercept A of I against t^-½, the Cottrell slope and the
         deviation from it; DPV/SWV: PULSE_COLUMNS; and a status) and the curve of each
         value; line fits of |i_p| or |slope| against a transform of x.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from . import edge
from .mechanism import MechanismSpec
from .params import Chemistry, Electrode, Waveform
from .surface import SurfaceModel

SCAN_RATE = "W.scan_rate"
# Switching potential E_λ (CV only): where the sweep reverses. Nicholson 1965 found it moves
# the reverse wave only slightly once n·|E_λ - E_1/2| > 90 mV; a series over it shows how
# ΔE_p and ipa/ipc depend on it (Nicholson, Anal. Chem. 37 (1965) 1351–1355).
SWITCH = "W.E_vertex"
PH = "pH"
STEP = "W.E_step"  # CA only: the step potential (a sampled-current voltammogram)
# The pulse block's keys (params.Pulse, Bard 2022 §§8.4-8.5's notation). The
# Waveform models the pulse width t_p; the SWV frequency f = 1/(2t_p) (Bard's) is offered
# beside it as its own key, since the SWV diagnostics are read against f.
PULSE_V = "W.pulse_V"  # DPV: the pulse height ΔE, signed (with the scan)
AMPLITUDE = "W.amplitude_V"  # SWV: ΔE_p (Lovrić's E_sw), half the peak-to-peak
T_PULSE = "W.t_pulse_s"  # DPV: the pulse width; SWV: the half-period t_p
FREQUENCY = "W.frequency_Hz"  # SWV only: f = 1/(2t_p)
STEP_V = "W.step_V"  # DPV and SWV: the staircase step ΔE_s
PULSE_TECHNIQUES = ("DPV", "SWV")  # NPV is a wave, not a peak: no series reads it
_PULSE_FIELDS = {PULSE_V: "pulse_V", AMPLITUDE: "amplitude_V", T_PULSE: "t_pulse_s",
                 STEP_V: "step_V"}  # fmt: skip
_PULSE_KEYS = {"DPV": [PULSE_V, T_PULSE, STEP_V],
               "SWV": [FREQUENCY, AMPLITUDE, T_PULSE, STEP_V]}  # fmt: skip
FARADAY = 96485.33212  # C mol⁻¹
MAX_POINTS = 30  # a series runs in the foreground; 30 CVs behind R_u already take minutes
# A peak must stand above both ends of its sweep by this fraction of itself, or the wave
# is a plateau (steady state at a microelectrode) or cut by the window: no peak, not a
# misread end point.
PEAK_PROMINENCE = 0.01
# Nicholson 1966, eq. 1: weights of the switching current and the offset.
NICHOLSON_ISP = 0.485
NICHOLSON_OFFSET = 0.086

_CHEM_KEYS = {
    "P.c_ox_mM": "c_ox_mM",
    "P.c_red_mM": "c_red_mM",
    "P.D_ox_cm2_s": "D_ox_cm2_s",
    "P.D_red_cm2_s": "D_red_cm2_s",
    "P.k0_cm_s": "k0_cm_s",
    "P.alpha": "alpha",
    "P.lambda_eV": "lambda_eV",
    "P.k_chem_s": "k_chem_s",
    "P.Ru_ohm": "Ru_ohm",
}
# Keys whose values cannot be ≤ 0; the rest (pH, α only in (0, 1), R_u ≥ 0, a bulk
# concentration ≥ 0) are checked by the model's own validate().
_POSITIVE = {"W.scan_rate", "P.D_ox_cm2_s", "P.D_red_cm2_s", "P.k0_cm_s", "P.lambda_eV",
             "S.Gamma", "S.tau_film", "S.tau_ratio", AMPLITUDE, T_PULSE, FREQUENCY,
             STEP_V}  # fmt: skip
_POSITIVE_ATTRS = {"k0", "ks"}  # ETj.k0 (solution), ETj.ks and SQ.ks (surface)


def must_be_positive(key: str) -> bool:
    """True when the key's values must be > 0 (by exact name, not substring)."""
    if key in _POSITIVE or key.startswith("D."):  # D.<species> and D.all
        return True
    step, _, attr = key.partition(".")
    return step not in ("c", "P", "S", "W", "D") and attr in _POSITIVE_ATTRS


Model = Chemistry | MechanismSpec | SurfaceModel


def variable_keys(model: Model, technique: str = "CV", equilibrium: str = "lumped") -> list[str]:
    """Keys that can be swept for this model, scan rate first (E_λ only on a CV, see run).

    On a CA step the waveform key is the step potential, and R_u is left out: the engines
    build R_u for CV and LSV only. `equilibrium` (Numerics.equilibrium) reaches a
    MechanismSpec's param_keys: on the rows nothing is merged, so no merge locks a key.
    A DPV or SWV offers its pulse keys (_PULSE_KEYS) in place of the ramp's, and
    the model's keys, R_u included (pulses run behind R_u); NPV offers none.
    """
    if technique in PULSE_TECHNIQUES:
        return _PULSE_KEYS[technique] + variable_keys(model, equilibrium=equilibrium)[2:]
    if technique == "NPV":
        return []
    if technique == "CA":
        keys = variable_keys(model, equilibrium=equilibrium)[2:]
        return [STEP] + [k for k in keys if not k.endswith("Ru_ohm")]
    keys = [SCAN_RATE, SWITCH]
    if isinstance(model, Chemistry):
        keys += ["P.c_ox_mM", "P.c_red_mM", "P.D_ox_cm2_s", "P.D_red_cm2_s"]
        if model.kinetics == "butler_volmer":
            keys += ["P.k0_cm_s", "P.alpha"]
        if model.kinetics == "marcus":
            keys += ["P.k0_cm_s", "P.lambda_eV"]
        if model.mechanism != "E":
            keys.append("P.k_chem_s")
        return keys + ["P.Ru_ohm"]
    if isinstance(model, MechanismSpec):
        keys += [f"c.{s.name}" for s in model.species]
        if model.pH_dependent:
            keys.append(PH)
    elif model.square is not None:
        keys.append(PH)
    own = model.param_keys(equilibrium) if isinstance(model, MechanismSpec) else model.param_keys()
    keys += [k for k in own if not k.endswith(".E0") and k != "S.Ru_ohm"]
    return keys + ["S.Ru_ohm"]


def get(model: Model, wave: Waveform, key: str) -> float:
    """Current value of a series key."""
    if key == SCAN_RATE:
        return wave.scan_rate_V_s
    if key == SWITCH:
        return wave.E_vertex
    if key == STEP:
        return wave.E_step
    if key in _PULSE_FIELDS:
        return getattr(wave.pulse, _PULSE_FIELDS[key])
    if key == FREQUENCY:
        return 1.0 / (2.0 * wave.pulse.t_pulse_s)
    if isinstance(model, Chemistry):
        return getattr(model, _CHEM_KEYS[key])
    if key == PH:
        return model.square.pH if isinstance(model, SurfaceModel) else model.pH
    if key.startswith("c."):
        return next(s.c_mM for s in model.species if s.name == key[2:])
    return model.get(key)


def apply(model: Model, wave: Waveform, key: str, value: float) -> tuple[Model, Waveform]:
    """Model and waveform with one key set to value."""
    value = float(value)
    if key == SCAN_RATE:
        return model, replace(wave, scan_rate_V_s=value)
    if key == SWITCH:
        return model, replace(wave, E_vertex=value)
    if key == STEP:
        return model, replace(wave, E_step=value)
    if key in _PULSE_FIELDS or key == FREQUENCY:
        if wave.pulse is None:
            raise ValueError(f"'{key}' is a pulse parameter: DPV or SWV")
        if key == FREQUENCY:  # f = 1/(2t_p)
            if not (math.isfinite(value) and value > 0):
                raise ValueError("the SWV frequency must be finite and > 0 Hz")
            field_, value = "t_pulse_s", 1.0 / (2.0 * value)
        else:
            field_ = _PULSE_FIELDS[key]
        return model, replace(wave, pulse=replace(wave.pulse, **{field_: value}))
    if isinstance(model, Chemistry):
        return replace(model, **{_CHEM_KEYS[key]: value}), wave
    if key == PH:
        if isinstance(model, SurfaceModel):
            return model.at_pH(value), wave
        if isinstance(model, MechanismSpec):  # a resolved copy: its original at this pH
            return replace(model.unresolved, pH=value), wave
        return replace(model, pH=value), wave
    if key.startswith("c."):
        name = key[2:]
        if isinstance(model, MechanismSpec):
            return model.with_bulk(name, value), wave
        species = tuple(replace(s, c_mM=value) if s.name == name else s for s in model.species)
        return replace(model, species=species), wave
    return model.with_value(key, value), wave


def ph_range_warnings(model: Model, key: str, vals) -> list[str]:
    """A pH series of a builder mechanism: its pKa-range warnings
    (MechanismSpec.pH_range_warnings) at each pH of the series, each said once; [] for any
    other series or model (their pH is the mechanism's own, which the builder checks)."""
    if key != PH or not isinstance(model, MechanismSpec):
        return []
    out: list[str] = []
    for v in vals:
        out += [w for w in model.pH_range_warnings(float(v)) if w not in out]
    return out


def values(start: float, stop: float, n: int, log: bool, key: str = "") -> np.ndarray:
    """n values from start to stop, evenly spaced on a linear or logarithmic axis."""
    if not 2 <= n <= MAX_POINTS:
        raise ValueError(f"a series needs 2 to {MAX_POINTS} values")
    if not (math.isfinite(start) and math.isfinite(stop)) or start == stop:
        raise ValueError("start and stop must be finite and different")
    if log:
        if start <= 0 or stop <= 0:
            raise ValueError("a logarithmic range needs positive start and stop")
        return np.geomspace(start, stop, n)
    out = np.linspace(start, stop, n)
    if must_be_positive(key) and np.any(out <= 0):
        raise ValueError("this parameter must stay positive")
    return out


def parse_values(text: str, key: str = "") -> np.ndarray:
    """Values typed as a list ('0.01, 0.1; 1'), in the order given."""
    parts = [p for p in text.replace(";", ",").replace("\n", ",").split(",") if p.strip()]
    try:
        out = np.array([float(p) for p in parts])
    except ValueError as exc:
        raise ValueError(f"not a number in the list: {exc}") from None
    if not 2 <= out.size <= MAX_POINTS:
        raise ValueError(f"a series needs 2 to {MAX_POINTS} values")
    if not np.all(np.isfinite(out)):
        raise ValueError("every value must be finite")
    if len(set(out.tolist())) != out.size:
        raise ValueError("values repeat")
    if must_be_positive(key) and np.any(out <= 0):
        raise ValueError("this parameter must stay positive")
    return out


# ------------------------------------------------------------------------ peaks
def _vertex(E: np.ndarray, y: np.ndarray, k: int) -> tuple[float, float]:
    """Peak potential and height from the parabola through points k-1, k, k+1.

    Runs give ~2 mV between points; the vertex recovers E_p well below that. The grid
    point is kept when the three points do not bracket a maximum.
    """
    if k == 0 or k == len(y) - 1:
        return float(E[k]), float(y[k])
    e, v = E[k - 1 : k + 2] - E[k], y[k - 1 : k + 2]  # centred on the grid peak
    if e[0] == e[1] or e[1] == e[2] or e[0] == e[2]:  # repeated potentials: no parabola
        return float(E[k]), float(y[k])
    a, b, c = np.polyfit(e, v, 2)
    if a >= 0:
        return float(E[k]), float(y[k])
    s = -b / (2 * a)
    if not min(e[0], e[2]) <= s <= max(e[0], e[2]):
        return float(E[k]), float(y[k])
    return float(E[k] + s), float(c + b * s + a * s * s)


def _peak(E: np.ndarray, y: np.ndarray) -> tuple[float, float] | None:
    """(E_p, y_p) of the largest y if it stands above both ends by PEAK_PROMINENCE.

    The scale is the segment's own largest |y|, so another segment or a later cycle
    cannot hide or reveal this peak.
    """
    if y.size < 3:
        return None
    k = int(np.argmax(y))
    margin = PEAK_PROMINENCE * float(np.max(np.abs(y)))
    if y[k] - y[0] < margin or y[k] - y[-1] < margin:
        return None
    return _vertex(E, y, k)


def peaks(time: np.ndarray, E: np.ndarray, i: np.ndarray, wave: Waveform, baseline: str) -> dict:
    """Peak descriptors of the first cycle; baseline 'nicholson' (solution) or 'zero'.

    Currents are signed (IUPAC, anodic > 0). ip_r_A is the reverse peak above its
    baseline, with the sign of the reverse current. Missing peaks are NaN and `status`
    says why. A DPV or SWV reads its pulse peak instead (pulse_peak_row).
    """
    if wave.is_pulse:  # a pulse's E_vertex and scan rate are unused
        return pulse_peak_row(E, i, wave)
    t_sw = abs(wave.E_vertex - wave.E_start) / wave.scan_rate_V_s
    sign = 1.0 if wave.E_vertex > wave.E_start else -1.0  # +1: anodic forward sweep
    fwd = time <= t_sw * (1 + 1e-9)
    out = dict(
        ip_f_A=math.nan,
        Ep_f_V=math.nan,
        ip_r_A=math.nan,
        Ep_r_V=math.nan,
        dEp_V=math.nan,
        ratio=math.nan,
        i_switch_A=float(np.interp(t_sw, time, i)),
        status="ok",
    )
    yf = sign * i[fwd]
    pf = _peak(E[fwd], yf)
    if pf is None:
        out["status"] = "no forward peak (plateau or window cut)"
        return out
    if not pf[1] > 0:  # a maximum of current flowing against the sweep is no wave
        out["status"] = "no forward peak in the sweep direction"
        return out
    out["Ep_f_V"], out["ip_f_A"] = pf[0], sign * pf[1]
    if wave.technique != "CV":
        return out
    # The reverse leg runs from the first vertex to the next point of the path: back to
    # E_start, or on to the second vertex of a three-segment scan.
    path = wave.cycle_path()
    t_rev = t_sw + abs(path[2] - path[1]) / wave.scan_rate_V_s
    rev = (time >= t_sw * (1 - 1e-9)) & (time <= t_rev * (1 + 1e-9))
    yr = -sign * i[rev]  # reverse-direction current, > 0 when opposite to the forward one
    pr = _peak(E[rev], yr)
    # On a layer the baseline is zero, so the peak must be reverse current; in solution
    # it may still sit on the forward side of zero (Nicholson's baseline handles that).
    if pr is None or (baseline == "zero" and not pr[1] > 0):
        out["status"] = "no reverse peak"
        return out
    ipf = pf[1]
    if baseline == "nicholson":
        isp = sign * out["i_switch_A"]
        ratio = pr[1] / ipf + NICHOLSON_ISP * isp / ipf + NICHOLSON_OFFSET
    else:
        ratio = pr[1] / ipf
    out.update(
        Ep_r_V=pr[0],
        ip_r_A=-sign * ratio * ipf,
        dEp_V=abs(pr[0] - pf[0]),
        ratio=ratio,
    )
    return out


# A DPV or SWV row (pulse_peaks.measure): the first sweep's peak and, for a
# cyclic SWV, the return sweep's; `baseline` the line pulse_peaks draws between windows
PULSE_PEAK_COLUMNS = ["value", "Ep_V", "ip_A", "W_half_V", "Ep_return_V", "ip_return_A",
                      "W_half_return_V"]  # fmt: skip


def pulse_peak_row(E: np.ndarray, i: np.ndarray, wave: Waveform) -> dict:
    """PULSE_PEAK_COLUMNS (but `value`) of a DPV or SWV run as engine.run reports it (a
    stacked SWV is rebuilt to Δi), read by pulse_peaks with its default baseline; NaN
    where a sweep has no peak, and `status` (with any warning) says why."""
    from . import pulse_peaks  # pulse_peaks imports peaks only; lazily, as series is light

    x, d = pulse_peaks.datum_of(E, i, wave)
    rows = pulse_peaks.measure_wave(x, d, wave)
    out = {k: math.nan for k in PULSE_PEAK_COLUMNS[1:]}
    notes = []
    for r, suffix in zip(rows, ("", "_return")):
        for k in ("Ep_V", "ip_A", "W_half_V"):
            out[k.replace("_V", f"{suffix}_V").replace("_A", f"{suffix}_A")] = r.get(k, math.nan)
        if r["status"] != "ok":
            notes.append(f"{r['sweep']} sweep: {r['status']}")
        if r.get("warning"):
            notes.append(f"{r['sweep']} sweep: {r['warning']}")
    out["status"] = "ok" if all(r["status"] == "ok" for r in rows) else "no peak"
    if notes:
        out["status"] += "; " + "; ".join(notes)
    return out


# A pulse series row adds, per sweep, the peak of the faradaic datum alone and the
# capacitive datum (total − faradaic) under it, so a C_dl's background can be weighed
PULSE_FARADAIC_COLUMNS = ["ip_faradaic_A", "Ep_faradaic_V", "background_A",
                          "signal_to_background"]  # fmt: skip
PULSE_COLUMNS = PULSE_PEAK_COLUMNS + PULSE_FARADAIC_COLUMNS + [
    "ip_faradaic_return_A", "Ep_faradaic_return_V", "background_return_A",
    "signal_to_background_return"]  # fmt: skip
PULSE_READING = (
    "pulse_peaks.measure_wave with its default baseline (a line between two auto windows, "
    "two_sided), on the first sweep and a cyclic SWV's return; the datum as run (δi, Δi; a "
    "stacked SWV rebuilt to Δi). ip_faradaic_A, Ep_faradaic_V: the same reading on the "
    "faradaic datum; background_A: the capacitive datum (total − faradaic) at the faradaic "
    "E_p; signal_to_background = |ip_faradaic_A| / |background_A|, none without a "
    "capacitive datum"
)
# A capacitive datum this small against the run's largest |datum| is round-off: none
BACKGROUND_FLOOR = 1e-12


def _suffixed(col: str, suffix: str) -> str:
    """A PULSE_FARADAIC_COLUMNS name for one sweep ("" or "_return")."""
    if not suffix:
        return col
    return col[:-2] + suffix + col[-2:] if col.endswith(("_A", "_V")) else col + suffix


def pulse_row(sim, E: np.ndarray, i: np.ndarray, wave: Waveform) -> dict:
    """PULSE_COLUMNS (but `value`) of a DPV or SWV run: pulse_peak_row on the datum, and
    on `sim.current_faradaic` (the faradaic datum, engine._run_pulse) the faradaic peak,
    the capacitive datum under it and their ratio. Without a faradaic datum, or
    one of another shape, those columns are NaN; with no capacitive part (C_dl = 0, or a
    point sampled at R_u = 0, where the jump's charge has passed) background_A is 0 and
    the ratio NaN."""
    from . import pulse_peaks

    out = pulse_peak_row(E, i, wave)
    for c in PULSE_FARADAIC_COLUMNS + PULSE_COLUMNS[-4:]:
        out[c] = math.nan
    far = getattr(sim, "current_faradaic", None)
    far = None if far is None else np.asarray(far, float)
    if far is None or far.shape != i.shape or not np.all(np.isfinite(far)):
        return out
    fr = pulse_peak_row(E, far, wave)
    x, d = pulse_peaks.datum_of(E, i, wave)
    cap = d - pulse_peaks.datum_of(E, far, wave)[1]
    floor = BACKGROUND_FLOOR * float(np.max(np.abs(d))) if d.size else 0.0
    for sw, suffix in zip(pulse_peaks.split(x, cap), ("", "_return")):
        ip, ep = fr[f"ip{suffix}_A"], fr[f"Ep{suffix}_V"]
        out[_suffixed("ip_faradaic_A", suffix)] = ip
        out[_suffixed("Ep_faradaic_V", suffix)] = ep
        if not math.isfinite(ep):
            continue
        o = np.argsort(sw.x, kind="stable")
        bg = float(np.interp(ep, sw.x[o], sw.y[o]))
        bg = 0.0 if abs(bg) <= floor else bg
        out[_suffixed("background_A", suffix)] = bg
        if bg != 0.0:
            out[_suffixed("signal_to_background", suffix)] = abs(ip) / abs(bg)
    if fr["status"] != "ok" and out["status"].startswith("ok"):
        out["status"] += "; faradaic datum: " + fr["status"]
    return out


# ------------------------------------------------------------------------ CA
PEAK_COLUMNS = ["value", "ip_f_A", "Ep_f_V", "ip_r_A", "Ep_r_V", "dEp_V", "ratio",
                "i_switch_A"]  # fmt: skip
CA_COLUMNS = ["value", "slope_A_s05", "intercept_A", "r2", "i_end_A", "cottrell_slope_A_s05",
              "deviation", "disc_slope_A_s05", "disc_intercept_A"]  # fmt: skip
CA_WINDOW = "every point after the step (t > 0)"


def cottrell_slope(model: Model, electrode: Electrode, wave: Waveform) -> float | None:
    """Closed-form slope of I against t^-½ (A·s½, IUPAC sign), or None where none applies.

    Planar Nernstian E only, without R_u (no kinetics, no chemical step; a solution CA runs
    behind the model's R_u, which delays and lowers the current: no closed form there).
    For a step to E with θ = exp(nF(E - E⁰′)/RT) and ξ = √(D_O/D_R), Bard, Faulkner and White,
    Electrochemical Methods, 3rd ed. (2022), eq. 6.2.8, give i = nFA√(D_O/πt)·C_O*/(1 + ξθ)
    with only O in the bulk (ch. 6, §6.2–6.2.4, pp. 275–279); the same derivation with R also
    present replaces C_O* by C_O* - θC_R* (echem-lab derivation). Far past
    E⁰′ this is Cottrell (Cottrell 1903, eq. 15, p. 398; Bard's eq. 6.1.12, p. 263, whose
    ref. 1 gives 1902), nFAc√(D/π), for whichever form is in the bulk.
    """
    if not (
        wave.technique == "CA"
        and isinstance(model, Chemistry)
        and model.mechanism == "E"
        and model.kinetics == "nernst"
        and electrode.geometry == "planar"
        and model.Ru_ohm == 0
    ):
        return None
    try:
        model.validate()
        electrode.validate()
    except ValueError:
        return None
    x = model.n * edge.f_of(model) * (wave.E_step - model.E0)
    xi = math.sqrt(model.D_ox_cm2_s / model.D_red_cm2_s)
    c_o, c_r = model.c_ox_mM, model.c_red_mM  # mM = mol/m³
    # Divide through by θ past E⁰′ so a step volts away does not overflow exp().
    if x <= 0:
        drive = (c_o - math.exp(x) * c_r) / (1 + xi * math.exp(x))
    else:
        drive = (math.exp(-x) * c_o - c_r) / (math.exp(-x) + xi)
    area = electrode.area_mm2 * 1e-6
    d_o = model.D_ox_cm2_s * 1e-4
    return -model.n * FARADAY * area * math.sqrt(d_o / math.pi) * drive  # reduction < 0


# A step counts as on its plateau when the back term left in the drive is ≤ 0.1 % of it at
# every time on the disc (see disc_exact).
PLATEAU_TOL = 1e-3


def disc_exact(model: Chemistry, wave: Waveform) -> bool:
    """True when the Shoup & Szabo disc line is exact for this step, not only a scale.

    Exact for equal D (C_O + C_R is then uniform, so a Nernstian surface concentration is
    the same over the whole disc) and for a step on its plateau (one form held at zero,
    its own diffusion problem). An unequal-D partial step has a non-uniform surface.

    The plateau is not the potential alone. On a reduction the back term
    is θ·r·max(1, C_R*/C_O*), with r the D ratio that weighs it: √(D_O/D_R) planar at
    short times (Cottrell's ξ) and D_O/D_R at the disc's steady state, so the larger of
    the two. An oxidation mirrors it with 1/θ, D_R/D_O and C_O*/C_R*. Computed in logs, so
    a step volts away does not overflow.
    """
    if model.D_ox_cm2_s == model.D_red_cm2_s:
        return True
    x = model.n * edge.f_of(model) * (wave.E_step - model.E0)  # ln θ
    # Every ratio as a difference of logs: a quotient of extreme D or c would under- or
    # overflow before the log.
    log_d = math.log(model.D_ox_cm2_s) - math.log(model.D_red_cm2_s)  # ln(D_O/D_R)
    c_o, c_r = model.c_ox_mM, model.c_red_mM
    log_c = (math.log(c_o) if c_o > 0 else -math.inf) - (math.log(c_r) if c_r > 0 else -math.inf)
    if c_o <= 0 and c_r <= 0:
        return False  # nothing drives the step
    # Direction from ln θ against ln(C_O*/C_R*), no exp() to cap: reduction when θ < C_O*/C_R*
    if c_r <= 0 or (c_o > 0 and x < log_c):  # reduction: O consumed
        back = x + max(log_d, log_d / 2) + max(0.0, -log_c)
    elif c_o <= 0 or x > log_c:  # oxidation: R consumed
        back = -x + max(-log_d, -log_d / 2) + max(0.0, log_c)
    else:
        return False  # a step to the rest potential: no current, nothing to be exact about
    return back <= math.log(PLATEAU_TOL)


def disc_current(model: Chemistry, electrode: Electrode, wave: Waveform, t) -> np.ndarray | None:
    """Current a real disc of the electrode's radius would give at times t > 0, or None.

    Shoup & Szabo 1982, eq. (8) (edge.shoup_szabo_ratio) times the planar closed form:
    exact where disc_exact says so; with unequal D short of the plateau, a scale only.
    """
    slope = cottrell_slope(model, electrode, wave)
    if slope is None or electrode.disc_radius_mm is None:
        return None
    # The form consumed sets the rim's diffusion: O on a reduction (slope < 0), R on an
    # oxidation, whichever forms are in the bulk (mixed bulk, anodic step).
    d = (model.D_red_cm2_s if slope > 0 else model.D_ox_cm2_s) * 1e-4
    a = electrode.disc_radius_mm * 1e-3
    t = np.asarray(t, float)
    ratio = np.array([edge.shoup_szabo_ratio(4 * d * x / a**2) for x in t])
    return slope * t**-0.5 * ratio


def ca_line(t: np.ndarray, i: np.ndarray, model: Model, electrode: Electrode,
            wave: Waveform) -> dict:  # fmt: skip
    """I against t^-½ of one step: line, closed form, deviation and the disc's line.

    The line is least squares over CA_WINDOW. A Cottrell transient is a line through
    zero; an intercept or a low R² says kinetics, a chemical step or a non-planar
    geometry. `deviation` is slope / Cottrell slope - 1 where the closed form applies.
    """
    out = dict.fromkeys(CA_COLUMNS[1:], math.nan)
    out["i_end_A"] = float(i[-1])
    out["status"] = "ok"
    keep = t > 0
    lf = line_fit(t[keep] ** -0.5, i[keep])
    if lf is None:
        out["status"] = "no line: fewer than two points after the step"
        return out
    out.update(slope_A_s05=lf.slope, intercept_A=lf.intercept, r2=lf.r2)
    ref = cottrell_slope(model, electrode, wave)
    if ref is not None:
        out["cottrell_slope_A_s05"] = ref
        if ref != 0:
            out["deviation"] = lf.slope / ref - 1
    disc = disc_current(model, electrode, wave, t[keep]) if ref is not None else None
    if disc is not None and (dl := line_fit(t[keep] ** -0.5, disc)) is not None:
        out.update(disc_slope_A_s05=dl.slope, disc_intercept_A=dl.intercept)
    if isinstance(model, SurfaceModel):  # the line is read, but it is not a layer's
        out["status"] += f"; {LAYER_COTTRELL_NOTE}"
    return out


# A layer's current is no I–t^-½ line: the reading that applies is its charge.
LAYER_COTTRELL_NOTE = (
    "a surface layer has no Cottrell line: read its charge (observation 'charge', Anson)"
)


# ------------------------------------------------------------------------ Anson
ANSON_COLUMNS = ["value", "slope_C_s05", "intercept_C", "r2", "q_end_C", "slope_ref_C_s05",
                 "intercept_ref_C", "Q_dl_C", "Gamma_anson_mol_cm2", "Gamma_mol_cm2",
                 "D_anson_cm2_s", "D_cm2_s", "t_min_s", "t_max_s", "t_min_advised_s",
                 "deviation_Gamma", "deviation_D"]  # fmt: skip
ANSON_WINDOW = "every point after the first (the t = 0 sample is always left out)"
ANSON_SOURCE = (
    "Q = 2nFAD^½C*t^½/π^½ + Q_dl + nFAΓ: Bard, Faulkner and White, Electrochemical "
    "Methods, 3rd ed. (2022), eq. 6.6.2, p. 296; Anson 1964 (Anal. Chem. 36, "
    "932-934: Gamma from the intercept above the double-layer charge, p. 933; it prints no "
    "equation); the technique is Christie, Lauer, Osteryoung and Anson 1963 (Anal. Chem. 35, "
    "1979: Q against t^½, eqs. 9 and 11)"
)
# The window must start this many relaxation times after the step: e⁻⁵ ≈ 0.7 % of the
# layer (or of the double layer behind R_u) is still to come at t_min.
ANSON_RELAX_TIMES = 5.0
ANSON_PARTIAL = 0.99  # a step converting less of the layer than this at equilibrium is said
# Largest intercept error the window may leave on an exactly known layer relaxation
# (anson_layer_bias) before it is called too short.
ANSON_BIAS_TOL = 1e-2  # 5/κ on a long window leaves 1e-4 to 2e-3; a 5…5.01/κ window 7 %
ANSON_FLAT = 1e-9  # q flat to this fraction of itself over the window: round-off only
ANSON_NO_STEP = "no step: E_step equals E_start"
ANSON_ESTIMATE = (
    "advised window is an estimate for this layer (several couples, interactions, "
    "dispersion, a square scheme or Marcus kinetics relax at rates not in closed form): "
    "move t_min later and check the intercept does not change"
)
ANSON_OHMIC = "behind R_u: no closed form for the slope (it delays and lowers the current)"
ANSON_FILM = (
    "finite film: its charge crosses the film by diffusion, so the intercept does not "
    "read Γ (no reference)"
)


def _anson_n(model: Model) -> int | None:
    """Electrons per molecule the charge is read with: every couple of a layer, the
    couple of a Chemistry, the first transfer of a mechanism."""
    if isinstance(model, SurfaceModel):
        return int(sum(c.n for c in model.couples))
    if isinstance(model, Chemistry):
        return int(model.n)
    return int(model.transfers[0].n) if model.transfers else None


def _layer_dz(model: SurfaceModel, e_from: float, e_to: float) -> float:
    """Charge per FΓ a layer passes from equilibrium at e_from to equilibrium at e_to (the
    reversible programme's jump, surface._reversible_programme): Σn_j when it converts
    whole, signed (IUPAC: an oxidation is positive)."""
    from . import surface

    m = model
    if model.square is not None:  # all protonations fast: one couple at E_r, as the jump
        couple = replace(model.couples[0], E0=surface.square_apparent_E0(model))
        m = replace(model, couples=(couple,), square=None)
    za, zb = surface._z_eq(m, np.array([e_from])), surface._z_eq(m, np.array([e_to]))
    pick = int(np.argmin(np.abs(za[:, 0]) + np.abs(zb[:, 0])))
    return float(zb[pick, 0] - za[pick, 0])


def layer_step_rate(model: SurfaceModel, wave: Waveform) -> float | None:
    """Slowest first-order rate (s⁻¹) at which a kinetic layer relaxes after the step, or
    None (every couple reversible).

    A Langmuir couple with Butler–Volmer kinetics (Laviron 1979, the rate law of surface.py)
    relaxes at k_red + k_ox = k_s·(e^(−αnfη) + e^((1−α)nfη)), η = E_step − E⁰′, with the
    common prefactor capped at e^surface.EXP_CAP as the engine caps it (_rate_factors): the
    Simulate tab's surface_step_references form, exact for one couple (layer_rate_exact).
    Elsewhere an estimate only: k_s alone for Marcus couples and a square scheme's HOx/HRed
    couple; interactions, dispersion and slow protonations can be slower still,
    which anson_line says."""
    from . import surface

    f = FARADAY / (surface.GAS_CONSTANT * model.T_K)
    rates = []
    for c in model.couples:
        if c.reversible:
            continue
        if c.marcus:
            rates.append(c.ks_s)
            continue
        x = c.n * f * (wave.E_step - c.E0)
        # e^a_ox + e^a_red = e^top·(1 + e^−|x|), top = the larger exponent: no inf − inf
        # for a step volts away
        top = (1 - c.alpha) * x if x > 0 else -c.alpha * x
        rates.append(c.ks_s * math.exp(min(top, surface.EXP_CAP)) * (1 + math.exp(-abs(x))))
    if model.square is not None and math.isfinite(model.square.ks_s):
        rates.append(model.square.ks_s)
    return min(rates) if rates else None


def layer_rate_exact(model: SurfaceModel) -> bool:
    """True when layer_step_rate is the layer's exact relaxation: one Butler–Volmer
    Langmuir couple (or a reversible layer, which has none), no interactions, dispersion,
    square scheme or film."""
    c = model.couples
    return (len(c) == 1 and not c[0].marcus and not model.has_interactions
            and model.sigma_E0_V == 0 and model.square is None
            and model.tau_film_s is None)  # fmt: skip


def anson_advised_t_min(model: Model, wave: Waveform, Cdl_F: float = 0.0) -> float:
    """Earliest time (s) an Anson window should start: ANSON_RELAX_TIMES × the slowest of
    the layer's relaxation (1/layer_step_rate) and the double layer's R_u·C_dl (a solution
    CA runs behind its R_u too); 0 when neither applies."""
    tau = getattr(model, "Ru_ohm", 0.0) * Cdl_F
    if isinstance(model, SurfaceModel):
        k = layer_step_rate(model, wave)
        if k is not None:
            tau = max(tau, 1.0 / k)
    return ANSON_RELAX_TIMES * tau


def anson_layer_bias(t: np.ndarray, rate: float) -> float:
    """Relative error of the intercept a window of times t leaves on a layer that relaxes as
    q∞(1 − e^(−rate·t)): the intercept of the line of −e^(−rate·t) against t^½ (0 when it
    has converted). A start at 5/rate is not enough alone: a window 5 ≤ rate·t ≤ 5.01 still
    extrapolates to 7 % low."""
    lf = line_fit(np.sqrt(t), -np.exp(-rate * t))
    return 0.0 if lf is None else lf.intercept


def anson_line(t: np.ndarray, q: np.ndarray, model: Model, electrode: Electrode,
               wave: Waveform, *, Cdl_F: float = 0.0, t_min: float | None = None,
               t_max: float | None = None) -> dict:  # fmt: skip
    """q against t^½ of one chronocoulometric step (Anson's plot): the line, its closed
    form (ANSON_SOURCE), Γ and D read from it, and how far they are from the inputs.

    The line is least squares over the points of ANSON_WINDOW with t_min ≤ t ≤ t_max.
    slope_ref is 2× the Cottrell slope (series.cottrell_slope: planar Nernstian E) for a
    solution, 0 for a diffusionless layer; intercept_ref is Q_dl + the charge the layer
    passes from equilibrium at E_start to equilibrium at E_step (nFAΓ when it converts
    whole), Q_dl = Cdl_F·(E_step − E_start), the C_dl the run was made with.
    Γ_Anson = (intercept − Q_dl)/(nFA), signed so the step's own direction is positive;
    D_Anson = D·(slope/slope_ref)², D of the species the step consumes. IUPAC sign
    (reduction charge < 0; Bard 2022 writes it cathodic positive). `status` says what
    limits the reading: a window that starts before anson_advised_t_min, a step that does
    not convert the whole layer, a film.
    """
    out = dict.fromkeys(ANSON_COLUMNS[1:], math.nan)
    out["q_end_C"] = float(q[-1])
    notes = []
    de = wave.E_step - wave.E_start
    q_dl = Cdl_F * de
    out["Q_dl_C"] = q_dl
    n = _anson_n(model)
    area = electrode.area_m2
    layer = isinstance(model, SurfaceModel)
    film = layer and model.tau_film_s is not None
    out["Gamma_mol_cm2"] = model.Gamma_mol_cm2 if layer else 0.0
    out["t_min_advised_s"] = advised = anson_advised_t_min(model, wave, Cdl_F)
    # the closed forms
    if layer and not film and de != 0:
        out["slope_ref_C_s05"] = 0.0
        dz = _layer_dz(model, wave.E_start, wave.E_step)
        gamma = model.Gamma_mol_cm2 * 1e4  # mol/m²
        out["intercept_ref_C"] = q_dl + FARADAY * area * gamma * dz
        if abs(dz) < ANSON_PARTIAL * n:
            notes.append(f"the step converts {abs(dz) / n:.1%} of the layer at equilibrium "
                         "(Γ_Anson reads that part)")  # fmt: skip
    elif not layer:
        ref = cottrell_slope(model, electrode, wave)
        if getattr(model, "Ru_ohm", 0.0) > 0:
            notes.append(ANSON_OHMIC)
        if ref is not None:
            out["slope_ref_C_s05"] = 2.0 * ref
            out["intercept_ref_C"] = q_dl
            out["D_cm2_s"] = model.D_ox_cm2_s if ref < 0 else model.D_red_cm2_s
    if film:
        notes.append(ANSON_FILM)
    # the window: the first sample always out, then t_min ≤ t ≤ t_max
    keep = np.zeros(t.size, bool)
    keep[1:] = t[1:] > 0
    if t_min is not None:
        keep &= t >= t_min
    if t_max is not None:
        keep &= t <= t_max
    if de == 0:
        out["status"] = ANSON_NO_STEP
        return out
    lf = line_fit(np.sqrt(t[keep]), q[keep])
    if lf is None:
        out["status"] = "no line: fewer than two points in the window"
        return out
    qw = q[keep]
    # a flat line (a layer that has converted) leaves only round-off about it: its R² is
    # that noise's (0.8, even negative, seen), so it reads 1, the line holding exactly
    flat = np.ptp(qw) <= ANSON_FLAT * max(float(np.max(np.abs(qw))), abs(q_dl), 1e-300)
    out.update(slope_C_s05=lf.slope, intercept_C=lf.intercept, r2=1.0 if flat else lf.r2,
               t_min_s=float(t[keep][0]), t_max_s=float(t[keep][-1]))  # fmt: skip
    if n:
        sign = 1.0 if de > 0 else -1.0
        g = sign * (lf.intercept - q_dl) / (n * FARADAY * area) / 1e4  # mol/cm²
        out["Gamma_anson_mol_cm2"] = g
        if layer and not film:
            out["deviation_Gamma"] = g / model.Gamma_mol_cm2 - 1
    ref = out["slope_ref_C_s05"]
    if math.isfinite(ref) and ref != 0:
        ratio = lf.slope / ref
        out["D_anson_cm2_s"] = out["D_cm2_s"] * ratio**2
        out["deviation_D"] = ratio**2 - 1
    rate = layer_step_rate(model, wave) if layer and not film else None
    bias = anson_layer_bias(t[keep], rate) if rate is not None else 0.0
    if rate is not None and not layer_rate_exact(model):
        notes.append(ANSON_ESTIMATE)
    if out["t_min_s"] >= advised and abs(bias) > ANSON_BIAS_TOL:
        notes.insert(0, f"window too short: the layer's relaxation left in this window "
                     f"puts the intercept {bias:.2%} off (keep it below "
                     f"{ANSON_BIAS_TOL:.1%}: widen the window)")  # fmt: skip
    if out["t_min_s"] < advised:
        notes.insert(0, f"window too short: t_min {out['t_min_s']:.3g} s < {advised:.3g} s "
                     "(5 relaxation times of the layer or of R_u·C_dl); the charge is still "
                     "rising there, so the line bends and the intercept falls short of the "
                     "layer's charge")  # fmt: skip
    out["status"] = "; ".join(["ok"] if not notes else notes)
    return out


# ------------------------------------------------------------------------ run
@dataclass
class SeriesResult:
    """Peak table, or Cottrell-line table on CA (one row per value), and each curve."""

    key: str
    table: pd.DataFrame
    curves: dict[float, pd.DataFrame] = field(default_factory=dict)
    # "zero" on a layer, "" on CA (no peaks read), "two_sided" on a DPV or SWV (pulse_peaks)
    baseline: str = "nicholson"
    technique: str = "CV"
    # CA only: "current" (I against t^-½, ca_line) or "charge" (q against t^½, anson_line)
    observation: str = "current"

    def curves_frame(self) -> pd.DataFrame:
        """All curves stacked, with the swept value in the first column."""
        if not self.curves:
            return pd.DataFrame(columns=["value", "time_s", "potential_V", "current_A"])
        return pd.concat(
            [c.assign(value=v)[["value", *c.columns]] for v, c in self.curves.items()],
            ignore_index=True,
        )


def _checked(sim) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Time, potential and current of a run, or ValueError if they cannot be read."""
    t, E, i = (np.asarray(a, float) for a in (sim.time, sim.potential, sim.current))
    if not (t.ndim == E.ndim == i.ndim == 1 and t.size == E.size == i.size >= 3):
        raise ValueError("run returned no usable curve")
    if not (np.all(np.isfinite(t)) and np.all(np.isfinite(E)) and np.all(np.isfinite(i))):
        raise ValueError("run returned non-finite values")
    if np.any(np.diff(t) <= 0):
        raise ValueError("run returned times that do not increase")
    return t, E, i


# Status note of a point whose lumped equilibria fall outside lumping.screen (Λ < 50).
LUMPING_NOTE = "lumped equilibrium outside the screened regime (Λ < 50, see lumping.screen)"


def run(
    model: Model,
    electrode: Electrode,
    wave: Waveform,
    key: str,
    vals,
    simulate: Callable,
    progress: Callable[[int, int], None] | None = None,
    equilibrium: str = "lumped",
    *,
    observation: str | None = None,
    Cdl_F: float = 0.0,
    t_min: float | None = None,
    t_max: float | None = None,
) -> SeriesResult:
    """Simulate every value with simulate(model, electrode, wave) and read its peaks
    (CV, LSV), its line of I against t^-½ (CA) or, for chronocoulometry, its line of q
    against t^½ (anson_line).

    A value the model refuses (validate, or a run that fails) gives a row with the reason
    in `status`; the series goes on. `equilibrium`: the form `simulate` runs the fast
    steps in (Numerics.equilibrium), for the keys that may be varied (variable_keys).
    `observation` (CA only; None: the waveform's): "charge" runs every point as
    chronocoulometry and reads `sim.charge` with anson_line, over t_min…t_max; `Cdl_F` is
    the C_dl `simulate` runs with (Q_dl = C_dl·ΔE in the reference; the app's and
    echemlab.api's series run without one).
    """
    if wave.technique not in ("CV", "LSV", "CA", *PULSE_TECHNIQUES):
        raise ValueError("a series reads CV, LSV, CA, DPV or SWV runs (an NPV is a wave, "
                         "with no peak to read)")  # fmt: skip
    observation = wave.observation if observation is None else observation
    if observation not in ("current", "charge"):
        raise ValueError("observation is 'current' or 'charge'")
    if observation == "charge" and wave.technique != "CA":
        raise ValueError("a charge series reads chronocoulometry: a CA step")
    if not (math.isfinite(Cdl_F) and Cdl_F >= 0):
        raise ValueError("C_dl must be finite and ≥ 0")
    charge = observation == "charge"
    if wave.technique == "CA":  # the runs observe what is read
        wave = replace(wave, observation=observation)
    if key == SWITCH and wave.technique != "CV":
        raise ValueError("the switching potential is a CV parameter")
    if key not in variable_keys(model, wave.technique, equilibrium):
        raise ValueError(f"'{key}' cannot be varied for this model")
    vals = np.asarray(vals, float)
    if vals.ndim != 1 or not 1 <= vals.size <= MAX_POINTS:
        raise ValueError(f"a series needs a list of 1 to {MAX_POINTS} values")
    if not np.all(np.isfinite(vals)) or np.unique(vals).size != vals.size:
        raise ValueError("values must be finite and distinct")
    ca = wave.technique == "CA"
    pulsed = wave.technique in PULSE_TECHNIQUES
    baseline = ("" if ca else "two_sided" if pulsed
                else "zero" if isinstance(model, SurfaceModel) else "nicholson")  # fmt: skip
    rows, curves = [], {}
    for n, v in enumerate(vals):
        row = {"value": float(v)}
        try:
            m, w = apply(model, wave, key, v)
            w.validate()
            sim = simulate(m, electrode, w)
            t, E, i = _checked(sim)
            if charge:
                q = _charge(sim, t)
                row.update(anson_line(t, q, m, electrode, w, Cdl_F=Cdl_F, t_min=t_min,
                                      t_max=t_max))  # fmt: skip
            elif pulsed:  # the pulse peak, and its faradaic part
                row.update(pulse_row(sim, E, i, w))
            else:
                row.update(ca_line(t, i, m, electrode, w) if ca else peaks(t, E, i, w, baseline))
            screen = (getattr(sim, "metadata", None) or {}).get("lumping_screen")
            if screen and not screen["screened"]:  # a lumped equilibrium that may lag
                row["status"] += f"; {LUMPING_NOTE}"
        except (ValueError, RuntimeError) as exc:
            row["status"] = f"error: {exc}"
        else:
            curve = {"time_s": t, "potential_V": E, "current_A": i}
            if charge:
                curve["charge_C"] = q
            curves[float(v)] = pd.DataFrame(curve)
        rows.append(row)
        if progress is not None:
            progress(n + 1, vals.size)
    cols = (ANSON_COLUMNS if charge else CA_COLUMNS if ca else PULSE_COLUMNS if pulsed
            else PEAK_COLUMNS)  # fmt: skip
    table = pd.DataFrame(rows).reindex(columns=[*cols, "status"])
    return SeriesResult(key=key, table=table, curves=curves, baseline=baseline,
                        technique=wave.technique, observation=observation)  # fmt: skip


def _charge(sim, t: np.ndarray) -> np.ndarray:
    """The charge of a chronocoulometry run, checked as _checked checks the curve."""
    q = getattr(sim, "charge", None)
    if q is None:
        raise ValueError("run returned no charge (chronocoulometry)")
    q = np.asarray(q, float)
    if q.shape != t.shape or not np.all(np.isfinite(q)):
        raise ValueError("run returned no usable charge")
    return q


# ------------------------------------------------------------------------ manifest
CA_CLOSED_FORM = (
    "−nFA√(D_O/π)·(C_O* − θC_R*)/(1+ξθ), θ = exp(nF(E_step − E⁰′)/RT), "
    "ξ = √(D_O/D_R): Cottrell, nFAc√(D/π), far past E⁰′ (Bard, Faulkner and "
    "White 2022, eq. 6.2.8, with R in the bulk too); planar Nernstian E only"
)
DISC_NOTE = (
    "the simulation is 1D (no rim); this is the line a real disc of this "
    "radius gives over the same times, exact where 'exact' is true and a scale "
    "(unequal D short of the plateau) where it is false"
)


def _floats(col) -> list:
    """A column as JSON-safe floats: NaN (no value) becomes None."""
    return [float(x) if np.isfinite(x) else None for x in np.asarray(col, float)]


def disc_exact_flags(model, wave: Waveform, result: SeriesResult) -> list:
    """Per value: whether its disc line is exact (disc_exact), None without one."""
    out = []
    for v, slope in zip(result.table["value"], result.table["disc_slope_A_s05"]):
        m, w = apply(model, wave, result.key, v)
        out.append(bool(disc_exact(m, w)) if np.isfinite(slope) else None)
    return out


def record(model, electrode: Electrode, wave: Waveform, result: SeriesResult,
           label: str | None = None) -> dict:  # fmt: skip
    """A series manifest's `series` block (the app's Series tab and echemlab.api
    .run_series write the same one): the key varied (and the app's `label` of it), its
    values; on CV and LSV how peaks were read; on CA the line read, its closed form, the
    largest deviation and, on a disc of known radius, the disc's line (edge.py); on
    chronocoulometry the Anson line (anson_record)."""
    out: dict = {"key": result.key}
    if label is not None:
        out["label"] = label
    out["values"] = result.table["value"].tolist()
    if result.technique in PULSE_TECHNIQUES:  # every row's readings
        out["pulse_peaks"] = pulse_record(result.table)
        return out
    if result.technique != "CA":
        out.update(
            peaks="first cycle; forward from zero current; reverse "
            + ("from zero" if result.baseline == "zero" else "by Nicholson 1966, eq. 1"),
            peak_prominence=PEAK_PROMINENCE,
        )
        return out
    t = result.table
    if result.observation == "charge":
        out["anson_line"] = anson_record(t)
        return out
    dev = t["deviation"].abs()
    out["ca_line"] = {
        "reading": f"I against t^-½, least squares over {CA_WINDOW}",
        "closed_form": CA_CLOSED_FORM,
        "slope_A_s05": _floats(t["slope_A_s05"]),
        "intercept_A": _floats(t["intercept_A"]),
        "r2": _floats(t["r2"]),
        "cottrell_slope_A_s05": _floats(t["cottrell_slope_A_s05"]),
        "deviation": _floats(t["deviation"]),
        "largest_deviation": float(dev.max()) if dev.notna().any() else None,
    }
    if t["disc_slope_A_s05"].notna().any():
        out["ca_line"]["disc"] = {
            "radius_mm": electrode.disc_radius_mm,
            "source": edge.SHOUP_1982,
            "note": DISC_NOTE,
            "exact": disc_exact_flags(model, wave, result),
            "slope_A_s05": _floats(t["disc_slope_A_s05"]),
            "intercept_A": _floats(t["disc_intercept_A"]),
        }
    return out


def pulse_record(t: pd.DataFrame) -> dict:
    """The `pulse_peaks` block of a DPV or SWV series' manifest: how each row's
    peak was read, the reader's source and every column of PULSE_COLUMNS, per row."""
    out = {"reading": PULSE_READING,
           "source": "echemlab.pulse_peaks; manual §3.2 and §6"}  # fmt: skip
    out.update({c: _floats(t[c]) for c in PULSE_COLUMNS[1:]})
    return out


def _largest(col) -> float | None:
    """Largest |value| of a column, None when it has none."""
    a = pd.Series(col, dtype=float).abs()
    return float(a.max()) if a.notna().any() else None


def anson_record(t: pd.DataFrame) -> dict:
    """The `anson_line` block of a chronocoulometry series' manifest: how the line
    was read, its source, every column of anson_line and the largest deviations."""
    out = {
        "reading": f"q against t^½, least squares over {ANSON_WINDOW}",
        "closed_form": ANSON_SOURCE,
        "relaxation_times": ANSON_RELAX_TIMES,
    }
    out.update({c: _floats(t[c]) for c in ANSON_COLUMNS[1:]})
    out["largest_deviation_Gamma"] = _largest(t["deviation_Gamma"])
    out["largest_deviation_D"] = _largest(t["deviation_D"])
    return out


# ------------------------------------------------------------------------ diagnostics
@dataclass(frozen=True)
class LineFit:
    """Least-squares line y = slope·x + intercept and its R²."""

    slope: float
    intercept: float
    r2: float
    n: int


def line_fit(x, y) -> LineFit | None:
    """Straight line through the finite points; None with fewer than two."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size < 2 or np.ptp(x) == 0:
        return None
    slope, intercept = np.polyfit(x, y, 1)
    resid = y - (slope * x + intercept)
    ss = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(np.sum(resid**2)) / ss if ss > 0 else 1.0
    return LineFit(float(slope), float(intercept), r2, int(x.size))


def loglog_slope(x, y) -> LineFit | None:
    """Line through log10|y| against log10 x: slope 0.5 for diffusion, 1 for a layer."""
    x, y = np.asarray(x, float), np.abs(np.asarray(y, float))
    ok = (x > 0) & (y > 0) & np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 2:
        return None
    return line_fit(np.log10(x[ok]), np.log10(y[ok]))


# ------------------------------------------------------------------------ SWV
# Lovrić 2010 (in Scholz (ed.), Electroanalytical Methods, 2nd ed., ch. II.3), Table II.3.3,
# printed p. 132 (PDF p. 12), read on the rendered page: κ_max = k_s/f_max of the
# quasi-reversible maximum of a surface reaction, by α (rows) and nE_sw in mV (columns);
# k_s = κ_max·f_max (p. 133). The book's own step scheme: the exact model peaks ~2.5 % lower
# under Mirčeski's sampling (0.8581 for 0.88 at α 0.5, 50 mV; tests/test_pulse_techniques).
# The chapter's own eq. II.3.69 (p. 142) at N = 50 increments per period
# (our reading of Fig. II.3.6), nΔE = 2 mV, reproduces the α 0.5 row to ≤ 0.008 (0.884 and
# 1.193 at 50 and 25 mV for 0.88 and 1.19); rows α 0.2–0.6 agree to ≤ 0.026, rows α 0.1
# and 0.7–0.9 differ by up to 0.077, where the maximum is so flat that the peak moves
# ≤ 0.15 % (Lovrić, "Square-Wave Voltammetry", ch. II.3, in Scholz (ed.),
# Electroanalytical Methods: Guide to Experiments and Applications, 2nd ed., Springer (2010),
# pp. 121–145).
# The table is for the reduction of an initially oxidised layer (eqs.
# II.3.64–II.3.65, p. 141) with α the cathodic coefficient (eq. II.3.45, p. 140), the
# convention of surface._rate_factors: an oxidation at α is the same reduction at 1 − α,
# so an oxidative scan reads the row 1 − α (kappa_max's direction).
LOVRIC_NESW_MV = (15, 25, 30, 40, 50)
LOVRIC_KAPPA_MAX = {
    0.1: (1.43, 1.35, 1.38, 1.33, 1.26),
    0.2: (1.32, 1.30, 1.25, 1.17, 1.08),
    0.3: (1.31, 1.26, 1.20, 1.10, 0.97),
    0.4: (1.29, 1.20, 1.16, 1.04, 0.90),
    0.5: (1.28, 1.19, 1.13, 1.01, 0.88),
    0.6: (1.27, 1.18, 1.13, 1.02, 0.89),
    0.7: (1.26, 1.22, 1.17, 1.04, 0.94),
    0.8: (1.25, 1.24, 1.19, 1.12, 1.04),
    0.9: (1.25, 1.27, 1.30, 1.26, 1.19),
}
LOVRIC_2010 = ("Lovrić 2010, in Scholz (ed.), Electroanalytical Methods, 2nd ed., ch. II.3, "
               "Table II.3.3 and p. 133 (k_s = κ_max·f_max)")  # fmt: skip


def kappa_max(alpha: float, nEsw_V: float, direction: float = -1.0) -> float | None:
    """Lovrić's κ_max (LOVRIC_KAPPA_MAX) at a tabulated α and nE_sw (V: n times the SWV
    amplitude); None off the table's nodes (no interpolation: the table is the source).

    α is the couple's cathodic coefficient; direction is the scan's sign s
    (Pulse.direction): s < 0 (the default, a reduction as in the table) reads the row α,
    s > 0 (an oxidation, the mirror of a reduction at 1 − α) the row 1 − α. At α 0.5 both
    read the same row."""
    a = kappa_row(alpha, direction)
    mv = round(float(nEsw_V) * 1e3, 6)
    if a not in LOVRIC_KAPPA_MAX or mv not in LOVRIC_NESW_MV:
        return None
    return LOVRIC_KAPPA_MAX[a][LOVRIC_NESW_MV.index(int(mv))]


def kappa_row(alpha: float, direction: float) -> float:
    """The row of Lovrić's Table II.3.3 a scan reads: α on a reduction (direction < 0, as in
    the table), 1 − α on an oxidation (direction > 0)."""
    return round(float(alpha), 6) if direction <= 0 else round(1.0 - float(alpha), 6)


def qr_maximum(f_Hz, ip_A) -> dict | None:
    """The SWV quasi-reversible maximum of a frequency series (Lovrić 2010, pp. 132-133;
    Mirčeski, Komorsky-Lovrić & Lovrić 2007, Table 2.3): Δi_p/f against log10 f, its top from the
    parabola through the largest point and its two neighbours (in log f). Returns f_max_Hz,
    ip_over_f_max (A s) and the points used; None when the largest point is an end of the
    range (widen it) or fewer than three points have a peak."""
    f, y = np.asarray(f_Hz, float), np.abs(np.asarray(ip_A, float))
    ok = np.isfinite(f) & np.isfinite(y) & (f > 0)
    f, y = f[ok], y[ok]
    if f.size < 3:
        return None
    o = np.argsort(f)
    lf, r = np.log10(f[o]), y[o] / f[o]
    k = int(np.argmax(r))
    if k in (0, r.size - 1):
        return None
    a, b, c = np.polyfit(lf[k - 1 : k + 2], r[k - 1 : k + 2], 2)
    if not a < 0:
        return None
    top = -b / (2 * a)
    return {"f_max_Hz": float(10**top), "ip_over_f_max": float(c + b * top + a * top * top),
            "points": int(f.size)}  # fmt: skip
