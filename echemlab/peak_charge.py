"""Peak charge and electroactive amount from a fit.

The charge under a surface wave, corrected for the residual current, is the charge that
converts the whole layer, nFAΓ (Bard, Faulkner and White 2022, §17.2.2(a), p. 760). In a fit
the residual current is no longer a baseline drawn by hand: the fit has already separated
it. At R_u = 0 a fitted sweep is the sum simulated = faradaic + C_dl·dE/dt + background
(fit.SweepFit keeps the three parts), so

    i_F,meas = measured − background − C_dl·dE/dt
    i_F,mod  = simulated − background − C_dl·dE/dt  (= the model's faradaic current)
    Q = ∫ i_F dt over each fitted segment (forward and back separately)

with t the sweep's own time axis (the file's clock, or rebuilt from E and the scan rate
as the fit rebuilt it). From Q: Γ_Q = |Q|/nFA (mol cm⁻²) and N = |Q|/nF (mol), n the
fitted model's electrons (Σn over its couples), A the electrode's area (the fitted one if
the area was fitted). Γ_Q of the data is a measurement with little model behind it: only
the baseline comes from the fit.

Per sweep and segment it reports Q_meas and Q_mod, Γ_Q and N, |Q_back/Q_fwd|, and the
change of Q when each integration limit moves by ±δE (DELTA_E_V) along the sweep: a
baseline uncertainty, not a propagated covariance. The forward segment's Γ_Q is checked
against the model's own amount: S.Gamma for a layer, Γ = c·d (S.Gamma again) for a film.

Refused, by name (REFUSALS), rather than approximated: a CPE (no constant C_dl·dE/dt in
this first version), a fit behind R_u (the parts are not separable there), an R_p (its
E/R_p is inside the model current), a mixed model (the fit keeps the total current, not
the layer's), a pulse fit, a staircase (a sampled current does not integrate to the
charge) and a CA fit. A solution model gets Q but no Γ_Q or N: a diffusive peak's charge
is not an amount (it grows as v^-½).

Inputs: the fitted model (as given to fit_sweeps), the Electrode, the fit.FitOutcome and
the waveform of each sweep. Output: a JSON-ready dict (report), and the columns of one
sweep for results.csv (csv_columns). Post-processing only: no simulation is run.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from .mixed import MixedModel
from .params import Electrode, Waveform
from .surface import FARADAY, SurfaceModel

# Shift of each integration limit, along the sweep, for Q's baseline sensitivity (V).
# 10 mV: a few samples at the usual 1–2 mV step, small against a peak's ~90/n mV width.
DELTA_E_V = 0.010
# Γ_Q agrees with the model's Γ within this relative tolerance, or within twice the
# limits' sensitivity when that is larger (a quadrature on ~1 mV samples is ≪ 1 %).
AGREE_REL = 0.02

SOURCE = (
    "Bard, Faulkner and White 2022, Electrochemical Methods 3rd ed., §17.2.2(a), p. 760: the "
    "area under a surface wave, corrected for residual current, is nFAΓ"
)
METHOD = (
    "Q = ∫ i_F dt per fitted segment, i_F = measured (or simulated) − fitted background − "
    "fitted C_dl·dE/dt (R_u = 0); Γ_Q = |Q|/nFA, N = |Q|/nF"
)
SERIES_NOTE = (
    "Γ_Q against scan rate: a plateau at low v is the total electroactive amount; a fall "
    "at high v is charge transport too slow for the sweep (a film, τ = d²/D_ct). Data only: "
    "nothing is fitted to this curve."
)

REFUSALS = {
    "cpe": "not available with a CPE: there is no constant C_dl·dE/dt term to subtract "
    "(first version)",
    "behind_ru": "not available behind R_u: the fit does not separate the faradaic from "
    "the capacitive current there",
    "r_p": "not available with a parallel resistance R_p: its E/R_p current is inside the "
    "model current",
    "mixed": "not available for a mixed model: the fit keeps the total current, not the layer's",
    "pulse": "not available for a pulse fit: its datum is a difference of sampled currents, "
    "not a current to integrate",
    "staircase": "not available for a staircase: one sampled current per step does not "
    "integrate to the charge",
    "ca": "not available for a CA fit (its charge is chronocoulometry, not a peak)",
    "not_kept": "not available: this fit did not keep its faradaic and capacitive parts",
    "no_wave": "not available: the sweep's waveform was not given (a ramp and a staircase "
    "look alike in a fit's arrays)",
}
SOLUTION_NOTE = (
    "solution model: Q is reported, but no Γ_Q or N: a diffusive peak's charge is not an "
    "amount of material (it grows as v^-½)"
)
NO_CDL_NOTE = "C_dl was not fitted: Q of the data still holds the data's charging current"


def _refusal(model, outcome) -> str | None:
    """The fit-wide refusal, or None."""
    if isinstance(model, MixedModel):
        return REFUSALS["mixed"]
    if outcome.capacitance is not None:
        return REFUSALS["cpe"]
    res = outcome.resistance or {}
    if res.get("law") is not None or float(getattr(model, "Ru_ohm", 0.0) or 0.0) > 0:
        return REFUSALS["behind_ru"]
    if "R_p_ohm" in res:
        return REFUSALS["r_p"]
    return None


def _sweep_refusal(sf, wave: Waveform | None) -> str | None:
    """Why this sweep has no charge, or None. Without its waveform a sweep is refused: the
    SweepFit alone cannot tell a ramp from a staircase."""
    if wave is None:
        return REFUSALS["no_wave"]
    if wave.is_pulse:
        return REFUSALS["pulse"]
    if wave.technique == "CA":
        return REFUSALS["ca"]
    if not wave.is_ramp:
        return REFUSALS["staircase"]
    if sf.faradaic_A is None or sf.capacitive_A is None or sf.time_s is None:
        return REFUSALS["not_kept"]
    return None


def _kind(model) -> str:
    """'layer', 'film' or 'solution'."""
    if isinstance(model, SurfaceModel):
        return "film" if model.tau_film_s is not None else "layer"
    return "solution"


def _area_cm2(electrode: Electrode, values: dict) -> float:
    """The electrode's area in cm², the fitted one when the area was fitted."""
    from .fit import AREA_KEY  # fit is heavy and peak_charge is light: imported on use

    if AREA_KEY in values:
        return float(values[AREA_KEY]) * 1e-2  # mm² → cm²
    return float(electrode.area_m2) * 1e4  # m² → cm²


def _charge_between(u: np.ndarray, t: np.ndarray, i: np.ndarray, lo: float, hi: float) -> float:
    """∫ i dt (C) by the trapezoid rule between travelled |ΔE| lo and hi along a segment
    (u the travel of its samples, t and i on them): the samples inside, and t and i
    interpolated linearly at lo and hi, so a limit between samples still moves Q. On sample
    limits it is the plain trapezoid over those samples."""
    lo, hi = float(np.clip(lo, u[0], u[-1])), float(np.clip(hi, u[0], u[-1]))
    if hi <= lo:
        return 0.0
    inside = (u > lo) & (u < hi)
    uu = np.concatenate([[lo], u[inside], [hi]])
    return float(np.trapezoid(np.interp(uu, u, i), np.interp(uu, u, t)))


def _segment(sf, seg: int, n: int | None, area_cm2: float, delta_E_V: float) -> dict:
    """One fitted segment's charges, amounts and limit sensitivity."""
    E, t = np.asarray(sf.potential, float), np.asarray(sf.time_s, float)
    bg = sf.background_A if sf.background_A is not None else 0.0
    i_mod = np.asarray(sf.faradaic_A, float)
    i_meas = np.asarray(sf.measured_A, float) - bg - np.asarray(sf.capacitive_A, float)
    idx = np.flatnonzero(np.asarray(sf.segment) == seg)  # the whole segment, in order
    fitted = np.flatnonzero(np.asarray(sf.fitted, bool)[idx])
    a, b = int(fitted[0]), int(fitted[-1])  # the limits: first and last fitted point
    u = np.concatenate([[0.0], np.cumsum(np.abs(np.diff(E[idx])))])  # travelled |ΔE|
    ts, im, imod = t[idx], i_meas[idx], i_mod[idx]
    k = slice(a, b + 1)
    q_meas = float(np.trapezoid(im[k], ts[k])) if b > a else 0.0
    q_mod = float(np.trapezoid(imod[k], ts[k])) if b > a else 0.0

    def moved(lo: float, hi: float) -> float:
        return abs(_charge_between(u, ts, im, lo, hi) - _charge_between(u, ts, im, u[a], u[b]))

    d_start = max(moved(u[a] + s * delta_E_V, u[b]) for s in (-1, 1))
    d_end = max(moved(u[a], u[b] + s * delta_E_V) for s in (-1, 1))
    rising = E[idx[b]] >= E[idx[a]]
    out = {
        "segment": int(seg),
        "direction": "positive" if rising else "negative",
        "E_from_V": float(E[idx[a]]),
        "E_to_V": float(E[idx[b]]),
        "n_points": int(b - a + 1),
        "Q_meas_C": q_meas,
        "Q_mod_C": q_mod,
        # baseline uncertainty: each limit moved ±δE, the larger change, in quadrature
        "dQ_start_C": d_start,
        "dQ_end_C": d_end,
        "dQ_limits_C": math.hypot(d_start, d_end),
        "Gamma_Q_mol_cm2": None,
        "Gamma_Q_mod_mol_cm2": None,
        "N_mol": None,
    }
    if n is not None:
        out["Gamma_Q_mol_cm2"] = abs(q_meas) / (n * FARADAY * area_cm2)
        out["Gamma_Q_mod_mol_cm2"] = abs(q_mod) / (n * FARADAY * area_cm2)
        out["N_mol"] = abs(q_meas) / (n * FARADAY)
    return out


def coherence(seg: dict, gamma_model: float) -> dict:
    """Γ_Q of the data (and of the model) against the model's Γ, with a verdict."""
    g, g_mod = seg["Gamma_Q_mol_cm2"], seg["Gamma_Q_mod_mol_cm2"]
    rel = g / gamma_model - 1.0
    rel_mod = g_mod / gamma_model - 1.0
    # relative to the model's Γ, never to Q: a zero or tiny charge cannot widen it;
    # dΓ = dQ_limits/nFA in the same ratio
    q = abs(seg["Q_meas_C"])
    d_rel = 2.0 * seg["dQ_limits_C"] / q * g / gamma_model if q > 0 else 0.0
    tol = max(AGREE_REL, d_rel)
    if abs(rel) <= tol:
        verdict = "agrees: the fit is corroborated by the charge"
    elif abs(rel_mod) > tol:
        verdict = (
            "incomplete conversion: the model's own charge in the window is "
            f"{100 * rel_mod:+.1f} % from nFAΓ (a window short of the wave, or charge "
            "transport too slow for the sweep)"
        )
    else:
        verdict = (
            "the data's charge differs from the model's: check n, interactions, or a "
            "background the model absorbed"
        )
    return {
        "Gamma_model_mol_cm2": gamma_model,
        "Gamma_Q_over_model": g / gamma_model,
        "Gamma_Q_mod_over_model": g_mod / gamma_model,
        "tolerance": tol,
        "verdict": verdict,
    }


def pair(segments: list[dict]) -> tuple[dict | None, dict | None]:
    """(forward, back) of a sweep's fitted segments: the first one, and the segment right
    after it when that one runs the other way; else no back (segments 1 and 3 of two
    cycles are two forward legs, not a forward and its return)."""
    if not segments:
        return None, None
    fwd = segments[0]
    nxt = segments[1] if len(segments) > 1 else None
    turned = nxt is not None and nxt["direction"] != fwd["direction"]
    if turned and nxt["segment"] == fwd["segment"] + 1:
        return fwd, nxt
    return fwd, None


def _sweep(sf, wave, model, kind, n, area_cm2, gamma_model, delta_E_V) -> dict:
    """One sweep's record: its segments, the back/forward ratio and the coherence."""
    rec = {"file": sf.name, "scan_rate_V_s": float(sf.scan_rate_V_s)}
    why = _sweep_refusal(sf, wave)
    if why is not None:
        return {**rec, "available": False, "reason": why}
    segs = [int(s) for s in np.unique(np.asarray(sf.segment)[np.asarray(sf.fitted, bool)])]
    segments = [_segment(sf, s, n, area_cm2, delta_E_V) for s in segs]
    notes = [] if kind != "solution" else [SOLUTION_NOTE]
    if sf.cdl_uF == 0.0 and sf.cdl_err_uF == 0.0:
        notes.append(NO_CDL_NOTE)
    rec |= {"available": True, "reason": None, "notes": notes, "segments": segments}
    fwd, back = pair(segments)
    rec["fwd_segment"] = None if fwd is None else fwd["segment"]
    rec["back_segment"] = None if back is None else back["segment"]
    if back is not None and fwd["Q_meas_C"] != 0:
        rec["Q_back_over_fwd"] = abs(back["Q_meas_C"] / fwd["Q_meas_C"])
    else:
        rec["Q_back_over_fwd"] = None
    if gamma_model is not None and segments:
        rec["coherence"] = coherence(segments[0], gamma_model)
    return rec


def report(
    model,
    electrode: Electrode,
    outcome,
    waveforms: Waveform | Sequence[Waveform | None] | None = None,
    *,
    delta_E_V: float = DELTA_E_V,
) -> dict:
    """Peak charge of every sweep of a fit (fit.FitOutcome), as a JSON-ready dict.

    `model` is the model the fit started from (fitted values come from outcome.values),
    `waveforms` one per sweep in outcome.sweeps' order, or one for all (a sweep without
    one is refused: its arrays cannot tell a ramp from a staircase). A fit-wide refusal
    gives available False and its reason; a sweep's own refusal is on that sweep.
    """
    from .fit import _model  # a network file is read as the model it is

    model = _model(model)
    if not (math.isfinite(delta_E_V) and delta_E_V > 0):
        raise ValueError("delta_E_V must be a positive number of volts")
    kind = _kind(model)
    head = {"method": METHOD, "source": SOURCE, "delta_E_V": float(delta_E_V), "kind": kind}
    why = _refusal(model, outcome)
    if why is not None or not outcome.sweeps:
        return {**head, "available": False, "reason": why or REFUSALS["ca"], "sweeps": []}
    if waveforms is None or isinstance(waveforms, Waveform):
        waves = [waveforms] * len(outcome.sweeps)
    else:
        waves = list(waveforms)
        if len(waves) != len(outcome.sweeps):
            raise ValueError("one waveform per fitted sweep, or one for all")
    values = outcome.values or {}
    area = _area_cm2(electrode, values)
    n = gamma_model = None
    if kind != "solution":
        n = int(sum(c.n for c in model.couples))
        gamma_model = float(values.get("S.Gamma", model.Gamma_mol_cm2))
    sweeps = [_sweep(sf, w, model, kind, n, area, gamma_model, delta_E_V)
              for sf, w in zip(outcome.sweeps, waves)]  # fmt: skip
    out = {
        **head,
        "available": any(s["available"] for s in sweeps),
        "reason": None if any(s["available"] for s in sweeps) else sweeps[0]["reason"],
        "n": n,
        "area_cm2": area,
        "Gamma_model_mol_cm2": gamma_model,
        "sweeps": sweeps,
    }
    series = gamma_series(out)
    if series:
        out["series"] = series
        out["series_note"] = SERIES_NOTE
    return out


def report_or_reason(model, electrode: Electrode, outcome, waveforms=None) -> dict:
    """report(), or, if the read-out itself fails, a record saying why: a fitted result is
    never lost to its post-processing (the CLI, the API and the app call this)."""
    try:
        return report(model, electrode, outcome, waveforms)
    except Exception as exc:  # post-processing only: the fit's own results stand
        return {"method": METHOD, "source": SOURCE, "available": False,
                "reason": f"failed: {type(exc).__name__}: {exc}", "sweeps": []}  # fmt: skip


def gamma_series(rep: dict) -> list[dict]:
    """Γ_Q against scan rate (ascending v) over the sweeps that have one; [] with fewer
    than two. Data only: the plateau is read by eye, nothing is fitted."""
    rows = []
    for s in rep.get("sweeps", []):
        if not s.get("available") or not s["segments"]:
            continue
        fwd, back = pair(s["segments"])
        if fwd["Gamma_Q_mol_cm2"] is None:
            continue
        rows.append({
            "file": s["file"], "scan_rate_V_s": s["scan_rate_V_s"],
            "Gamma_Q_fwd_mol_cm2": fwd["Gamma_Q_mol_cm2"],
            "Gamma_Q_back_mol_cm2": None if back is None else back["Gamma_Q_mol_cm2"],
            "Gamma_Q_over_model": s.get("coherence", {}).get("Gamma_Q_over_model"),
        })  # fmt: skip
    rows.sort(key=lambda r: r["scan_rate_V_s"])
    return rows if len(rows) >= 2 else []


def csv_columns(rep: dict, index: int = 0) -> dict:
    """results.csv columns of one sweep (fwd and back as `pair` reads them):
    `peak_charge` is "ok" or the refusal; absent numbers are NaN."""
    sweeps = rep.get("sweeps") or []
    s = sweeps[index] if index < len(sweeps) else None
    if s is None or not s["available"]:
        reason = rep.get("reason") if s is None else s["reason"]
        return {"peak_charge": reason or REFUSALS["not_kept"]}
    nan = math.nan
    out: dict = {"peak_charge": "ok"}
    for tag, seg in zip(("fwd", "back"), pair(s["segments"])):

        def get(k, seg=seg):
            return nan if seg is None or seg[k] is None else seg[k]

        out[f"Q_{tag}_C"] = get("Q_meas_C")
        out[f"Q_mod_{tag}_C"] = get("Q_mod_C")
        out[f"dQ_{tag}_limits_C"] = get("dQ_limits_C")
        out[f"Gamma_Q_{tag}_mol_cm2"] = get("Gamma_Q_mol_cm2")
        out[f"N_{tag}_mol"] = get("N_mol")
    out["Q_back_over_fwd"] = nan if s["Q_back_over_fwd"] is None else s["Q_back_over_fwd"]
    coh = s.get("coherence")
    out["Gamma_Q_over_model"] = nan if coh is None else coh["Gamma_Q_over_model"]
    out["peak_charge_check"] = "" if coh is None else coh["verdict"]
    if s["notes"]:
        out["peak_charge"] = "ok; " + "; ".join(s["notes"])
    return out
