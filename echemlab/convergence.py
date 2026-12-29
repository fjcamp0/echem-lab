"""
convergence.py — has a run stopped moving? Rerun finer and say what moved.

A run can be plausible and unresolved with no warning: on the wide n·E window of
tests/test_numerics.py (±1 V, ψ = 10) the native core at the Fast preset (rtol 1e-6) moves
the reverse peak by 0.3 % and the whole curve by tens of per cent when rerun finer (1.x's
Soft Potato at that rtol read ΔE_p = 1.0 mV instead of 59.85). So the app exposes presets
(params.NUMERICS_PRESETS), not free numbers, and this check: it reruns at
Numerics.refined() (rtol ÷ 100, not below params.RTOL_FLOOR; mesh twice as fine, up to 8)
and reports how much the whole curve and the peak descriptors move.

It is a **resolution** check, not an accuracy check: it says whether a finer run
changes the result, not whether the result is right. Kätelhön & Compton (Analyst 2015,
Fig. 2, p. 2596) show errors against theory (and the spread of the molecule count, eq. 19)
that level off, or grow up to threefold, as ΔX(X = 0) is refined past 10⁻⁷ with ω and Δθ
held (read off the plot; the text does not comment). Nor does agreement with an
experiment show convergence: in Dragu & Buda (Rev. Roum. Chim. 2007, Table 5, p. 583) the
coarsest time grid puts the peak current 0.3 % from the measured one, the converged grid
3.2 %.

Where it runs: Simulate's expander, on request; the end of every fit (fit.fit_sweeps
with resolution_check=True: each dataset once more at refined(), with the best-fit
parameters). Its result, or the explicit absence of one, is the `numerics.convergence`
block of every manifest (provenance.manifest).

Coverage (coverage()): solution models (Chemistry, MechanismSpec) on every technique the
core runs, pulses on the whole curve only; mixed models partly (the solution side is
refined, the layer's rows keep their own fixed rtol and a film's grid is not refined);
surface models not at all (surface.simulate takes no Numerics: a refined rerun repeats
the same run).

Inputs:  a simulate(numerics) -> SimResult callable, the numerics in use, the waveform.
Outputs: a DataFrame, one row per quantity: value, refined value, change, within tolerance;
         record() / fit_record() / not_checked() turn results into manifest blocks.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .params import Numerics, Waveform, numerics_record
from .series import peaks

# "Converged" thresholds: a change below these does not alter a reading a user would
# report (potentials are quoted to 1 mV, currents to 3 significant figures).
TOL_POTENTIAL_V = 1e-4  # 0.1 mV
TOL_RELATIVE = 1e-3  # 0.1 %

# The manifest's words for what the check is and what it is not.
RESOLUTION_NOTE = (
    "A resolution check: the run repeated at refined numerics (rtol ÷ 100, mesh twice as "
    "fine). It says whether a finer run changes the result, not whether the result or the "
    "model is right (Kätelhön & Compton, Analyst 2015)."
)
SURFACE_NOT_COVERED = (
    "surface.simulate integrates a surface model at its own fixed tolerances and takes no "
    "Numerics, so a rerun at refined numerics would repeat the same run"
)
MIXED_SCOPE = (
    "partial: the solution side (its rtol and mesh) is refined; the layer's own rows keep "
    "their fixed rtol (mixed.MIXED_LAYER_RTOL, or the phase law's) and a film's grid is "
    "not refined"
)
CLOSED_FORM = "a closed-form fit (Cottrell): no discretisation to refine"


def _row(quantity: str, a: float, b: float, potential: bool) -> dict:
    """One comparison: absolute change in mV for potentials, relative in % otherwise."""
    found = math.isfinite(a), math.isfinite(b)
    if not any(found):  # absent in both runs (an LSV, a plateau): nothing to compare
        return dict(quantity=quantity, value=a, refined=b, change=math.nan, unit="",
                    converged=None)  # fmt: skip
    if not all(found):  # a peak one run finds and the other does not: not converged
        return dict(quantity=quantity, value=a, refined=b, change=math.nan, unit="",
                    converged=False)  # fmt: skip
    if potential:
        change, ok = (b - a) * 1e3, abs(b - a) <= TOL_POTENTIAL_V
        return dict(quantity=quantity, value=a, refined=b, change=change, unit="mV",
                    converged=ok)  # fmt: skip
    rel = abs(b - a) / abs(b) if b else math.inf
    return dict(quantity=quantity, value=a, refined=b, change=100 * rel, unit="%",
                converged=rel <= TOL_RELATIVE)  # fmt: skip


def finer_than(numerics: Numerics) -> Numerics:
    """numerics.refined(), refused when it is numerics itself (both limits reached: a run
    checked against itself says nothing)."""
    numerics.validate()
    finer = numerics.refined()
    if finer == numerics:
        raise ValueError("these numerics are already the finest allowed: nothing finer to check")
    return finer


def compare(run, finer, wave: Waveform, baseline: str) -> pd.DataFrame:
    """The table of check(), from two runs already made (time, potential, current each):
    `run` at the numerics in use, `finer` at refined(); baseline as series.peaks. The
    whole-curve row is max |Δi| over every output time, t = 0 included, divided by max |i|
    of the finer run over every time, t = 0 included: on a non-rest start (no R_u) i(0) is
    the step's spike and usually sets that scale, which makes the row more lenient on the
    later curve than a peak-scaled one (manual 3.7)."""
    # The whole curve, on the coarser run's times: catches a wiggle no peak reading sees.
    # t = 0 is included: the charge of the t = 0 projection onto Nernst rows is counted
    # (solution.py), so i(0) of a non-rest start converges with the rest of the curve
    # (Polcyn-Shain EE case: the row 0.0015 % on Normal). The scale is max |i| over every
    # time: where i(0) is the largest current (a non-rest start) the row is more lenient
    # than with t = 0 left out (a CV at 1 V/s starting 130 mV negative of E0 with only Ox
    # present: the row reads 0.0073 % with t = 0 in the scale, 0.020 % with the scale taken
    # after t = 0).
    t, i = np.asarray(run.time, float), np.asarray(run.current, float)
    i_fine = np.interp(t, np.asarray(finer.time, float), np.asarray(finer.current, float))
    scale = float(np.max(np.abs(i_fine))) or 1.0
    worst = float(np.max(np.abs(i - i_fine))) / scale
    rows = [dict(quantity="Whole curve, max |Δi| / max |i|", value=math.nan, refined=math.nan,
                 change=100 * worst, unit="%", converged=worst <= TOL_RELATIVE)]  # fmt: skip
    if wave.technique in ("CV", "LSV") and not wave.is_pulse:  # a pulse: the whole curve only
        p = [peaks(np.asarray(r.time, float), np.asarray(r.potential, float),
                   np.asarray(r.current, float), wave, baseline)
             for r in (run, finer)]  # fmt: skip
        rows += [
            _row("i_p forward (A)", p[0]["ip_f_A"], p[1]["ip_f_A"], potential=False),
            _row("E_p forward (V)", p[0]["Ep_f_V"], p[1]["Ep_f_V"], potential=True),
        ]
        if wave.technique == "CV":
            rows += [
                _row("i_p reverse (A)", p[0]["ip_r_A"], p[1]["ip_r_A"], potential=False),
                _row("ΔE_p (V)", p[0]["dEp_V"], p[1]["dEp_V"], potential=True),
            ]
    return pd.DataFrame(rows)


def check(
    simulate: Callable[[Numerics], object], numerics: Numerics, wave: Waveform, baseline: str
) -> pd.DataFrame:
    """Compare a run at `numerics` with one at numerics.refined(); baseline as series.peaks."""
    finer = finer_than(numerics)
    return compare(simulate(numerics), simulate(finer), wave, baseline)


def converged(table: pd.DataFrame) -> bool:
    """True when every comparable quantity moved less than its tolerance."""
    flags = [c for c in table["converged"] if c is not None]
    return bool(flags) and all(flags)


def coverage(model) -> tuple[bool, str | None]:
    """(covered, note) for a model: (False, why) where a refined rerun would say nothing,
    (True, scope) where it refines part of the run only, (True, None) where it refines all."""
    from .mixed import MixedModel  # lazily: mixed imports half the package
    from .surface import SurfaceModel

    if isinstance(model, SurfaceModel):
        return False, SURFACE_NOT_COVERED
    if isinstance(model, MixedModel):
        return True, MIXED_SCOPE
    return True, None


def _json_number(x) -> float | None:
    """A float for JSON; NaN (a quantity absent in a run) as null, which strict JSON has."""
    x = float(x)
    return x if math.isfinite(x) else None


def table_record(table: pd.DataFrame) -> list[dict]:
    """The check's table as manifest rows: quantity, value, refined, change, unit,
    converged (null where the quantity is absent in both runs)."""
    out = []
    for r in table.to_dict("records"):
        c = r.get("converged")
        out.append({
            "quantity": str(r["quantity"]),
            "value": _json_number(r["value"]),
            "refined": _json_number(r["refined"]),
            "change": _json_number(r["change"]),
            "unit": str(r["unit"]),
            "converged": None if c is None or (isinstance(c, float) and math.isnan(c))
            else bool(c),
        })  # fmt: skip
    return out


def _stamp() -> dict:
    """Who checked, and when: echem-lab's version and the UTC time."""
    from . import __version__

    return {
        "echem-lab": __version__,
        "checked_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def _common(numerics: Numerics) -> dict:
    """What every checked block holds: kind, note, refined numerics, tolerances."""
    finer = numerics.refined()
    rec = numerics_record(finer)
    return {
        "checked": True,
        "check": "resolution",
        "note": RESOLUTION_NOTE,
        # the engine and equilibrium are the run's own (its numerics block): only these move
        "refined_numerics": {k: rec[k] for k in ("preset", "rtol", "mesh_refine")},
        "tolerances": {
            "potential_mV": TOL_POTENTIAL_V * 1e3,
            "relative_percent": TOL_RELATIVE * 100,
        },  # fmt: skip
    }


def verdict(ok: bool) -> str:
    """The verdict's words."""
    return "converged" if ok else "not converged"


def fingerprint(model, electrode, wave, numerics: Numerics) -> str:
    """SHA-256 of the run's inputs (their reprs): what binds a check to the run it checked,
    so provenance.manifest can refuse a block of other inputs."""
    text = repr((model, electrode, wave, numerics))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def record(table: pd.DataFrame, numerics: Numerics, scope: str | None = None,
           inputs: str | None = None) -> dict:  # fmt: skip
    """The `numerics.convergence` block of a simulation checked at `numerics`; `inputs`, the
    run's fingerprint(), when known (a manifest of other inputs then drops the block)."""
    ok = converged(table)
    out = {**_common(numerics), "table": table_record(table), "converged": ok,
           "verdict": verdict(ok)}  # fmt: skip
    if scope:
        out["scope"] = scope
    if inputs:
        out["inputs_sha256"] = inputs
    return out | _stamp()


def fit_record(datasets: list[tuple[str, pd.DataFrame]], numerics: Numerics,
               seconds: float | None = None, scope: str | None = None) -> dict:  # fmt: skip
    """The block of a fit: each dataset rerun once at refined() with the best-fit
    parameters (N runs, not a refit), its table and verdict, and the global verdict."""
    rows = [{"dataset": name, "converged": converged(t), "verdict": verdict(converged(t)),
             "table": table_record(t)} for name, t in datasets]  # fmt: skip
    ok = bool(rows) and all(r["converged"] for r in rows)
    out = {**_common(numerics), "parameters": "best fit", "datasets": rows,
           "converged": ok, "verdict": verdict(ok)}  # fmt: skip
    if scope:
        out["scope"] = scope
    if seconds is not None:
        out["seconds"] = round(float(seconds), 3)  # the refined reruns' wall time
    return out | _stamp()


def not_checked(reason: str, turned_off: bool = False) -> dict:
    """The block of a result with no check: said, not left out."""
    return {"checked": False, "reason": reason} | ({"turned_off": True} if turned_off else {})


NOT_RUN = "no check was run for these inputs"
TURNED_OFF = "turned off for this fit (resolution check off)"
OTHER_INPUTS = "a check of other inputs was given and discarded: no check of these inputs"
