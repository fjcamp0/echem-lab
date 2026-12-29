"""Fit data tab: upload, column choice, dispatch to CV or chronoamperometry fit."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from app_parts import display as dsp
from app_parts import figures
from app_parts import restore as rs
from app_parts.about import softpotato_notice
from app_parts.common import CURRENT_UNITS
from app_parts.data import _column_index, read_file
from app_parts.fit_cv import FLOW_CV, fit_cv, interrupted_fit_notice, residual_chart, section
from app_parts.fit_pulse import fit_pulse
from app_parts.sidebar import current_numerics
from echemlab import convergence, fit, io, provenance
from echemlab.mixed import MixedModel
from echemlab.params import Electrode, Waveform
from echemlab.surface import SurfaceModel

# A fitted ±1σ is never shown as a full uncertainty. Same wording as
# the CV results (fit_cv.ERR_MEANING), plus what the Cottrell fit holds fixed.
CA_ERR_MEANING = (
    "lower bound, not a full uncertainty: 1 sigma of the Cottrell fit assuming white noise "
    "and a correct model (planar semi-infinite diffusion); the errors of n, area and "
    "concentration, held fixed, are not included"
)


def unique_name(name: str, taken: list[str]) -> str:
    """`name`, or `name (2)`, `name (3)`... when an earlier upload already has it."""
    out, k = name, 1
    while out in taken:
        k += 1
        out = f"{name} ({k})"
    return out


def fit_fingerprint(chem, electrode: Electrode) -> str:
    """What a fit result depends on, first part: model, electrode and numerics.

    tab_fit appends the column mapping and unit; fit_cv the files in use (name and bytes)
    with their edited waveforms, the background and the parameters to fit. Not every
    upload: a file left unticked or removed does not change a fit it was not in.
    repr, not ==: a builder mechanism may hold NaN, and NaN != NaN would mark every rerun
    as changed.
    """
    return repr((chem, electrode, current_numerics(chem)))


# A current outside this range, after the unit is applied, is not a lab voltammogram on a
# mm-sized electrode: most likely a wrong unit (A read as µA, or the reverse).
I_PLAUSIBLE_A = (1e-12, 1.0)
# Peak currents of files fitted together rarely differ by more than this (a scan-rate
# series over three decades of v changes a diffusion peak ~30x, a layer peak 1000x).
I_SPREAD_MAX = 1e4
# Fewer points than this cannot carry the fit: the simulation fitter's floor for a CV or
# LSV; for CA, two Cottrell parameters (D, background) plus one degree of freedom.
# pulse data: fit._prepare_pulse needs 10 data inside the programme
MIN_POINTS = {"CV": 10, "LSV": 10, "CA": 3, "NPV": 10, "DPV": 10, "SWV": 10}
# Headers that name a quantity no role may take (a NOVA CA export carries a charge
# column beside the current).
FOREIGN = {"charge": re.compile(r"charge|^q\b|\bq\s*[/(]", re.IGNORECASE)}
ROLES = ("potential", "current", "time")  # keys of `columns`, quantities of io.find_column


# |loop_orientation| below this: too little hysteresis to tell the sign (a steady-state
# S-shaped wave, noise). A tunable heuristic, not a confidence level.
LOOP_DEAD_BAND = 0.05


def loop_orientation(E: np.ndarray, i: np.ndarray) -> float | None:
    """Signed area of the i–E loop, scaled; > 0 is the usual IUPAC (anodic > 0) sense.

    Trapezoidal ∮ i dE (a left-point sum turns a pure resistor's zero loop negative)
    over the path length ∑|ΔE|/2 and a robust current scale, so it does not grow with the
    number of cycles. Charging current has the sign of dE/dt
    and the oxidation trace usually lies above the return trace, so the loop runs
    positive in IUPAC currents and negative in cathodic-positive ones. Nucleation and
    inductive adsorption loops can reverse it on genuine data: a hint, never a block.
    None when the scan does not return to its start (an LSV, a cut scan), where an
    offset alone would set the sign.
    """
    E, i = np.asarray(E, float), np.asarray(i, float)
    span = float(np.ptp(E))
    if span <= 0 or abs(E[-1] - E[0]) > 0.05 * span:
        return None
    scale = float(np.percentile(np.abs(i), 95))
    path = float(np.sum(np.abs(np.diff(E))))
    if scale <= 0 or path <= 0:
        return None
    area = float(np.sum((i[1:] + i[:-1]) / 2 * np.diff(E)))
    return area / (scale * path / 2)


def check_files(
    files: list, first_cols: list, columns: dict, technique: str
) -> tuple[list[str], dict[str, str], list[str]]:
    """Each file read with the first file's mapping: (errors, unusable, warnings).

    Errors say the mapping does not fit a file and block every fit: a mapped column
    missing, a header naming another quantity (or a charge) or another current unit than
    the first file's. Unusable ({file: reason}) are files the mapping reads but that cannot
    be fitted: values that are not numbers, too few points, a time running backwards, a
    potential that never moves; they are left out and the rest is fitted (one stopped
    scan of a session must not block its complete ones). Warnings are checks valid data
    can fail: a current outside I_PLAUSIBLE_A, peak currents spread over more than
    I_SPREAD_MAX, the current polarity. Every message names its file.
    """
    errors, unusable, warnings, peaks, loops = [], {}, [], {}, {}
    first = files[0][0]
    for name, _, df in files:
        cols = list(df.columns)
        bad, weak = [], []
        for role in ROLES:
            k = columns[role]
            if k is None:
                continue
            if k >= len(cols):
                bad.append(f"has {len(cols)} columns; the {role} is column {k + 1} "
                           f"('{first_cols[k]}' in {first})")  # fmt: skip
                continue
            here, there = str(cols[k]), str(first_cols[k])
            other = [q for q in ROLES if q != role and io.find_column([here], q) == 0]
            other += [q for q, rx in FOREIGN.items() if rx.search(here)]
            if here != there and other and io.find_column([here], role) is None:
                bad.append(f"column {k + 1} is '{here}' here (a {other[0]}), "
                           f"'{there}' in {first}")  # fmt: skip
                continue
            if role == "current":
                # Against the first file's header, not the chosen unit: the user may
                # override a wrong header, but one unit then applies to every file.
                found, ref = io.detect_current_unit(here), io.detect_current_unit(there)
                if found and ref and found != ref:
                    bad.append(f"its current column '{here}' is in {found}, {first}'s in "
                               f"{ref}; one unit ({columns['unit']}) reads every file")  # fmt: skip
            values = pd.to_numeric(df.iloc[:, k], errors="coerce").to_numpy(float)
            finite = np.isfinite(values)
            least = MIN_POINTS.get(technique, 10)
            if not finite.all():
                weak.append(f"column '{here}' has {int((~finite).sum())} values that are not "
                            "numbers")  # fmt: skip
            elif finite.sum() < least:
                weak.append(f"has {int(finite.sum())} points; a fit needs at least {least}")
            elif role == "time" and np.any(np.diff(values) < 0):
                weak.append(f"its time column '{here}' runs backwards: is it the time?")
            elif role == "potential" and np.ptp(values) < 1e-3:
                weak.append(f"its potential column '{here}' does not move: is it the potential?")
            elif role == "current":
                peaks[name] = float(np.max(np.abs(values))) * CURRENT_UNITS[columns["unit"]]
        errors += [f"{name}: {b}." for b in bad]
        if weak and not bad:
            unusable[name] = "; ".join(dict.fromkeys(weak))  # one point count per file
            peaks.pop(name, None)
        if not bad and not weak and technique == "CV" and columns["potential"] is not None:
            E = df.iloc[:, columns["potential"]].to_numpy(float)
            score = loop_orientation(E, df.iloc[:, columns["current"]].to_numpy(float))
            if score is not None and abs(score) >= LOOP_DEAD_BAND:
                loops[name] = score
    lo, hi = I_PLAUSIBLE_A
    for name, peak in peaks.items():
        if not lo <= peak <= hi:
            warnings.append(f"{name}: largest |I| = {peak:.3g} A, an unusual magnitude "
                            f"(outside {lo:g}–{hi:g} A): check that the current unit "
                            f"({columns['unit']}) is right.")  # fmt: skip
    if len(peaks) > 1:
        big, small = max(peaks, key=peaks.get), min(peaks, key=peaks.get)
        if peaks[small] > 0 and peaks[big] / peaks[small] > I_SPREAD_MAX:
            warnings.append(f"Largest |I| ranges from {peaks[small]:.3g} A ({small}) to "
                            f"{peaks[big]:.3g} A ({big}): are all these files in the same "
                            "unit?")  # fmt: skip
    # Polarity: a warning only, never a sign flip.
    pos = [n for n, v in loops.items() if v > 0]
    neg = [n for n, v in loops.items() if v < 0]
    if pos and neg:
        warnings.append(
            "The i–E loop runs one way in " + ", ".join(pos) + " and the other way in "
            + ", ".join(neg) + ": check that every file writes anodic currents with the "
            "same sign. Nucleation or adsorption loops can also do this on genuine data."
        )  # fmt: skip
    elif neg:
        warnings.append(
            "The i–E loop of " + ", ".join(neg) + " runs the way cathodic-positive "
            "currents do. The model is IUPAC (anodic > 0): if the instrument writes "
            "cathodic currents positive, the fit will not match."
        )  # fmt: skip
    return errors, unusable, warnings


# A synthetic series to try the tab on, shipped with the repository.
EXAMPLE_DIR = Path(__file__).resolve().parents[1] / "examples" / "synthetic_scan_rate_series"
EXAMPLE_KEY = "fit_example"  # session key: True while the example stands in for an upload
# Recorded in every dataset record of the example, so a manifest can never pass it off as
# a measurement.
EXAMPLE_ORIGIN = {
    "kind": "synthetic example, not measured",
    "folder": "examples/synthetic_scan_rate_series",
    "generator": "examples/make_synthetic_series.py (echem-lab's own engine)",
    "true_values": "examples/synthetic_scan_rate_series/README.md",
}


def example_uploads() -> list[tuple[str, bytes]]:
    """(name, bytes) of every file of the synthetic scan-rate series, by name."""
    return [(p.name, p.read_bytes()) for p in sorted(EXAMPLE_DIR.glob("*.txt"))]


def example_panel(technique: str) -> None:
    """Empty state of step 1: the button that loads the synthetic series (CVs: CV only)."""
    if technique != "CV" or not EXAMPLE_DIR.is_dir():
        return
    st.button(
        "Load the synthetic scan-rate series",
        key="fit_example_load",
        on_click=lambda: st.session_state.update({EXAMPLE_KEY: True}),
        help="Five CVs simulated by echem-lab itself, 20–500 mV/s, with noise and a "
        "capacitive current: not measured data. Their true values are in "
        "examples/synthetic_scan_rate_series/README.md.",
    )


# A layer's CA and chronocoulometry run in Simulate only. The app fits a step by
# Cottrell's line, a solution model's closed form; a layer's step has no such line.
LAYER_STEP_FIT = (
    "Fitting a potential step (CA or chronocoulometry) is offered for solution models only "
    "(Cottrell's line). A surface or mixed model's step runs in Simulate; to fit this "
    "model, choose CV, LSV or a staircase in the sidebar's Technique."
)


def tab_fit(chem, electrode: Electrode, wave: Waveform, missing: str | None = None) -> None:
    """Upload one or more measured curves and fit the model to all of them at once.

    Numbered steps, none of them a gate the user has to
    open: 1 Data (files, optional blanks, the working plot), 2 Diagnose (optional), 3 What
    to fit (segments, a window per segment), 4 Fit, 5 Results (fit_cv.show_cv_fit).
    Chronoamperometry keeps its shorter path: 1 Data, 2 Fit (Cottrell), 3 Results.

    chem None: the model is incomplete or invalid, `missing` says why. Steps 1-2 run
    on the data alone; the fitting steps are blocked with that reason. No fit fingerprint
    is built then (it is the model's), so no earlier fit can pass for current.
    """
    st.session_state["fit_inputs"] = None if chem is None else fit_fingerprint(chem, electrode)
    st.session_state[FLOW_CV] = False  # set again by fit_cv when it draws step 4
    # a fit a previous run left unfinished is reported whatever this run shows
    interrupted_fit_notice()
    if chem is None:
        shared = "the model's constants"
    elif isinstance(chem, SurfaceModel):
        shared = "Γ_T, E⁰′, k_s, α and the regime's other constants"
    elif isinstance(chem, MixedModel):
        shared = "the layer's, the solution's and the exchanges' constants (and R_u)"
    else:
        shared = "k⁰, α, D, E⁰′ and k_chem"
    if chem is None:
        st.info(f"Complete the model to fit: {missing or 'the model is incomplete'}. "
                "Meanwhile the data, blanks, working plot and peak diagnostics (steps 1 "
                "and 2) work without it.")  # fmt: skip
    if wave.technique == "CA" and isinstance(chem, (SurfaceModel, MixedModel)):
        st.info(LAYER_STEP_FIT)
        return
    head = st.empty()
    section(head, 1, "Data", "todo", "upload the measured curves")
    st.caption(
        "Upload one file, or several measured on the **same system** (e.g. a scan-rate "
        f"series): {shared} are shared by all of them, C_dl is fitted per "
        "file. The sidebar gives the starting values and fixes everything not fitted."
    )
    ups = st.file_uploader(
        "Measured curves (.txt, .csv, .dat, PalmSens .pssession, DropView .exp)",
        type=["txt", "csv", "dat", "pssession", "exp"],
        accept_multiple_files=True,
    )
    origin = None
    if ups:
        st.session_state.pop(EXAMPLE_KEY, None)  # an upload replaces the example
        uploads = [(up.name, up.getvalue()) for up in ups]
        rs.reattach("data", uploads)  # a loaded session's files: missing or different
    elif st.session_state.get(EXAMPLE_KEY) and wave.technique == "CV":
        uploads, origin = example_uploads(), EXAMPLE_ORIGIN
        c1, c2 = st.columns([4, 1])
        c1.info(
            "**Synthetic example, not measured data**: five CVs of one quasi-reversible "
            "couple simulated by echem-lab (k⁰ = 3.0 × 10⁻³ cm/s, D = 6.5 × 10⁻⁶ cm²/s, "
            "E⁰′ = 0.22 V; 1 mM on 7.07 mm²), with 1 % noise and a capacitive current. "
            "Every manifest marks these files as synthetic. To fit k⁰, choose "
            "Butler–Volmer kinetics in the sidebar."
        )
        c2.button("Remove the example", key="fit_example_drop",
                  on_click=lambda: st.session_state.pop(EXAMPLE_KEY, None))  # fmt: skip
    else:
        rs.reattach("data", [])  # lists the files a loaded session still waits for
        example_panel(wave.technique)
        return
    files, skipped = [], []
    wanted = ({"CA"} if wave.technique == "CA" else {wave.technique} if wave.is_pulse
              else {"CV", "LSV"})  # fmt: skip
    for up_name, raw in uploads:
        try:
            tables = read_file(up_name, raw)
        except ValueError as exc:
            st.error(f"{up_name}: {exc}")
            continue
        for name, df in tables:
            technique = df.attrs.get("technique")
            if technique is not None and technique not in wanted:
                skipped.append(f"{name} ({technique})")
                continue
            if origin is not None:
                # read_file hands out a copy: the attribute stays on this run's table
                df.attrs["origin"] = origin
            # The name is the file's identity in every table, plot and record: a second
            # upload with the same name (same file from two folders, or a re-export) gets a
            # suffix instead of silently replacing the first one's data.
            files.append((unique_name(name, [f[0] for f in files]), raw, df))
    if skipped:
        st.caption(f"Not a {wave.technique} measurement, left out: " + "; ".join(skipped))
    if not files:
        section(head, 1, "Data", "blocked", "no file could be read as a "
                f"{wave.technique}")  # fmt: skip
        return

    # Column choice comes from the first file and is applied by position to all,
    # since a series from one instrument shares its export format.
    first = files[0][2]
    cols = list(first.columns)
    with st.expander(f"Columns (from {files[0][0]})", expanded=len(files) == 1):
        st.dataframe(first.head(), width="stretch")
        c1, c2, c3, c4 = st.columns(4)
        # Defaults by name ("Potential (V)", "WE(1).Current (A)", "Time (s)"), so an
        # export with time first is not read with time as the potential.
        # Keyed: kept while the data are gone, saved and restored with a session; a
        # loaded fit.yaml's mapping (by position) or session's (by name) comes in first.
        rs.apply_columns(cols, ca=wave.technique == "CA")
        t_default = _column_index(cols, "time", 0)
        if wave.technique == "CA":
            t_name = rs.choice(c1, "Time column (s)", cols, "fit_col_time", t_default)
            t_idx = cols.index(t_name)
            e_idx = None
        else:
            e_name = rs.choice(c1, "Potential column (V)", cols, "fit_col_potential",
                               _column_index(cols, "potential", 0))  # fmt: skip
            e_idx = cols.index(e_name)
            # Off for a session: PSTrace 5.9 writes nominal times (palmsens.RATE_MISMATCH), so
            # the fit rebuilds time from the potential and the table's scan rate.
            has_time = re.search(r"time", str(cols[t_default]), re.IGNORECASE) and not (
                first.attrs.get("meta")
            )
            t_name = rs.choice(c3, "Time column (optional)", ["—"] + cols, "fit_col_time",
                               t_default + 1 if has_time else 0)  # fmt: skip
            t_idx = None if t_name == "—" else cols.index(t_name)
        i_name = rs.choice(c2, "Current column", cols, "fit_col_current",
                           _column_index(cols, "current", 1))  # fmt: skip
        i_idx = cols.index(i_name)
    # Outside the expander: a wrong unit scales every fitted value, so it must stay visible.
    detected = io.detect_current_unit(i_name)
    units = list(CURRENT_UNITS)
    unit = rs.choice(
        st, f"Current unit of '{i_name}'", units, "fit_unit",
        units.index(detected) if detected else 0,
        help="Detected from the column name." if detected else "Not in the column name: check it.",
    )  # fmt: skip
    if not detected:
        st.warning(f"The unit of '{i_name}' is not in its name: check that {unit} is right.")
    columns = {"potential": e_idx, "current": i_idx, "time": t_idx, "unit": unit}
    # What a saved session keeps: the columns by name, so another export order still maps
    st.session_state[rs.COLUMNS_NOW] = {
        "potential": None if e_idx is None else str(cols[e_idx]),
        "current": str(cols[i_idx]),
        "time": None if t_idx is None else str(cols[t_idx]),
        "unit": unit,
    }
    # The column mapping and unit shape every number the fit returns.
    if chem is not None:
        st.session_state["fit_inputs"] += repr(columns)

    def arrays(df: pd.DataFrame):
        if df.shape[1] <= max(i for i in (e_idx, i_idx, t_idx) if i is not None):
            raise ValueError("has fewer columns than the first file")
        E = df.iloc[:, e_idx].to_numpy() if e_idx is not None else None
        t = df.iloc[:, t_idx].to_numpy() if t_idx is not None else None
        return E, df.iloc[:, i_idx].to_numpy() * CURRENT_UNITS[unit], t

    # Each file against the first one's mapping, before any fit.
    errors, unusable, warnings = check_files(files, cols, columns, wave.technique)
    for w in warnings:
        st.warning(w)
    if errors:
        for e in errors:
            st.error(e)
        st.info("Fix or remove the files named above: nothing is fitted until every file "
                "reads with the same mapping.")  # fmt: skip
        section(head, 1, "Data", "blocked", "the files do not read with one column mapping")
        return
    for name, why in unusable.items():
        st.error(f"{name}: {why}" + "." * (not why.endswith("?")) + " Left out of the fit.")
    files = [f for f in files if f[0] not in unusable]
    if not files:
        section(head, 1, "Data", "blocked", "no usable file")
        return
    n = len(files)
    section(head, 1, "Data", "done", f"{n} file{'s' * (n > 1)} · current in {unit}"
            + " · synthetic example" * (origin is not None))  # fmt: skip

    if wave.technique == "CA":
        if chem is None:
            section(st, 2, "Fit (Cottrell)", "blocked", missing or "the model is incomplete")
            return
        fit_ca(files, arrays, chem, electrode, wave, columns)
    elif wave.is_pulse:  # its own steps 2-4, results by show_cv_fit
        fit_pulse(files, arrays, chem, electrode, wave, columns, missing=missing)
    else:
        fit_cv(files, arrays, chem, electrode, wave, columns, head=head, missing=missing)


def fit_ca(files, arrays, chem, electrode, wave, columns) -> None:
    """Cottrell fit, one D per file: steps 2 (Fit) and 3 (Results) of the CA path."""
    section(st, 2, "Fit (Cottrell)", "done",
            f"ready: one D per file, n, area and concentration from the sidebar · current "
            f"read in {columns['unit']}")  # fmt: skip
    if not st.button("Fit Cottrell", type="primary"):
        return
    rows, records, resid = [], [], []
    for name, raw, df in files:
        try:
            _, i, t = arrays(df)
            out = fit.fit_cottrell_transient(t, i, chem, electrode)
        except (ValueError, RuntimeError) as exc:  # RuntimeError: the fit did not converge
            st.error(f"{name}: {exc}")
            continue
        # The fit runs on |I| (t > 0): its residual is |I| measured minus the fitted |I|.
        keep = np.isfinite(out.simulated_current)
        resid.append(pd.DataFrame({
            "file": name, "time_s": np.asarray(t, float)[keep],
            "residual_A": np.abs(np.asarray(i, float))[keep] - out.simulated_current[keep],
        }))  # fmt: skip
        rows.append(
            {
                "file": name,
                "D (cm²/s)": f"{out.values['D_cm2_s']:.4g}",
                "±1σ (lower bound)": f"{out.errors['D_cm2_s']:.2g}",
                "R²": f"{out.r2:.5f}",
            }
        )
        records.append(
            provenance.dataset_record(
                name,
                raw,
                columns=columns,
                fit=out.values,
                errors_1sigma=out.errors,
                r2=out.r2,
                **({"instrument": df.attrs["meta"]} if df.attrs.get("meta") else {}),
                **({"origin": df.attrs["origin"]} if df.attrs.get("origin") else {}),
            )  # fmt: skip
        )
    if not rows:
        return
    section(st, 3, "Results", "done", f"{len(rows)} of {len(files)} files fitted")
    st.table(pd.DataFrame(rows))
    st.caption("±1σ: " + CA_ERR_MEANING + ".")
    frame = pd.concat(resid, ignore_index=True).reset_index(names="idx")
    # magnitudes: the display sign does not apply
    frame, unit = dsp.scaled_currents(frame, ["residual_A"], dsp.settings(), signed=False)
    names, y_title = [r["file"] for r in rows], f"(|I|_meas − |I|_fit) / {unit}"
    st.altair_chart(residual_chart(frame, "time_s", "t / s", "residual_A", y_title, names),
                    width="stretch")  # fmt: skip
    st.caption(
        "Residuals of the Cottrell fit, |I| measured − |I| fitted (the fit runs on |I|). "
        "A trend at short times is charging or uncompensated resistance; at long times, "
        "convection or an edge (non-planar) contribution."
    )
    man = provenance.manifest(
        chem,
        electrode,
        wave,
        kind="fit",
        datasets=records,
        fit={"method": "Cottrell", "errors_1sigma_meaning": CA_ERR_MEANING},
        display=dsp.display_record(residual=unit),
        ran="native",  # echem-lab's own Cottrell fit (analytical.fit_cottrell)
        check=convergence.not_checked(f"not checked: {convergence.CLOSED_FORM}"),
    )
    man = provenance.redact(man)  # the files' whitelist, as the Fit data manifest
    c1, c2 = st.columns(2)
    c1.download_button(
        "Fit manifest (JSON)",
        json.dumps(man, indent=2, ensure_ascii=False),
        "fit_manifest.json",
        "application/json",
    )
    figures.download(c2, "Residuals figure",
                     figures.residual_figure,
                     (frame, "time_s", "t / s", "residual_A", y_title, names),
                     "cottrell_residuals", man["display"], key="fig_ca_residuals")  # fmt: skip
    # Soft Potato's notice only under a result it computed (none here: the Cottrell fit is
    # echem-lab's own)
    softpotato_notice(provenance.cites_softpotato(man), "cottrell")
