"""CV/LSV fitting: per-file waveforms, blanks, segments to fit, global fit and its report."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, replace
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from app_parts import background_panel as bgp
from app_parts import cell_panel as cp
from app_parts import cycles_panel as cyc
from app_parts import display as dsp
from app_parts import figures
from app_parts import restore as rs
from app_parts import working_plot as wp
from app_parts.about import softpotato_notice
from app_parts.common import fixed_values, label, model_kind
from app_parts.data import read_file
from app_parts.deltaep_panel import deltaep_estimate, deltaep_kind, deltaep_report
from app_parts.peaks_panel import peak_diagnostics
from app_parts.sidebar import current_numerics
from app_parts.simulate_tab import edge_note, model_card
from app_parts.start_panel import start_panel, still_applied
from echemlab import background as bgm
from echemlab import deltaep, engine, fit, io, mixed, palmsens, peak_charge, provenance, surface
from echemlab import params as prm
from echemlab import reference as refel
from echemlab.config import FitConfig, ReadSpec
from echemlab.elements import CELL_KEYS
from echemlab.mechanism import SIMPLE_KEYS, MechanismSpec, from_chemistry
from echemlab.mixed import MixedModel
from echemlab.params import Acquisition, Chemistry, Electrode, Waveform, import_acquisition
from echemlab.surface import SurfaceModel

# The palette and dashes live in display.py (shared with Series and the figures).
FILE_PALETTE, FILE_DASHES = dsp.FILE_PALETTE, dsp.FILE_DASHES


def file_style(names: list[str]) -> dict:
    """Colour and dash encodings of the `file` field: one fixed style per file, in order.

    The domain is the file list itself, so a file keeps its style in every Fit plot drawn
    from the same list. Same field and title for both channels: one merged legend.
    """
    return dsp.trace_style("file", names, title="file")


# Readiness marks of the numbered Fit-tab steps: done, still to do,
# optional and not used, blocked, and results older than their inputs.
MARKS = {"done": ":green[✓]", "todo": ":gray[○]", "optional": ":gray[–]", "blocked": ":red[✗]",
         "stale": ":orange[⚠]"}  # fmt: skip
FLOW_CV = "fit_flow_cv"  # session key: True when this run drew the CV steps 1–4
EACH_FITS = "last_fit_each"  # `each`: {cycle: last_fit tuple} of the last fit
EACH_SHOWN = "fit_each_shown"  # the cycle whose fit step 5 shows


def section(slot, number: int, title: str, state: str, note: str = "") -> None:
    """Header of one numbered Fit-tab step: number, title, readiness mark, one-line status.

    `slot` is st, a column or an st.empty(): an empty slot drawn first and filled once the
    step's content has run lets the mark say what that content found.
    """
    slot.markdown(f"#### {number} · {title} {MARKS[state]}"
                  + (f"  \n:gray[{note}]" if note else ""))  # fmt: skip


def blocked_steps(missing: str) -> None:
    """Steps 3-5 of a CV fit that waits for the model: the reason on step 3 (and in
    tab_fit's notice at the top)."""
    for k, title in ((3, "What to fit"), (4, "Fit"), (5, "Results")):
        section(st, k, title, "blocked", missing if k == 3 else "needs a complete model")


RESID_RELATIVE = "fit_resid_relative"  # session key: residuals as % of each file's max |I|


def residual_frame(sweeps, window: tuple[float, float] | None = None) -> pd.DataFrame:
    """Measured − fitted current of every point of every file, in A with the IUPAC sign.

    Columns: idx (sample order), file, potential_V, residual_A, relative (residual over the
    file's largest measured |I| among the fitted points, the scale the fit weights each file
    by), in_window (the point was fitted). The fitted points are each sweep's own record
    (SweepFit.fitted: segments chosen, inside their windows); `window` stands in for a
    sweep without one. The whole sweep is kept: points left out were simulated but not
    fitted, and the plot shades the windows to tell them apart.
    """
    frames = []
    for sf in sweeps:
        E = np.asarray(sf.potential, float)
        meas = np.asarray(sf.measured_A, float)
        if getattr(sf, "fitted", None) is not None and window is None:
            inside = np.asarray(sf.fitted, bool)
        elif window is None:
            inside = np.ones(E.size, bool)
        else:
            inside = (E >= min(window)) & (E <= max(window))
        # fit._prepare's scale, its fallback included: an all-zero window is weighted by
        # 1 A there, so its misfit must not vanish here as NaN.
        scale = (float(np.max(np.abs(meas[inside]))) if inside.any() else 0.0) or 1.0
        resid = meas - np.asarray(sf.simulated_A, float)
        frames.append(pd.DataFrame({
            "file": sf.name, "potential_V": E, "residual_A": resid,
            "relative": resid / scale, "in_window": inside,
        }))  # fmt: skip
    return pd.concat(frames, ignore_index=True).reset_index(names="idx")


def residual_chart(
    frame: pd.DataFrame, x: str, x_title: str, y: str, y_title: str, names: list[str],
    window: tuple[float, float] | None = None,
) -> alt.Chart:  # fmt: skip
    """Residual of each file against x, its colour and dash as in the fit plot, a zero line
    and, when given, the fit window shaded (a (lo, hi) pair, or a list of them: one per
    segment window). `frame[y]` is already in display units."""
    style = file_style(names)
    # One tick format per axis on every layer, from the whole residual frame
    xa, ya = dsp.axis_kw(frame[x]), dsp.axis_kw(frame[y])
    if "in_window" in frame and not frame["in_window"].all():
        # left-out points faded, fitted ones solid, lines broken between stretches
        frame = frame.assign(run=(frame["in_window"] != frame["in_window"].shift())
                             .cumsum().astype(int))  # fmt: skip
        faded = alt.Chart(frame).mark_line(strokeWidth=1, opacity=0.25).encode(
            x=alt.X(x, title=x_title, **xa), y=alt.Y(y, title=y_title, **ya),
            color=style["color"],
            strokeDash=style["strokeDash"], order="idx:Q", detail="file:N",
        )  # fmt: skip
        frame_used = frame[frame["in_window"]]
    else:
        faded, frame_used = None, frame
    lines = (
        alt.Chart(frame_used)
        .mark_line(strokeWidth=1)
        .encode(
            x=alt.X(x, title=x_title, **xa),
            y=alt.Y(y, title=y_title, **ya),
            color=style["color"],
            strokeDash=style["strokeDash"],
            order="idx:Q",
            tooltip=["file:N", alt.Tooltip(f"{x}:Q", format=".4g"),
                     alt.Tooltip(f"{y}:Q", format=".3g")],
            **({"detail": "run:N"} if faded is not None else {}),
        )
    )  # fmt: skip
    # Same axis titles on every layer: Vega-Lite joins differing ones with commas.
    zero = (
        alt.Chart(pd.DataFrame({"zero": [0.0]}))
        .mark_rule(color="#666666")
        .encode(y=alt.Y("zero:Q", title=y_title, **ya))
    )
    layers = [zero, lines] if faded is None else [zero, faded, lines]
    bands = dsp.bands(window)
    if bands:
        band = alt.Chart(pd.DataFrame({"lo": [min(w) for w in bands],
                                       "hi": [max(w) for w in bands]}))  # fmt: skip
        band = band.mark_rect(color="#999999", opacity=0.15).encode(
            x=alt.X("lo:Q", title=x_title, **xa), x2="hi:Q"
        )
        layers.insert(0, band)
    return alt.layer(*layers).interactive()


def overlay_chart(plotted: pd.DataFrame, names: list[str], unit: str,
                  shown: dsp.Display) -> alt.LayerChart:  # fmt: skip
    """Fit overlay: measured as points, fit as lines, each file in its colour and dash;
    `plotted` is already in the display unit and sign."""
    # Measured as points, fit as lines: file identity (colour and dash) and data vs model
    # (mark) are separate channels.
    style = file_style(names)
    tooltip = ["file:N", "curve:N", alt.Tooltip("scan_rate_V_s:Q", title="v (V/s)")]
    base = alt.Chart(plotted).encode(
        x=alt.X("potential_V", title=dsp.potential_title(shown),
                **dsp.axis_kw(plotted["potential_V"])),
        y=alt.Y("current_A", title=dsp.current_title(unit, shown),
                **dsp.axis_kw(plotted["current_A"])),
        color=style["color"],
        tooltip=tooltip,
    )  # fmt: skip
    measured = base.transform_filter(alt.datum.curve == "measured").mark_point(
        size=6, filled=True, opacity=0.45
    )
    fitted = (
        base.transform_filter(alt.datum.curve == "fit")
        .mark_line()
        .encode(strokeDash=style["strokeDash"], order="idx:Q")
    )
    return alt.layer(measured, fitted).interactive()


def fitted_bands(records: list[dict]) -> list[tuple[float, float]]:
    """The distinct fit windows the records name (per segment, or the single window of records
    written before per-segment windows)."""
    out = []
    for r in records:
        wins = list((r.get("fit_windows_V") or {}).values())
        if "fit_window_V" in r:
            wins.append(r["fit_window_V"])
        for w in wins:
            pair = (float(min(w)), float(max(w)))
            if pair not in out:
                out.append(pair)
    return out


def fit_residuals(out, records: list[dict], shown: dsp.Display) -> str:
    """Residual plot under the fit plot; returns the unit it shows, for the manifest."""
    frame = residual_frame(out.sweeps)
    window = fitted_bands(records)
    rs.take(RESID_RELATIVE)
    relative = st.toggle(
        "Residuals relative to each file's largest |I|", key=RESID_RELATIVE,
        help="The fit weights each file by its own largest |I| inside the window: relative "
        "residuals put a slow scan's misfit on the same footing as a fast one's.",
    )  # fmt: skip
    if relative:
        frame["residual_shown"] = frame["relative"] * 100 * shown.sign
        unit = "% of max |I|"
        y_title = "(I_meas − I_fit) / max |I_meas| / %"
        y_title += " (cathodic positive)" * (shown.sign < 0)
    else:
        frame, unit = dsp.scaled_currents(
            frame.assign(residual_shown=frame["residual_A"]), ["residual_shown"], shown
        )
        y_title = dsp.current_title(unit, shown, symbol="(I_meas − I_fit)")
    names = [sf.name for sf in out.sweeps]
    chart = residual_chart(frame, "potential_V", dsp.potential_title(shown), "residual_shown",
                           y_title, names, window)  # fmt: skip
    st.altair_chart(chart, width="stretch")
    st.caption(
        "Residuals, measured − fit, over the whole sweep. A trend (a slope, a wave, a "
        "step at the vertex) is a model or background mismatch that the overlay and R² hide; "
        "white noise around zero is what the ±1σ assume."
        + (
            " Shaded: the fit windows; only the chosen segments' points inside them were fitted."
            if window
            else ""
        )
    )
    record = dsp.display_record(shown, residual=unit) | {"data": "fit_curves.csv"}
    figures.download(st, "Residuals figure",
                     figures.residual_figure,
                     (frame, "potential_V", dsp.potential_title(shown), "residual_shown",
                      y_title, names, window),
                     "fit_residuals", record, key="fig_fit_residuals")  # fmt: skip
    return unit


def deltaep_measured(chem, electrode: Electrode, chosen: pd.DataFrame, data: dict) -> bool:
    """k⁰ or k_s from the ΔE_p of the measured CVs: no fit, the classic quick estimate.

    True when an estimate for the current inputs is on screen (the step's readiness mark).
    """
    dk = deltaep_kind(chem, electrode)
    name_k = "k_s" if dk == "surface" else "k⁰"
    with st.expander(f"Quick estimate: {name_k} from ΔE_p (no fit)"):
        n_el = chem.couples[0].n if dk == "surface" else chem.n
        alpha = chem.couples[0].alpha if dk == "surface" else chem.alpha
        st.caption(
            f"Reads the first-cycle peak potentials of each file, then {name_k} from ΔE_p "
            f"with n = {n_el}, α = {alpha:g}"
            + ("" if dk == "surface" else ", D_Ox and D_Red")
            + f" from the sidebar and R_u = {chem.Ru_ohm:g} Ω (E - i·R_u applied to the data)."
        )
        rows = []
        for _, row in chosen.iterrows():
            _, E, i, _ = data[row["file"]]
            p = deltaep.measured_peaks(E, i, Ru_ohm=chem.Ru_ohm)
            rows.append({"file": row["file"], "v": float(row["scan rate (V/s)"]), **p})
        peaks = pd.DataFrame(rows)
        st.dataframe(peaks, hide_index=True, width="stretch")
        good = peaks[peaks["status"] == "ok"]
        if good.empty:
            st.warning("No file gave both peaks: nothing to estimate.")
            return False
        mid = float(((good["Ep_f_V"] + good["Ep_r_V"]) / 2).median())
        ref = st.number_input(
            "E_1/2 the windows are measured from (V)" if dk == "solution" else "E⁰′ (V)",
            value=round(mid, 4), format="%.4f", key="deltaep_ref",
            help="Default: median mid-point of the peaks. It equals E_1/2 only for α = 0.5; "
            "with another α the mid-point moves, so enter the value if you know it.",
        )  # fmt: skip
        signature = repr((chem, peaks.to_dict("list"), ref))
        if st.button("Estimate", key="deltaep_run"):
            parts = []
            with st.spinner("Simulating the working curve…"):
                for _, r in good.iterrows():  # each file with its own window
                    v2 = r.get("E_vertex2_V", math.nan)
                    est = deltaep_estimate(chem, [r["v"]], [r["dEp_V"]],
                                           n_el * (r["E_start_V"] - ref),
                                           n_el * (r["E_vertex_V"] - ref),
                                           n_el * (v2 - ref) if pd.notna(v2) else None)  # fmt: skip
                    parts.append(est.assign(file=r["file"]))
            est = pd.concat(parts, ignore_index=True)
            est.insert(0, "file", est.pop("file"))
            # Kept across reruns, with the inputs that made it.
            st.session_state["deltaep"] = (signature, est)
        stored = st.session_state.get("deltaep")
        if stored is None:
            return False
        if stored[0] != signature:
            st.info("Inputs changed since the last estimate: press Estimate to update it.")
            return False
        deltaep_report(chem, stored[1])
        return True


def cpe_q_label(cpe: bgm.CPE) -> str:
    """What the C_dl entry of the parameters fits when step 3 chose a CPE: its Q."""
    which = "one for every file" if cpe.share_Q else "per file"
    return f"CPE Q, {which} (µF s^(α−1))"


def search_limits(
    chem, names: list[str], is_surface: bool, electrode: Electrode, cell=None
) -> tuple[dict, str | None]:
    """Optional narrower search range per fitted shared parameter: ({name: (lo, hi)}, error).

    Only ranges that differ from the model's own table are returned, so an untouched form
    adds nothing to fit.yaml or the manifest. Every range shown is checked, untouched ones
    included: a start outside the model's table would otherwise be clamped by the fitter
    while fit.yaml and the manifest record the unclamped value. The error is
    fit.check_limits' message: a range wider than the table, or one that leaves out the
    starting value, is refused (never clamped), and the caller disables Fit and the
    fit.yaml export. `cell` (the cell's law and R_p): its keys take ranges inside
    elements.CELL_KEYS', started at the cell group's values.
    """
    # C_dl (or a CPE's Q) is projected, and a CPE's α has the fixed range [0.5, 1]
    shared = [n for n in names if n not in (fit.CAPACITANCE, bgm.ALPHA_KEY)]
    if not shared:
        return {}, None
    limits, shown = {}, {}
    with st.expander("Search ranges (optional)"):
        st.caption(
            "Each fitted parameter is searched between these limits. The defaults are the "
            "model's whole range, which is also the widest allowed; narrow one to keep the "
            "fit away from values you know are impossible. The starting value (the "
            "sidebar's) must lie inside. To fix a parameter, leave it out of *Parameters "
            "to fit*. C_dl takes no range: it is solved exactly for each file."
        )
        for name in shared:
            try:
                if name in CELL_KEYS and cell is not None:
                    _, is_log, lo, hi = CELL_KEYS[name]
                    start = cell.get(name)
                else:
                    is_log, lo, hi, start = fit.search_range(chem, name, electrode)
                    if name == "S.tau_ratio" and cell is not None and cell.law is not None:
                        # behind a law the fit narrows τ_ratio as behind a constant R_u
                        # (fit._bounds with the cell); untouched defaults must pass it
                        _, lo, hi = fit._bounds(chem, name, cell)
            except (KeyError, ValueError):
                continue  # check_limits will not see it either; fit_sweeps reports the model
            fmt = "%.3e" if is_log else "%.4g"
            c0, c1, c2 = st.columns([2, 1, 1])
            c0.markdown(
                f"{label(name, surface_model=is_surface)}  \nstart: "
                + (f"{start:.4g}" if start is not None and math.isfinite(start) else "—")
            )
            rs.take(f"lim_lo_{name}")  # a loaded session's or fit.yaml's range
            rs.take(f"lim_hi_{name}")
            a = c1.number_input("min", value=float(lo), format=fmt, step=None,
                                key=f"lim_lo_{name}")  # fmt: skip
            b = c2.number_input("max", value=float(hi), format=fmt, step=None,
                                key=f"lim_hi_{name}")  # fmt: skip
            shown[name] = (float(a), float(b))
            if (a, b) != (lo, hi):
                limits[name] = shown[name]
    try:
        fit.check_limits(chem, [n for n in names if n != bgm.ALPHA_KEY], shown, electrode,
                         cell, current_numerics(chem).equilibrium)  # fmt: skip
    except ValueError as exc:
        return limits, f"Search range: {exc}"
    return limits, None


FIT_RUNNING = "fit_running"  # session key: last FitProgress of a fit still running


def progress_text(p) -> str:
    """One line for the progress bar: rounds, elapsed time, best weighted residual."""
    return (f"Fitting: round {p.rounds} (at most ~{p.max_rounds}) · {p.elapsed_s:.0f} s · "
            f"best weighted RMS residual {p.best_rms:.3g}")  # fmt: skip


def best_point_table(p, is_surface: bool) -> None:
    """The best point a stopped fit reached, as a table; nothing if there is none."""
    if p is None or not p.best_values:
        return
    st.caption(f"Best point after {p.rounds} rounds and {p.elapsed_s:.0f} s (weighted RMS "
               f"residual {p.best_rms:.3g}). Not a converged fit: no errors are given. To "
               "go on from here, enter these values in the sidebar and fit again.")  # fmt: skip
    st.table(pd.DataFrame({"parameter": [label(k, surface_model=is_surface)
                                         for k in p.best_values],
                           "value": [f"{v:.5g}" for v in p.best_values.values()]}))  # fmt: skip


def interrupted_fit_notice() -> None:
    """Report, once, a fit that a previous run left unfinished (stopped or interrupted).

    The stored record carries the model and files it was run on: the page may show another
    model or other files by now.
    """
    rec = st.session_state.pop(FIT_RUNNING, None)
    if rec is None:
        return
    p = rec.get("progress")
    rounds = f" after {p.rounds} rounds" if p is not None else " before its first round"
    st.warning(f"The last fit ({rec['model']}; {', '.join(rec['files'])}) was stopped"
               f"{rounds}: Stop fit, the page's Stop, or a change on the page interrupts "
               "it.")  # fmt: skip
    best_point_table(p, rec["surface"])


WAVE_EDITS = "fit_waveform_edits"  # session key: {file: (sha256, {column: edited value})}
WAVE_FIXED = ("file", "from")  # read-only columns of the waveform table


def _same(a, b) -> bool:
    """Cell equality where two missing values (None, NaN) are equal."""
    if pd.isna(a) and pd.isna(b):
        return True
    return a == b


def apply_waveform_edits(rows: list[dict], shas: dict[str, str], edits: dict) -> list[dict]:
    """The detected rows with the user's earlier ticks and edits laid over them, by file.

    Keyed by file name, not by row position: adding or removing
    an upload does not reset the other files' ticks and edits. An entry is used only
    while the file's bytes are the same, and only for columns the table still has.
    """
    out = []
    for row in rows:
        kept = edits.get(row["file"])
        if kept is not None and kept[0] == shas[row["file"]]:
            row = {**row, **{k: v for k, v in kept[1].items() if k in row}}
        out.append(row)
    return out


def record_waveform_edits(
    table: pd.DataFrame, detected: list[dict], shas: dict[str, str], edits: dict
) -> None:
    """Store, per file, the cells of `table` that differ from what was detected.

    Only differences: a default that later changes (the sidebar's scan rate or pH) still
    reaches a file the user did not edit. Files not in this table keep their entry, so a
    file removed and uploaded again finds its edits.
    """
    by_name = {r["file"]: r for r in detected}
    for row in table.to_dict("records"):
        base, sha = by_name[row["file"]], shas[row["file"]]
        diff = {k: v for k, v in row.items()
                if k not in WAVE_FIXED and k in base and not _same(v, base[k])}  # fmt: skip
        # Edits of columns this table does not show (E_vertex2 under LSV, pH under a model
        # without one) are kept for when the column comes back.
        kept = edits.get(row["file"])
        if kept is not None and kept[0] == sha:
            diff = {k: v for k, v in kept[1].items() if k not in row} | diff
        if diff:
            edits[row["file"]] = (sha, diff)
        elif kept is None or kept[0] == sha:
            edits.pop(row["file"], None)
        # else other bytes under this name, unedited: the stored edit waits for its own file
        # (a session's file attached wrong first, then right)


def waveform_editor_key(detected: list[dict], shas: dict[str, str]) -> str:
    """Widget key of the waveform editor: one per file list and per detected table.

    The editor keeps its own edits by row position, as absolute cell values. A changed
    list (names, bytes, columns) or default (the sidebar's pH or scan rate) gets a new
    widget that starts from the edits stored per file, instead of replaying old cells on
    other files or over an edit that has since been discarded.
    """
    ident = repr(([(r["file"], shas[r["file"]]) for r in detected], detected))
    return "fit_waveforms_" + provenance.sha256(ident.encode())[:16]


def waveform_table(rows: list[dict], shas: dict[str, str]) -> pd.DataFrame:
    """The per-file waveform editor; ticks and edits kept per file name across reruns."""
    detected = pd.DataFrame(rows).sort_values("scan rate (V/s)", kind="stable")
    detected = detected.to_dict("records")
    edits = st.session_state.setdefault(WAVE_EDITS, {})
    shown = pd.DataFrame(apply_waveform_edits(detected, shas, edits))
    table = st.data_editor(
        shown,
        key=waveform_editor_key(detected, shas),
        hide_index=True,
        disabled=list(WAVE_FIXED),
        width="stretch",
        column_config={
            "scan rate (V/s)": st.column_config.NumberColumn(format="%.4g", min_value=1e-6),
            "E_start (V)": st.column_config.NumberColumn(format="%.3f"),
            "E_vertex (V)": st.column_config.NumberColumn(format="%.3f"),
            "E_vertex2 (V)": st.column_config.NumberColumn(
                format="%.3f", help="Second vertex of a three-segment CV; empty: none."
            ),
            ACQ_COLUMN: st.column_config.SelectboxColumn(
                options=list(ACQ_CHOICES), required=True, help=ACQ_HELP
            ),
            STEP_COLUMN: st.column_config.NumberColumn(format="%.4g", min_value=0.0),
        },
    )
    record_waveform_edits(table, detected, shas, edits)
    return table


def fit_cv(files, arrays, chem, electrode, wave, columns, head=None, missing=None) -> None:
    """Per-file waveform table, blanks and working plot (step 1), then steps 2 to 4 of the
    Fit tab: diagnose, what to fit, fit.

    `head` is step 1's header slot: its status names the files ticked for the fit. chem
    None: no model yet, `missing` says why; steps 1-2 run on the data, 3-5 wait.
    """
    rows, data, metas, origins = [], {}, {}, {}
    for name, raw, df in files:
        try:
            E, i, t = arrays(df)
        except ValueError as exc:
            st.error(f"{name}: {exc}")
            continue
        meta = df.attrs.get("meta") or {}
        if meta:  # an instrument session: its bytes are not a text header to search
            # From the session's own columns, whatever the user picked.
            rate, source = palmsens.scan_rate(df, meta)
        else:
            rate, source = io.detect_scan_rate(raw, name, t, E)
        e_start, e_vertex, e_vertex2 = io.sweep_vertices(E)
        row_pH = {}
        if isinstance(chem, MechanismSpec) and chem.pH_dependent:
            found = io.detect_pH(name)
            row_pH = {"pH": found if found is not None else chem.pH}
        elif isinstance(chem, SurfaceModel) and chem.square is not None:
            found = io.detect_pH(name)
            row_pH = {"pH": found if found is not None else chem.square.pH}
        elif isinstance(chem, MixedModel) and chem.surface.square is not None:
            # a mixed layer's square takes each file's pH as the surface model's
            found = io.detect_pH(name)
            row_pH = {"pH": found if found is not None else chem.surface.square.pH}
        rows.append(
            {
                "use": True,
                "file": name,
                "scan rate (V/s)": rate if rate else wave.scan_rate_V_s,
                "from": source if rate else "sidebar (check!)",
                "E_start (V)": e_start,
                "E_vertex (V)": e_vertex,
                # Empty for a two-segment scan; filled when E_start lies between vertices.
                # No column at all for an LSV, where a second vertex cannot apply.
                **({"E_vertex2 (V)": e_vertex2} if wave.technique == "CV" else {}),
                **row_pH,
                # every model that can run a staircase
                **(
                    acquisition_cells(default_acquisition(chem, wave, meta, electrode))
                    if not layer_refusal(chem)
                    else {}
                ),  # fmt: skip
            }
        )
        data[name] = (raw, E, i, t)
        metas[name] = meta
        if df.attrs.get("origin"):
            origins[name] = df.attrs["origin"]
    if not rows:
        return
    offer = refit_offer(chem, wave, metas) or staircase_note(chem, wave, metas)
    if offer:
        st.info(offer)
    st.markdown("**Waveform per file** — detected automatically, edit if wrong.")
    table = waveform_table(rows, {r["file"]: provenance.sha256(data[r["file"]][0]) for r in rows})
    chosen = table[table["use"]]
    if chosen.empty:
        if head is not None:
            section(head, 1, "Data", "blocked", "no file ticked in the waveform table"
                    + f" · current in {columns['unit']}")  # fmt: skip
        return
    # Blanks belong to the data (step 1): optional, often missing, never a gate.
    blanks = blank_controls(chosen, arrays)
    used, blank_errors, subtracted = {}, [], set()
    for f in chosen["file"]:
        raw, E, i, t = data[f]
        if f in blanks:
            b_name, _, Eb, ib = blanks[f]
            try:
                i = io.subtract_blank(E, i, Eb, ib)
                subtracted.add(f)  # only these count as background removed
            except ValueError as exc:
                blank_errors.append(f"{f} − blank {b_name}: {exc}")
        used[f] = (raw, E, i, t)
    for e in blank_errors:
        st.error(e + " Remove that blank, or the file, to fit.")
    # Which cycles of a multi-cycle CV are fitted (drawn only when a file has several)
    cycles, cycle_errors = cyc.controls({f: used[f][1] for f in chosen["file"]}, wave.technique)
    blank_errors = blank_errors + cycle_errors  # both block step 1
    if head is not None:
        k, n_all = len(chosen), len(table)
        ticked = f"{k} of {n_all} files ticked" if k < n_all else f"{k} file{'s' * (k > 1)}"
        blank_note = (f"blank subtracted from {len(blanks)} of {k} files" if blanks
                      else "no blank: handle the background in step 3 if needed")  # fmt: skip
        section(head, 1, "Data", "blocked" if blank_errors else "done",
                f"{ticked} · current in {columns['unit']} · {blank_note}"
                + " · synthetic example" * bool(origins))  # fmt: skip
    plot_slot = st.container()  # the working plot, drawn once steps 2 and 3 have run
    # Each file as the fit will see it: segments numbered on the potential cut to the
    # programmed waveform (fit._prepare), the same numbers the plot and step 3 show.
    sweeps, seg_of = {}, {}
    for _, row in chosen.iterrows():
        raw, E, i, t = used[row["file"]]
        file_pH = float(row["pH"]) if "pH" in row and pd.notna(row["pH"]) else None
        if cycles.mode == "k" and cycles.counts.get(row["file"], 0) < cycles.k:
            sw = fit.Sweep(row["file"], E, i, row_waveform(row, wave), t, pH=file_pH)
        else:  # the cycle(s) fitted, as the fit will see them (cycle 1 of each with `each`)
            sw = cyc.sweep(row["file"], E, i, t, row_waveform(row, wave), file_pH, cycles)[0]
        sweeps[row["file"]], seg_of[row["file"]] = sw, wp.fitted_segments(sw)
    # A file's pH outside a transfer's pKa range, said before the fit (and in its result)
    for w in fit.ph_range_warnings(chem, sweeps.values()):
        st.warning(w)
    n_seg = max(1, max(int(s.max()) for s in seg_of.values()))
    first = chosen["file"].iloc[0]
    E0 = np.asarray(sweeps[first].potential, float)[seg_of[first] > 0]  # the cut
    labels = wp.segment_labels(E0)
    tags = wp.sweep_tags(E0) if wave.technique == "CV" else {}
    # The cell's R_u law and R_p (sidebar), its keys fittable beside the model's
    cell = cp.current()
    behind = cp.behind(chem, cell)
    # The fit's choices and fingerprint are the model's: none without one, and the
    # step-3 fields a loaded session holds wait in restore until step 3 is drawn
    if chem is not None:
        peek_segments, peek_windows = wp.current_choice(n_seg)
        bgp.current_background(n_seg)  # takes a loaded session's background fields first
        if isinstance(chem, Chemistry):
            options = [
                k
                for k in fit.FITTABLE
                if not (k == "k0_cm_s" and chem.kinetics == "nernst")
                and not (k == "alpha" and chem.kinetics != "butler_volmer")
                and not (k == "lambda_eV" and chem.kinetics != "marcus")
                and not (k == "k_chem_s" and chem.mechanism == "E")
                and not (k == "Ru_ohm" and chem.Ru_ohm == 0)
                and not (k == "area_mm2" and electrode.geometry != "planar")
            ]
            default = [k for k in ("k0_cm_s", "D_cm2_s", "Cdl_uF") if k in options]
        elif isinstance(chem, SurfaceModel):
            options = [k for k in fit.fit_keys(chem)
                       if not (k == fit.AREA_KEY and electrode.geometry != "planar")]  # fmt: skip
            # Γ_T and the first E0′ are what every surface CV determines; a finite film adds
            # τ = d²/D_ct, which its shape always depends on.
            default = ["S.Gamma", "ET1.E0", fit.CAPACITANCE]
            if chem.tau_film_s is not None:
                default.append("S.tau_film")
        elif isinstance(chem, MixedModel):
            # the area is held (Γ and c both scale with it), so fit_keys does not offer it;
            # the layer's amount and first E0′ are what every CV of the layer determines
            options = fit.fit_keys(chem)
            default = ["ads.S.Gamma", "ads.ET1.E0", fit.CAPACITANCE]
        else:  # the keys of the form the fast steps run in
            options = [k for k in fit.fit_keys(chem, current_numerics(chem).equilibrium)
                       if not (k == fit.AREA_KEY and electrode.geometry != "planar")]  # fmt: skip
            default = [fit.CAPACITANCE]
        if cell is not None:  # the law's keys, then R_p's (fit.yaml's names)
            options = [*options, *cell.param_keys()]
        # A CPE in step 3 offers its exponent α as a fit parameter (fit.yaml's name)
        if bgp.current_capacitance() is not None:
            options = [*options, bgm.ALPHA_KEY]
        is_surface = isinstance(chem, SurfaceModel)
        # Keep the user's choice across sidebar edits: without a key the widget's identity
        # follows its options, so adding R_u (or any option) silently reset it to the default
        # and parameters the user had chosen were left fixed at their starting values.
        # One choice per model kind, and per surface regime: a finite film fits τ, which the
        # layer has not, so switching to the film must not inherit the layer's choice.
        film = isinstance(chem, SurfaceModel) and chem.tau_film_s is not None
        pick = f"fit_names_{type(chem).__name__}{'_film' * film}"
        rs.take(pick)  # a loaded session's or fit.yaml's choice, kept to this model's options
        st.session_state[pick] = [k for k in st.session_state.get(pick, default) if k in options]
        # Everything below the upload that the result depends on: the files in use with their
        # edited waveform and pH, the background, and the parameters chosen to fit (read from
        # the widget's key before it is drawn, so the panels above the Fit form already see a
        # complete fingerprint). Without these a changed input would leave the previous fit
        # on screen as if it were current.
        st.session_state["fit_inputs"] = st.session_state.get("fit_inputs", "") + repr(
            (
                chosen.to_dict("records"),
                [provenance.sha256(data[f][0]) for f in chosen["file"]],
                # the same bytes as an upload or as the example are two inputs: the records
                # differ by their origin
                [origins.get(f) for f in chosen["file"]],
                peek_segments,
                sorted(peek_windows.items()),
                # the fields as typed: a half-filled or inverted window blocks the fit, and must
                # not leave the last whole-segment fit shown as current
                wp.raw_fields(n_seg),
                bgp.raw_fields(n_seg),  # the background of step 3, fields as typed
                bgp.raw_capacitance(),  # C_dl or a CPE, its α and share-Q
                # the cell's R_u law and R_p, and its refusal: a refused cell is
                # None too, and must not leave a fit without a cell shown as current
                repr((cell, cp.error())),
                sorted((k, provenance.sha256(v[1])) for k, v in blanks.items()),
                sorted(st.session_state[pick]),
                (cycles.mode, cycles.k),  # the cycles fitted
            )
        )
    head2 = st.empty()
    estimated, spec, peak_rows, diag_ru = False, None, None, 0.0
    if wave.technique == "CV" and deltaep_kind(chem, electrode):
        estimated = deltaep_measured(chem, electrode, chosen, used)
    if wave.technique == "CV":
        spec, peak_rows, diag_ru, peak_set = peak_diagnostics(chem, chosen, used, subtracted)
        # never applied by itself; the peak settings measure a refinement's peaks
        start_panel(chem, electrode, chosen, peak_rows, peak_set)
        section(head2, 2, "Diagnose (optional)", "done" if estimated else "optional",
                ("ΔE_p estimate shown below · " if estimated else "")
                + "quick estimates and peak diagnostics, on the curves the fit uses; the "
                "fit does not need them")  # fmt: skip
    else:
        section(head2, 2, "Diagnose (optional)", "optional",
                "the ΔE_p and peak diagnostics read a CV: nothing to do for an LSV")  # fmt: skip

    if chem is None:  # no model: the working plot of the data alone, then the reason
        curves = [(f, np.asarray(sw.potential, float), np.asarray(sw.current_A, float),
                   deltaep.segment_index(np.asarray(sw.potential, float)), seg_of[f] > 0)
                  for f, sw in sweeps.items()]  # fmt: skip
        wp.working_plot(plot_slot, curves, list(sweeps), n_seg, {}, peak_rows, spec,
                        blanked=bool(blanks), ru=diag_ru, fit_targets=False)  # fmt: skip
        blocked_steps(missing or "the model is incomplete")
        return
    head3 = st.empty()
    segments, windows, seg_error = wp.segment_controls(
        n_seg, labels, tags, spec, lsv=wave.technique == "LSV", ru=diag_ru
    )
    bg, bg_error = bgp.background_controls(
        n_seg, labels, ru=behind, blanked=bool(blanks)
    )  # a law is an R_u too: the background drops across it as across a constant one
    cpe, cap_error = bgp.capacitance_controls(ru=behind)
    if cap_error:
        st.error(f"Capacitance: {cap_error}.")
    masks, mask_errors = {}, []
    for f, sw in sweeps.items():
        seg = seg_of[f]
        n_in = int((seg > 0).sum())
        mask = np.zeros(seg.size, bool)
        if not seg_error:
            E_in = np.asarray(sw.potential, float)[:n_in]
            extra = None
            if bg is not None:  # background windows join the fitted points (fit._prepare)
                extra = bgm.window_mask(E_in, seg[:n_in], bg)
                empty = bgm.empty_windows(E_in, seg[:n_in], bg)
                if empty:
                    mask_errors.append(f"{f}: no point inside the background window "
                                       + "; ".join(empty))  # fmt: skip
            try:
                mask[:n_in] = fit.fit_mask(f, E_in, seg[:n_in], segments, windows, extra=extra)
            except ValueError as exc:
                mask_errors.append(str(exc))
        masks[f] = mask
    for e in mask_errors:
        st.error(e)
    if bg_error:
        st.error(f"Background: {bg_error}.")
    if seg_error:
        st.error(f"What to fit: {seg_error}.")
        section(head3, 3, "What to fit", "blocked", seg_error)
    elif mask_errors or bg_error or cap_error:
        section(head3, 3, "What to fit", "blocked", "see the error below")
    else:
        section(head3, 3, "What to fit", "done", fit.describe_choice(segments, windows)
                + ("" if bg is None else "; " + bg.describe())
                + ("" if cpe is None else f"; CPE (α from {cpe.alpha:.3g}"
                   + ", one Q)" * cpe.share_Q + ", Q per file)" * (not cpe.share_Q)))  # fmt: skip
    curves = [(f, np.asarray(sw.potential, float), np.asarray(sw.current_A, float),
               deltaep.segment_index(np.asarray(sw.potential, float)), masks[f])
              for f, sw in sweeps.items()]  # fmt: skip
    shown_windows = {k: w for k, w in windows.items() if segments is None or k in segments}
    bg_lines = {}
    if bg is not None:
        for f, sw in sweeps.items():
            line = bgp.preview(sw, bg, cpe, bgm.ALPHA_KEY in st.session_state.get(pick, []))
            if line is not None:
                bg_lines[f] = line
    wp.working_plot(plot_slot, curves, list(sweeps), n_seg, shown_windows, peak_rows, spec,
                    blanked=bool(blanks), ru=diag_ru,
                    bg_windows=None if bg is None else bg.windows, bg_lines=bg_lines)  # fmt: skip

    head4 = st.empty()
    c1, c2, c3 = st.columns([3, 1, 1])
    names = c1.multiselect(
        "Parameters to fit",
        options,
        key=pick,
        format_func=lambda k: cpe_q_label(cpe) if cpe is not None and k == fit.CAPACITANCE
        else label(k, surface_model=is_surface),
    )  # fmt: skip
    q_error = None
    if cpe is not None and fit.CAPACITANCE not in names:
        q_error = (f"a CPE is fitted through its Q: keep '{cpe_q_label(cpe)}' in the "
                   "parameters to fit, or choose C_dl in step 3")  # fmt: skip
        st.error(f"Capacitance: {q_error}.")
    if cpe is None and bgm.ALPHA_KEY in names:  # a loaded choice, CPE since switched off
        names = [n for n in names if n != bgm.ALPHA_KEY]
    rs.take("fit_max_iter")
    rs.take("fit_time_limit")
    # keyed so that a session restores it
    max_eval = c2.number_input(
        "Max. iterations", 10, 400, 80, key="fit_max_iter",
        help="Each iteration simulates every file once.",
    )  # fmt: skip
    time_limit = c3.number_input(
        "Time limit (s)", 10, 7200, 600, step=60, key="fit_time_limit",
        help="The fit stops here and shows the best point it reached. The Stop fit button "
        "(or the Stop at the top right of the page) stops it sooner.",
    )  # fmt: skip
    check = resolution_toggle()
    limits, limits_error = search_limits(chem, names, is_surface, electrode, cell)
    if limits_error:
        st.error(limits_error)
    # A range change does not hide the last fit (the peak panel above reads it before this
    # form exists), so say which ranges the result shown below ran with.
    ran = st.session_state.get("last_fit_bounds", {})
    if (
        "last_fit" in st.session_state
        and st.session_state.get("last_fit_inputs") == st.session_state.get("fit_inputs")
        and ran != limits
    ):
        used = "; ".join(
            f"{label(k, surface_model=is_surface)} in [{a:.4g}, {b:.4g}]"
            for k, (a, b) in ran.items()
        )
        st.info(
            "Search ranges changed since the last fit. The result below used "
            + (used or "the model's whole range")
            + ": press Fit to refit with the new ones."
        )
    cfg = FitConfig(
        chemistry=chem,
        electrode=electrode,
        waveform=wave,
        fit=list(names),
        bounds=limits,
        max_iterations=int(max_eval),
        numerics=current_numerics(chem),
        read=ReadSpec(
            potential=columns["potential"],
            current=columns["current"],
            time=columns["time"],
            current_unit=columns["unit"],
            pattern="*" + Path(chosen["file"].iloc[0]).suffix,
        ),
        segments=None if segments is None else list(segments),
        windows={k: w for k, w in windows.items() if segments is None or k in segments},
        # fit_folder.py subtracts no blank: the fit.yaml's background is on raw data
        background=None if bg is None else replace(bg, after_blank=False),
        capacitance=cpe,
        cycles=cycles.stored,  # written out (`cycles: 1` is the app's default)
        resistance=cell,  # the `resistance:` block (none without a law or R_p)
    )
    st.session_state[rs.CONFIG_NOW] = cfg  # what Save session writes as its fit.yaml part
    synthetic = [f for f in chosen["file"] if f in origins]
    st.download_button(
        "Export config (fit.yaml)",
        # fit.yaml names no file: a comment says the setup was made on the example
        (
            "# Set up on the synthetic example data (examples/synthetic_scan_rate_series), "
            "not on measured data.\n"
            if synthetic
            else ""
        )
        + cyc.app_yaml(cfg),
        "fit.yaml",
        "application/x-yaml",
        disabled=not names
        or bool(limits_error)
        or bool(seg_error)
        or bool(bg_error)
        or bool(cap_error)
        or bool(q_error)
        or bool(cp.error()),  # a refused cell would be written as no `resistance` at all
        help="This exact setup, to fit a whole folder file by file with fit_folder.py.",
    )
    held = fixed_values(chem, options, names, is_surface, electrode)
    if cpe is not None and bgm.ALPHA_KEY not in names:
        held.append(f"{label(bgm.ALPHA_KEY)} = {cpe.alpha:.4g} (step 3)")
    for k in cell.param_keys() if cell is not None else []:  # the cell group's values
        if k not in names:
            held.append(f"{label(k)} = {cell.get(k):.4g} (cell)")
    if held:
        st.caption("Held fixed at the sidebar values: " + " · ".join(held))
    n = len(chosen)
    st.caption(
        f"{n} file{'s' * (n > 1)} · about 0.3–0.5 s per simulation"
        + (", files run in parallel" if n > 1 else "")
        + ". A 3-parameter fit needs some 20–60 iterations."
    )
    # Area, concentration and D (or area and Γ) enter the current only as a product: say so
    # before the fit, not after a wasted run (fit_sweeps refuses the same choice).
    scale_error = None
    if isinstance(chem, Chemistry):
        spec_keys = [SIMPLE_KEYS[k] for k in names if k in SIMPLE_KEYS]
        check_spec = from_chemistry(chem)
    else:
        skip = (fit.CAPACITANCE, bgm.ALPHA_KEY, *CELL_KEYS)  # not the model's keys
        spec_keys = [k for k in names if k not in skip]
        check_spec = chem
    try:
        fit.check_scale_keys(check_spec, spec_keys)
    except ValueError as exc:
        scale_error = str(exc)
        st.error(scale_error)
    if cp.error():  # the sidebar's cell group shows the library's message
        mask_errors = [*mask_errors, f"cell resistance: {cp.error()}"]
    step_errors = (blank_errors + mask_errors + ([seg_error] if seg_error else [])
                   + ([bg_error] if bg_error else [])
                   + ([cap_error] if cap_error else []))  # fmt: skip
    blocked = (not names or bool(limits_error) or bool(scale_error) or bool(step_errors)
               or bool(q_error))  # fmt: skip
    st.session_state[FLOW_CV] = True  # show_cv_fit draws step 5 under this one
    if not names:
        section(head4, 4, "Fit", "blocked", "choose at least one parameter to fit")
    elif step_errors and not (limits_error or scale_error or q_error):
        section(head4, 4, "Fit", "blocked",
                "step 1 or 3 is blocked: " + (
                    "a file has no such cycle" if cycle_errors
                    else "a blank does not match its file" if blank_errors
                    else "see What to fit"))  # fmt: skip
    elif blocked:
        section(head4, 4, "Fit", "blocked", "see the error below")
    else:
        section(head4, 4, "Fit", "done",
                f"ready: {len(names)} parameter{'s' * (len(names) > 1)} to "
                f"{n} file{'s' * (n > 1)} · current read in {columns['unit']}")  # fmt: skip
    if not st.button("Fit", type="primary", disabled=blocked):
        return

    fit_windows = cfg.windows or None

    def inputs(cycle: int | None) -> tuple[list, list]:
        """The sweeps and dataset records of one fit (cycle: which one, with `each`)."""
        to_fit, records = [], []
        files = cycles.files_in(cycle)
        for _, row in chosen.iterrows():
            if files is not None and row["file"] not in files:
                continue
            raw, E, i, t = used[row["file"]]
            # after a blank, the background is what the blank left (C_dl may then be < 0)
            file_bg = None if bg is None else replace(bg, after_blank=row["file"] in blanks)
            sw, cut = sweeps[row["file"]], None
            if cycles.mode != cyc.DEFAULT:  # the cycle(s) fitted, named in the results
                file_pH = float(row["pH"]) if "pH" in row and pd.notna(row["pH"]) else None
                sw, cut = cyc.sweep(row["file"], E, i, t, row_waveform(row, wave), file_pH,
                                    cycles, cycle)  # fmt: skip
                sw = replace(sw, name=cyc.label(row["file"], cut))
            sw = replace(sw, segments=segments, windows=fit_windows,
                         background=file_bg)  # fmt: skip
            if row["file"] in blanks:
                b_name, b_raw, _, _ = blanks[row["file"]]
                extra = {"blank": provenance.dataset_record(b_name, b_raw)}
            else:
                extra = {"blank": "none"}  # recorded: the background was not subtracted
            extra |= provenance.fit_choice_record(segments, fit_windows, background=file_bg)
            if cut is not None:  # the mode, cycles found, the one fitted (as fit_folder's)
                extra["cycles"] = cut
            to_fit.append(sw)
            records.append(
                provenance.dataset_record(
                    row["file"],
                    raw,
                    columns=columns,
                    waveform=asdict(sw.wave),
                    pH=sw.pH,
                    **extra,
                    **({"instrument": metas[row["file"]]} if metas.get(row["file"]) else {}),
                    **({"origin": origins[row["file"]]} if row["file"] in origins else {}),
                )  # fmt: skip
            )
        return to_fit, records

    runs = cycles.cycles  # [None] for one fit; 1..N with `each`
    bar = st.progress(0.0, text=f"Fitting {n} file{'s' * (n > 1)}: starting…")
    st.button("Stop fit", key="fit_stop",
              help="Stops the fit within one round of simulations and shows the best point "
              "so far.")  # fmt: skip

    if isinstance(chem, SurfaceModel):
        model_name = f"surface, {surface.describe(chem)['regime']}"
    elif isinstance(chem, MixedModel):
        model_name = mixed.describe(chem)["regime"]
    elif isinstance(chem, Chemistry):
        model_name = f"solution, {chem.mechanism}, {chem.kinetics}"
    else:
        model_name = f"mechanism {chem.name}"
    context = {"model": model_name, "files": list(chosen["file"]), "surface": is_surface}
    done: dict[int, tuple] = {}  # `each`: the cycles fitted so far
    for j, cycle in enumerate(runs):
        to_fit, records = inputs(cycle)
        where = "" if cycle is None else f"cycle {cycle} of {len(runs)} · "

        def on_round(p: fit.FitProgress, j=j, where=where) -> None:
            # Kept for the next run: if this one is interrupted (Stop fit, the page's Stop,
            # or any widget changed), the next run finds it and reports the best point so far.
            st.session_state[FIT_RUNNING] = {**context, "progress": p}
            frac = (j + min(p.rounds / max(p.max_rounds, 1), 1.0)) / len(runs)
            bar.progress(frac, text=where + progress_text(p))

        st.session_state[FIT_RUNNING] = {**context, "progress": None}
        try:
            out = fit.fit_sweeps(to_fit, chem, electrode, names, max_evaluations=int(max_eval),
                                 limits=limits, numerics=current_numerics(chem),
                                 progress=on_round, time_limit_s=float(time_limit),
                                 capacitance=cpe, resistance=cell,
                                 resolution_check=check)  # fmt: skip
        except fit.FitStopped as exc:
            st.session_state.pop(FIT_RUNNING, None)
            bar.empty()
            st.warning(f"Fit stopped{' at ' + where[:-3] if where else ''}: {exc}."
                       + (f" Cycles 1–{cycle - 1} were fitted; their results are not kept."
                          if cycle and cycle > 1 else ""))  # fmt: skip
            best_point_table(exc.progress, is_surface)
            return
        except (ValueError, RuntimeError) as exc:
            st.session_state.pop(FIT_RUNNING, None)
            bar.empty()
            st.error((where.replace(" · ", ": ") if where else "") + str(exc))
            return
        st.session_state.pop(FIT_RUNNING, None)
        for rec, sf in zip(records, out.sweeps):  # same order: fit_sweeps keeps the sweeps'
            rec["n_points_fitted"] = sf.n_points
        done[cycle or 0] = (out, chem, electrode, wave, records, current_numerics(chem))
    st.session_state["last_fit"] = next(iter(done.values()))  # `each`: cycle 1 shown first
    if cycles.mode == "each":  # every cycle's fit, listed in step 5
        st.session_state[EACH_FITS] = done
        st.session_state.pop(EACH_SHOWN, None)
    else:
        st.session_state.pop(EACH_FITS, None)
    # Start values set from the diagnostics that this fit still started from
    st.session_state["last_fit_start"] = still_applied(chem, electrode)
    st.session_state["last_fit_inputs"] = st.session_state.get("fit_inputs")
    # Kept with the fit it shaped: the manifest records these, not the form's current ones.
    st.session_state["last_fit_bounds"] = dict(limits)
    # Panels drawn above the Fit button (peak diagnostics) read last_fit: draw the page
    # again so they include this fit instead of waiting for the next interaction.
    st.rerun()


# Per-file acquisition in the waveform table. The labels map
# onto params.Acquisition; "as loaded" keeps the sidebar's block (a ramp, the PalmSens
# flag, or a staircase set in the sidebar or a loaded file).
ACQ_COLUMN, STEP_COLUMN = "acquisition", "ΔE (mV)"
ROW_ACQUISITIONS = {
    "ramp": None,
    "staircase · end of step": ("sampled", 1.0),
    "staircase · averaged": ("averaged", 1.0),
}
ACQ_HELP = (
    "How the instrument made each datum. ramp: 1.x's reading (bin averages on a linear "
    "ramp). staircase: one datum per step of ΔE, sampled at its end (PalmSens) or averaged "
    "over it; the fit then simulates that staircase (native core, ~12 ms per step per run). "
    "Every file defaults to the sidebar's setting (a ramp unless set otherwise), except "
    "PalmSens sessions of a solution model at R_u = 0, which default to staircase · end of "
    "step with the method's E step; behind R_u, choose it per file. Text exports keep "
    "the sidebar's setting (Autolab and BioLogic modes are not known: choose per file). "
    "Surface and mixed models too, except a finite film (its staircase and step fits are "
    "refused) and a CPE, which run ramps only. Frumkin past g = 2 runs, flagged as "
    "not validated on constant legs."
)
ACQ_CHOICES = (*ROW_ACQUISITIONS, "as loaded")
REFIT_OFFER = (
    "These data come from a PalmSens session, which samples at the end of each step, and "
    "this session fitted them as a ramp, as echem-lab 1.x read them: kept that way, "
    "results unchanged. To refit on the staircase model, set *acquisition* to "
    "*staircase · end of step* for {files} (ΔE from the session's method: {steps}). "
    "Nothing changes unless you do; the refit is a new fit (its manifest and fit.yaml "
    "record the staircase), the old fit stays as saved."
)


def _solution_model(chem) -> bool:
    """True for a solution model (or none built yet): not a surface or mixed model."""
    return chem is None or not isinstance(chem, (SurfaceModel, MixedModel))


def layer_refusal(chem) -> str | None:
    """Why a surface or mixed model cannot be fitted on a staircase (surface/mixed
    programme_refusal; a finite film's staircase is held out of fits,
    surface.FILM_STAIRCASE_FIT_REFUSAL); None if it can, or for a solution model
    (the native core judges those: engine.native_refusal)."""
    if isinstance(chem, SurfaceModel):
        why = surface.programme_refusal(chem)
        if why is None and chem.tau_film_s is not None:
            return surface.FILM_STAIRCASE_FIT_REFUSAL
        return why
    if isinstance(chem, MixedModel):
        return mixed.programme_refusal(chem)
    return None


def _nernst_layer(chem) -> bool:
    """True for a Nernstian surface layer without R_u: sampled at the end of a step it reads
    no current (at equilibrium on every hold; Montella 2018, Part III, eq. 13), so it keeps the ramp
    default (STAIRCASE_NOTE_NERNST)."""
    return isinstance(chem, SurfaceModel) and chem.reversible and not _ohmic(chem)


def _ohmic(chem) -> bool:
    """True when the model has an uncompensated resistance (R_u > 0): its staircase runs on
    Radau restarted per step (~31 ms per step), not the exact propagation over holds used at R_u =
    0."""
    return float(getattr(chem, "Ru_ohm", 0.0) or 0.0) > 0


def default_acquisition(
    chem, wave: Waveform, meta: dict, electrode: Electrode | None = None
) -> Acquisition:
    """A file's acquisition before any edit. With params.PALMSENS_FIT_DEFAULT_STAIRCASE
    (on), a PalmSens session of a solution model at
    R_u = 0 is a staircase sampled at the end of each step of the method's E step
    (params.import_acquisition). Otherwise the sidebar's block: a ramp with its sampling bins
    unless the user set otherwise (a sidebar staircase is the user's choice and applies to
    every file, PalmSens included); behind R_u (slow on the staircase; `staircase_note`
    says so), for a session fitted as a ramp (the end-of-step flag: kept, the refit is offered)
    and for a model that cannot run a staircase (a surface or mixed model layer_refusal
    names; a Nernstian layer without R_u, _nernst_layer), or that the native core
    refuses (engine.native_refusal, which currently refuses no model: radial electrodes and
    second-order chemistry run there; a refused model could only be fitted as a ramp on
    Soft Potato, and a staircase default would refuse its fit). A
    second-order model takes the staircase although its holds run one by one (~22× a ramp, past the
    20× a fit's default allows):
    the slower fit is accepted.
    Surface and mixed models follow the same rule as solution models (the staircase
    at R_u = 0 only)."""
    step = meta.get("E_step_V")
    if not (prm.PALMSENS_FIT_DEFAULT_STAIRCASE and step and wave.technique in ("CV", "LSV")
            and not _ohmic(chem) and not _nernst_layer(chem) and not layer_refusal(chem)
            and wave.acquisition.mode == "ramp"
            and not wave.acquisition.end_of_step_sampling):  # fmt: skip
        return wave.acquisition
    stair = import_acquisition("palmsens", abs(float(step)))
    if _solution_model(chem) and engine.native_refusal(
        chem, electrode or Electrode(), replace(wave, acquisition=stair)
    ):
        return wave.acquisition
    return stair


def acquisition_cells(acq: Acquisition) -> dict:
    """The table cells of an acquisition: its label and ΔE in mV (None for a ramp)."""
    if acq.mode == "ramp":
        return {ACQ_COLUMN: "ramp", STEP_COLUMN: None}
    key = "staircase · averaged" if acq.sampling == "averaged" else "staircase · end of step"
    if acq.sampling == "sampled" and (acq.gamma != 1.0 or acq.window_s):
        key = "as loaded"
    return {ACQ_COLUMN: key, STEP_COLUMN: acq.step_V * 1e3}


def refit_offer(chem, wave: Waveform, metas: dict) -> str | None:
    """The offer to refit flagged PalmSens data on the staircase model: shown when the loaded
    session carries the end-of-step flag and a PalmSens session with its method's E step
    is among the files. Never applied. Surface and mixed models too, unless layer_refusal
    names why they cannot, or the layer is Nernstian without R_u
    (its end-of-step staircase reads no current)."""
    if (not wave.acquisition.end_of_step_sampling or layer_refusal(chem)
            or _nernst_layer(chem)):  # fmt: skip
        return None
    steps = {n: m["E_step_V"] for n, m in metas.items() if m.get("E_step_V")}
    if not steps:
        return None
    mv = sorted({f"{abs(v) * 1e3:g} mV" for v in steps.values()})
    return REFIT_OFFER.format(files=", ".join(steps), steps=", ".join(mv))


STAIRCASE_NOTE = (
    "PalmSens sessions sample at the end of each potential step; {files} default to a "
    "ramp (as echem-lab 1.x read them), the fit default here because the staircase "
    "model is much slower to fit. To fit on the staircase, set *acquisition* to "
    "*staircase · end of step* in the file's row (ΔE from the session's method: {steps})."
)
STAIRCASE_NOTE_RU = (
    "PalmSens sessions sample at the end of each potential step; with R_u > 0, {files} "
    "default to a ramp (as echem-lab 1.x read them), which biases k⁰ for end-of-step "
    "sampling. The staircase is selectable per file: set *acquisition* to *staircase · "
    "end of step* in the row (ΔE from the session's method: {steps}); behind R_u it is "
    "slower to fit (~31 ms per step per simulation)."
)


STAIRCASE_NOTE_NERNST = (
    "PalmSens sessions sample at the end of each potential step; {files} default to a "
    "ramp (as echem-lab 1.x read them) because a Nernstian layer sampled there reads no "
    "current (it is at equilibrium on every hold). A wave in end-of-step data means a "
    "finite k_s: give one and set *acquisition* to *staircase · end of step* in the row "
    "(ΔE from the session's method: {steps})."
)


def staircase_note(chem, wave: Waveform, metas: dict) -> str | None:
    """When unflagged PalmSens files of a solution model default to the ramp, say that the
    staircase is selectable per file: always while params.PALMSENS_FIT_DEFAULT_STAIRCASE is
    False, behind R_u when it is on (the ramp's k⁰ bias and the cost behind R_u). None when
    the default is the staircase, for flagged data (refit_offer speaks), a sidebar
    staircase, and models that cannot run a staircase (layer_refusal). A Nernstian layer
    without R_u says why it keeps the ramp (STAIRCASE_NOTE_NERNST)."""
    if (wave.acquisition.end_of_step_sampling or wave.acquisition.mode != "ramp"
            or wave.technique not in ("CV", "LSV") or layer_refusal(chem)):  # fmt: skip
        return None
    nernst = _nernst_layer(chem)
    if prm.PALMSENS_FIT_DEFAULT_STAIRCASE and not _ohmic(chem) and not nernst:
        return None
    steps = {n: m["E_step_V"] for n, m in metas.items() if m.get("E_step_V")}
    if not steps:
        return None
    mv = sorted({f"{abs(v) * 1e3:g} mV" for v in steps.values()})
    text = STAIRCASE_NOTE_RU if prm.PALMSENS_FIT_DEFAULT_STAIRCASE else STAIRCASE_NOTE
    if nernst:
        text = STAIRCASE_NOTE_NERNST
    return text.format(files=", ".join(steps), steps=", ".join(mv))


def row_acquisition(row, wave: Waveform) -> Acquisition:
    """The acquisition of one file from its table row: the sidebar's block for "ramp" when
    that block is a ramp (so the PalmSens flag stays), else the row's staircase."""
    key = row.get(ACQ_COLUMN, "as loaded") if hasattr(row, "get") else "as loaded"
    if key not in ROW_ACQUISITIONS:  # "as loaded", or a table without the column
        return wave.acquisition
    if ROW_ACQUISITIONS[key] is None:
        return wave.acquisition if wave.acquisition.mode == "ramp" else Acquisition()
    step = row.get(STEP_COLUMN)
    if step is None or pd.isna(step) or not float(step) > 0:
        raise ValueError(f"{row['file']}: a staircase needs its ΔE (mV) > 0")
    sampling, gamma = ROW_ACQUISITIONS[key]
    return Acquisition("staircase", sampling, step_V=float(step) * 1e-3, gamma=gamma)


def row_waveform(row, wave: Waveform) -> Waveform:
    """The waveform of one file from its row of the waveform table, with the sidebar's
    technique and the row's acquisition (row_acquisition; without it the block was dropped,
    so a staircase was fitted as a ramp and the PalmSens flag left the manifest). The other
    fields stay at their defaults, as the manifests have always recorded them."""
    return Waveform(
        technique=wave.technique,
        acquisition=row_acquisition(row, wave),
        E_start=float(row["E_start (V)"]),
        E_vertex=float(row["E_vertex (V)"]),
        E_vertex2=(
            float(row["E_vertex2 (V)"])
            if "E_vertex2 (V)" in row and pd.notna(row["E_vertex2 (V)"])
            else None
        ),
        scan_rate_V_s=float(row["scan rate (V/s)"]),
        n_cycles=1,
    )


def blank_rate(df: pd.DataFrame, raw: bytes, name: str, t, E) -> float | None:
    """A blank's scan rate: an instrument file's method (PalmSens, DropView), whose bytes
    hold no text header to search (a gzipped .exp blank was otherwise dropped); a text
    export's header, time column or name."""
    meta = df.attrs.get("meta") or {}
    if meta:
        return palmsens.scan_rate(df, meta)[0]
    return io.detect_scan_rate(raw, name, t, E)[0]


def blank_controls(chosen: pd.DataFrame, arrays) -> dict:
    """Optional blank CVs under step 1, matched to the data by scan rate: {file: blank}.

    A blank (electrolyte alone, same electrode and programme) is the right correction for
    any background, faradaic or capacitive. It is often missing: nothing waits for it, and
    without one the background is handled in step 3 (a window per segment).
    """
    blanks = {}
    with st.expander("Blank CVs (optional)"):
        ups = st.file_uploader(
            "Blank CVs (electrolyte alone, same programme), matched to the data by scan rate",
            type=["txt", "csv", "dat", "pssession", "exp"],
            accept_multiple_files=True,
            key="fit_blanks",
        )
        rs.reattach("blanks", [(up.name, up.getvalue()) for up in ups or []])
        by_rate = []
        for up in ups or []:
            raw = up.getvalue()
            try:
                df = read_file(up.name, raw)[0][1]
                Eb, ib, tb = arrays(df)
            except (ValueError, IndexError) as exc:
                st.error(f"blank {up.name}: {exc}")
                continue
            rate = blank_rate(df, raw, up.name, tb, Eb)
            if not rate:
                st.warning(f"blank {up.name}: no scan rate in its name or header, not used")
                continue
            by_rate.append((rate, up.name, raw, Eb, ib))
        if by_rate:
            lines = []
            for _, row in chosen.iterrows():
                v = float(row["scan rate (V/s)"])
                match = [b for b in by_rate if abs(b[0] / v - 1) < 0.01]
                if match:
                    blanks[row["file"]] = match[0][1:]
                lines.append(f"{row['file']} ← {match[0][1] if match else 'no blank'}")
            st.caption(" · ".join(lines))
        else:
            st.caption("No blank: the curves are used as measured. Without one, a window "
                       "per segment (step 3) keeps a background out of the fit.")  # fmt: skip
    return blanks


def capacitance_cell(sf, capacitance: dict | None) -> dict:
    """The per-file table's capacitance column: C_dl in µF, or a CPE's Q (cdl_uF is NaN
    with a CPE, so the column follows FitOutcome.capacitance)."""
    if capacitance is None:
        return {"C_dl (µF)": f"{sf.cdl_uF:.3g} ± {sf.cdl_err_uF:.1g}"}
    return {f"CPE Q ({capacitance['Q_unit']})": f"{sf.cpe_Q_uF:.3g} ± {sf.cpe_Q_err_uF:.1g}"}


def cpe_caption(capacitance: dict) -> str:
    """One line under the per-file table: the CPE's α (fitted or held) and how Q is shared."""
    how = "fitted (in the shared parameters)" if capacitance["alpha_fitted"] else "held"
    q = "one Q for every file" if capacitance["share_Q"] else "one Q per file"
    return (
        f"CPE in place of C_dl: α = {capacitance['alpha']:.4g}, {how}; {q}, in "
        f"{capacitance['Q_unit']}. No effective capacitance is derived from Q: it would "
        "depend on the excitation (allagui2016)."
    )


def background_text(sf) -> str:
    """The fitted background of one file, for the per-file table: its range in A."""
    if sf.background_A is None:
        return "none"
    lo, hi = float(np.min(sf.background_A)), float(np.max(sf.background_A))
    return f"{dsp.fmt_si(lo, digits=3)} to {dsp.fmt_si(hi, digits=3)}"


def peak_charge_report(
    out, chem, electrode: Electrode, wave: Waveform, records: list[dict]
) -> dict:
    """The fit's peak charge (peak_charge.report), each file on its own waveform
    (the records' waveform, else the fit's); a failure is a reason, never a lost fit."""
    waves = [Waveform(**r["waveform"]) if "waveform" in r else wave for r in records]
    if len(waves) != len(out.sweeps):
        waves = wave
    return peak_charge.report_or_reason(chem, electrode, out, waves)


def peak_charge_table(rep: dict) -> pd.DataFrame:
    """One row per file with a charge, by ascending scan rate (Γ_Q against v reads down the
    table): Q forward and back in µC with the limits' sensitivity, Γ_Q, Γ_Q/Γ, |Q_b/Q_f|."""
    rows = []
    for s in sorted((s for s in rep.get("sweeps", []) if s.get("available")),
                    key=lambda s: s["scan_rate_V_s"]):  # fmt: skip
        segs = s["segments"]
        row = {"file": s["file"], "v (V/s)": f"{s['scan_rate_V_s']:g}"}
        for tag, seg in zip(("fwd", "back"), peak_charge.pair(segs)):
            q = None if seg is None else (seg["Q_meas_C"] * 1e6, seg["dQ_limits_C"] * 1e6)
            row[f"Q {tag} (µC)"] = "—" if q is None else f"{q[0]:.4g} ± {q[1]:.1g}"
        g = segs[0]["Gamma_Q_mol_cm2"] if segs else None
        row["Γ_Q fwd (mol cm⁻²)"] = "—" if g is None else f"{g:.4g}"
        coh = s.get("coherence")
        row["Γ_Q / Γ"] = "—" if coh is None else f"{coh['Gamma_Q_over_model']:.4f}"
        ratio = s.get("Q_back_over_fwd")
        row["|Q back / Q fwd|"] = "—" if ratio is None else f"{ratio:.4f}"
        rows.append(row)
    return pd.DataFrame(rows)


def show_peak_charge(rep: dict) -> None:
    """Results panel: the peak-charge table, or why there is none."""
    st.markdown("**Peak charge and electroactive amount**")
    if not rep.get("available"):
        st.caption(f"Peak charge: {rep.get('reason')}.")
        return
    st.table(peak_charge_table(rep))
    notes = sorted({n for s in rep["sweeps"] if s.get("available") for n in s["notes"]})
    refused = [f"{s['file']}: {s['reason']}" for s in rep["sweeps"] if not s.get("available")]
    checks = [f"{s['file']}: {s['coherence']['verdict']}" for s in rep["sweeps"]
              if s.get("coherence")]  # fmt: skip
    st.caption(
        "Q = ∫ i_F dt over each fitted segment, i_F = measured − fitted background − fitted "
        "C_dl·dE/dt; ± is the change of Q when either limit moves by "
        f"{rep['delta_E_V'] * 1e3:g} mV (a baseline uncertainty). Γ_Q = |Q|/nFA"
        + (f" with n = {rep['n']}, A = {rep['area_cm2']:.4g} cm²" if rep.get("n") else "")
        + ". "
        + " ".join(f"{t}." for t in [*notes, *checks, *refused])
        + (f" {rep['series_note']}" if rep.get("series") else "")
    )


def correlation_table(corr: dict[str, dict[str, float]], surface_model: bool) -> pd.DataFrame:
    """Correlation matrix of the fitted parameters, rows and columns with readable labels."""
    df = pd.DataFrame(corr)
    df.columns = [label(k, surface_model) for k in df.columns]
    df.index = [label(k, surface_model) for k in df.index]
    return df


def show_cv_fit(kind: str) -> None:
    """Results of the last voltammetric fit of this model kind, kept across reruns.

    Step 5 of the Fit tab when this run drew steps 1–4 (fit_cv sets FLOW_CV); without data
    on the page only the stale-fit notice is left, as before.
    """
    flow = st.session_state.get(FLOW_CV, False)
    last = st.session_state.get("last_fit")
    if last is None or model_kind(last[1]) != kind:  # another model kind's fit: not here
        if flow:
            section(st, 5, "Results", "todo", "no fit yet: press Fit")
        return
    out, chem, electrode, wave, records, numerics = last
    is_surface = isinstance(chem, SurfaceModel)
    # a pulse fit has no scan rate (the Waveform's is an unused default) and no
    # projected C_dl (held in the model): neither is shown nor written, as batch.py does
    pulse = wave.is_pulse
    if st.session_state.get("last_fit_inputs") != st.session_state.get("fit_inputs"):
        # Model, electrode or files changed since that fit: its numbers and downloads
        # would sit under inputs they do not belong to.
        if flow:
            section(st, 5, "Results", "stale", "from earlier inputs, not shown")
        st.info("Inputs changed since the last fit: press Fit to refit.")
        return
    each = st.session_state.get(EACH_FITS) or {}
    shown_cycle = next((c for c, v in each.items() if v is last), None)
    if flow:
        k = len(out.sweeps)
        section(st, 5, "Results", "done" if out.success else "stale",
                f"{k} file{'s' * (k > 1)} · R² = {out.r2:.4f}"
                + ("" if shown_cycle is None else f" · cycle {shown_cycle} of {len(each)}")
                + ("" if out.success else " · the fit did not converge"))  # fmt: skip
    if shown_cycle is not None:  # `each`: every cycle's fit, then the one shown
        each_panel(each, shown_cycle, is_surface)
    (st.success if out.success else st.warning)(out.message)
    for w in out.warnings:
        st.warning(w)
    edge_note(chem, electrode, [Waveform(**r["waveform"]) for r in records
                                if "waveform" in r])  # fmt: skip
    if out.model is not None:
        model_card(out.model)

    frames = []
    corrected = any(sf.background_A is not None for sf in out.sweeps)
    for sf in out.sweeps:
        # The file name is the identity: a scan-rate label merged two replicates measured
        # at the same rate into one series.
        # With a fitted background both data and fit are shown without it: the
        # residual is the same, and the wave is what the model was compared with.
        bg = sf.background_A if sf.background_A is not None else 0.0
        for curve, current in (("measured", sf.measured_A - bg), ("fit", sf.simulated_A - bg)):
            frames.append(
                pd.DataFrame(
                    {
                        "potential_V": sf.potential,
                        "current_A": current,
                        "file": sf.name,
                        "scan_rate_V_s": math.nan if pulse else sf.scan_rate_V_s,
                        "curve": curve,
                    }
                )
            )
    df = pd.concat(frames, ignore_index=True).reset_index(names="idx")
    shown = dsp.settings()
    plotted, unit = dsp.scaled_currents(df, ["current_A"], shown)  # one scale, all files
    chart = overlay_chart(plotted, [sf.name for sf in out.sweeps], unit, shown)
    left, right = st.columns([3, 2])
    left.altair_chart(chart, width="stretch")
    left.caption(
        "Points: measured. Lines: fit. Each file keeps its colour and dash."
        + (
            " The fitted background is subtracted from both (corrected data): the "
            "residuals below are the same with or without it."
            if corrected
            else ""
        )
    )
    with left:
        resid_unit = fit_residuals(out, records, shown)

    with right:
        st.markdown("**Shared parameters**")
        st.table(
            pd.DataFrame(
                [
                    {
                        "parameter": label(k, is_surface),
                        "value": f"{v:.4g}",
                        "±1σ": f"{out.errors.get(k, float('nan')):.2g}",
                    }
                    for k, v in out.values.items()
                ]
            )
        )
        she = refel.e0_vs_she(out.values, chem, shown.working)
        if she and refel.offset_kind(shown.working) != "zero":
            st.caption("Fitted E⁰ vs SHE: " + ", ".join(
                f"{label(k, is_surface)} = {v:.4g} V" for k, v in she.items()
            ) + f" (offset: {refel.source(shown.working)}). " + refel.LIMITS)  # fmt: skip
        st.markdown("**Per file**")
        st.table(
            pd.DataFrame(
                [
                    {
                        "file": sf.name,
                        **(
                            {}
                            if pulse
                            else {
                                "v (V/s)": f"{sf.scan_rate_V_s:g}",
                                **capacitance_cell(sf, out.capacitance),
                            }
                        ),
                        "R²": f"{sf.r2:.4f}",
                        **({"background": background_text(sf)} if corrected else {}),
                    }
                    for sf in out.sweeps
                ]
            )
        )
        if out.capacitance is not None:
            st.caption(cpe_caption(out.capacitance))
    st.caption(
        f"Global RMSE = {dsp.fmt_si(out.rmse_A, digits=3)} · R² = {out.r2:.5f} · "
        f"{out.n_points} points fitted · {out.n_evaluations} "
        "simulation rounds. Each file is weighted by its own peak current. ±1σ assume "
        "white noise and a correct model; C_dl errors are conditional on the shared "
        "parameters. Treat all of them as lower bounds."
    )
    resolution_report(out.convergence)
    charge = peak_charge_report(out, chem, electrode, wave, records)
    show_peak_charge(charge)
    if out.correlation:
        st.markdown("**Correlation of the fitted parameters**")
        st.dataframe(
            correlation_table(out.correlation, is_surface).style.format("{:.3f}"),
            width="stretch",
        )
    record = {
        "shared": out.values,
        "errors_1sigma": out.errors,
        "errors_1sigma_meaning": ERR_MEANING,
        # User search ranges that narrowed the model's own table; {} = the whole table,
        # as batch.fit_one records it.
        "bounds": {k: list(v) for k, v in st.session_state.get("last_fit_bounds", {}).items()},
        "identifiability_warnings": out.warnings,
        "correlation": out.correlation,
        "model": out.model,
        "per_file": [
            {
                "file": sf.name,
                "scan_rate_V_s": None if pulse else sf.scan_rate_V_s,
                # with a CPE C_dl is NaN: its Q in µF s^(α−1) instead
                **(
                    {}
                    if pulse
                    else {"Cdl_uF": sf.cdl_uF, "Cdl_err_uF": sf.cdl_err_uF}
                    if out.capacitance is None
                    else {"CPE_Q_uF": sf.cpe_Q_uF, "CPE_Q_err_uF": sf.cpe_Q_err_uF}
                ),
                "rmse_A": sf.rmse_A,
                "r2": sf.r2,
                "n_points": sf.n_points,
                # coefficients of background.basis (x = E scaled to [−1, 1] over the file)
                **({"background_coef": sf.background_coef} if sf.background_coef else {}),
            }
            for sf in out.sweeps
        ],
        **({"capacitance": out.capacitance} if out.capacitance is not None else {}),
        # the cell's R_u law and R_p as fitted (fit.FitOutcome.resistance)
        **({"resistance": out.resistance} if out.resistance is not None else {}),
        "n_points": out.n_points,
        "rmse_A": out.rmse_A,
        "r2": out.r2,
        "simulation_rounds": out.n_evaluations,
        "message": out.message,
        "weighting": "each file scaled by its own max |I|",
        "peak_charge": charge,
    }
    she = refel.e0_vs_she(out.values, chem, shown.working)
    if she:  # fitted E⁰ in the working reference above, against SHE here
        record["E0_vs_SHE_V"] = she
    start = st.session_state.get("last_fit_start")
    if start:  # starting values, not results: the fit's values are "shared" above
        record["start_from_diagnostics"] = provenance.start_record(start)
    man = provenance.manifest(chem, electrode, wave, kind="fit", datasets=records, fit=record,
                              numerics=numerics, check=out.convergence,
                              display=dsp.display_record(
                                  shown, model=chem, run_pH=[r.get("pH") for r in records],
                                  current=unit, residual=resid_unit))  # fmt: skip
    # what it records of the files is the whitelist: a session's instrument serial
    # number, start time and measurement title are left out, its method values kept
    man = provenance.redact(man)
    # Long format (one row per point) reads straight into Origin, Excel or pandas.
    curves = df[["file", "scan_rate_V_s", "curve", "potential_V", "current_A"]]
    c1, c2, c3 = st.columns(3)
    c1.download_button(
        "Fit manifest (JSON)",
        json.dumps(man, indent=2, ensure_ascii=False),
        "fit_manifest.json",
        "application/json",
    )
    c2.download_button(
        "Measured + fitted curves (CSV)",
        io.to_csv_bytes(curves),
        "fit_curves.csv",
        "text/csv",
    )
    c3.download_button(
        "Fitted parameters (CSV)",
        io.to_csv_bytes(parameters_table(out, is_surface, pulse=pulse)),
        "fit_parameters.csv",
        "text/csv",
    )
    figures.download(
        c1,
        "Fit figure",
        figures.fit_figure,
        (curves, [sf.name for sf in out.sweeps], shown),
        "fit",
        {**man["display"], "data": "fit_curves.csv"},
        key="fig_fit",
    )
    # Soft Potato's notice under the fit only if Soft Potato computed its runs (the
    # manifest decides: its numerics resolved, and the fit's own model card)
    softpotato_notice(provenance.cites_softpotato(man), "fit")


RESOLUTION_KEY = "fit_resolution_check"


def resolution_toggle() -> bool:
    """The Fit form's switch for the end-of-fit resolution check, on by default."""
    rs.take(RESOLUTION_KEY)
    return st.checkbox(
        "Resolution check after the fit", value=True, key=RESOLUTION_KEY,
        help="Reruns each file once at refined numerics (rtol ÷ 100, mesh twice as fine) "
        "with the best-fit values and reports what moved: one more, slower simulation per "
        "file, not a refit. Turn it off for large batches; the manifest records that it was "
        "off. A resolution check, not an accuracy check.",
    )  # fmt: skip


def _moved(rows: list[dict]) -> str:
    """The quantities of a check's table that moved past their tolerance, as text."""
    out = []
    for r in rows:
        if r["converged"] is not False:
            continue
        name = r["quantity"].split(" (")[0].replace(", max |Δi| / max |i|", "")
        out.append(f"{name} {r['change']:.3g} {r['unit']}" if r["change"] is not None
                   else f"{name} found in one run only")  # fmt: skip
    return ", ".join(out)


def resolution_report(block: dict | None) -> None:
    """One line on the fit's resolution check (FitOutcome.convergence); a warning that
    names each file and what moved when a file is not converged."""
    if not block:  # a fit kept from before the check existed
        return
    if not block.get("checked"):
        st.caption(f"Resolution check: {block['reason']}.")
        return
    fine = block["refined_numerics"]
    how = f"rerun at rtol {fine['rtol']:g}, mesh ×{fine['mesh_refine']:g} with the best-fit values"
    tail = " A resolution check, not an accuracy check." + (
        f" Scope: {block['scope']}." if block.get("scope") else ""
    )
    bad = [d for d in block["datasets"] if not d["converged"]]
    if not bad:
        which = "every file" if len(block["datasets"]) > 1 else "the file"
        st.caption(f"Resolution check ({how}): converged for {which} "
                   f"(in {block.get('seconds', 0):.1f} s).{tail}")  # fmt: skip
        return
    st.warning(
        f"Resolution check ({how}): not converged for "
        + "; ".join(f"{d['dataset']} ({_moved(d['table'])})" for d in bad)
        + ". The fitted values may move with finer numerics: pick a stricter preset under "
        "Numerics in the sidebar and refit." + tail
    )


def each_panel(each: dict, shown: int, is_surface: bool) -> None:
    """`each` cycle: one row per cycle's fit, their parameters as one CSV, and the
    cycle whose full result is drawn below (it becomes last_fit)."""
    rows, tables = [], []
    for c, (out, *_) in each.items():
        row = {"cycle": c, "files": len(out.sweeps)}
        for k, v in out.values.items():
            row[label(k, is_surface)] = f"{v:.4g} ± {out.errors.get(k, math.nan):.2g}"
        row |= {"R²": f"{out.r2:.4f}", "converged": "yes" if out.success else "no"}
        rows.append(row)
        tables.append(parameters_table(out, is_surface).assign(cycle=c))
    st.markdown("**Per cycle**: one fit per cycle, the files' same cycle fitted together.")
    st.table(pd.DataFrame(rows))
    table = pd.concat(tables, ignore_index=True)
    table = table[["cycle", *[c for c in table.columns if c != "cycle"]]]
    st.download_button("Fitted parameters per cycle (CSV)", io.to_csv_bytes(table),
                       "fit_parameters_per_cycle.csv", "text/csv")  # fmt: skip

    def show() -> None:
        st.session_state["last_fit"] = each[st.session_state[EACH_SHOWN]]

    st.session_state[EACH_SHOWN] = shown  # the fit shown, whatever the widget last held
    st.selectbox("Cycle shown below", list(each), key=EACH_SHOWN, on_change=show,
                 format_func=lambda c: f"cycle {c}")  # fmt: skip


# Same qualification as the caption under the fit results, for the CSV read on its own.
ERR_MEANING = (
    "lower bound, not a full uncertainty: 1 sigma assuming white noise and a correct "
    "model; C_dl errors are conditional on the shared parameters"
)


def parameters_table(out, is_surface: bool, pulse: bool = False) -> pd.DataFrame:
    """Fitted values in one long table: shared parameters, then each file's C_dl and fit.

    Columns: table (shared / per_file), key (as in fit.yaml), parameter (readable label),
    file, scan_rate_V_s, value, err_1sigma, err_meaning, rmse_A, r2. Lab units, as in
    the app's tables. err_meaning travels with each error so the CSV read on its own does
    not present ±1σ as a full uncertainty: it is a lower bound, white noise and a correct
    model assumed (ERR_MEANING).
    A pulse fit has no projected C_dl and no scan rate: its per-file rows carry the
    fit (rmse_A, r2) with key, value and scan_rate_V_s empty.
    """
    rows = [
        {"table": "shared", "key": k, "parameter": label(k, is_surface), "value": v,
         "err_1sigma": out.errors.get(k, math.nan)}
        for k, v in out.values.items()
    ]  # fmt: skip
    cap = out.capacitance
    if cap is not None and not cap["alpha_fitted"]:  # held: a value of the fit, no error
        rows.append({"table": "shared", "key": bgm.ALPHA_KEY,
                     "parameter": label(bgm.ALPHA_KEY) + " (held)", "value": cap["alpha"],
                     "err_1sigma": math.nan})  # fmt: skip
    if pulse:
        rows += [
            {"table": "per_file", "parameter": "per-file fit", "file": sf.name,
             "rmse_A": sf.rmse_A, "r2": sf.r2}
            for sf in out.sweeps
        ]  # fmt: skip
    elif cap is None:
        rows += [
            {"table": "per_file", "key": fit.CAPACITANCE, "parameter": "C_dl (µF)",
             "file": sf.name, "scan_rate_V_s": sf.scan_rate_V_s, "value": sf.cdl_uF,
             "err_1sigma": sf.cdl_err_uF, "rmse_A": sf.rmse_A, "r2": sf.r2}
            for sf in out.sweeps
        ]  # fmt: skip
    else:  # key as in fit.yaml (Cdl_uF fits the CPE's Q); Q in µF s^(α−1)
        rows += [
            {"table": "per_file", "key": fit.CAPACITANCE, "parameter": f"CPE Q ({cap['Q_unit']})",
             "file": sf.name, "scan_rate_V_s": sf.scan_rate_V_s, "value": sf.cpe_Q_uF,
             "err_1sigma": sf.cpe_Q_err_uF, "rmse_A": sf.rmse_A, "r2": sf.r2}
            for sf in out.sweeps
        ]  # fmt: skip
    cols = ["table", "key", "parameter", "file", "scan_rate_V_s", "value", "err_1sigma",
            "err_meaning", "rmse_A", "r2"]  # fmt: skip
    df = pd.DataFrame(rows).reindex(columns=cols)
    df["err_meaning"] = ERR_MEANING
    return df
