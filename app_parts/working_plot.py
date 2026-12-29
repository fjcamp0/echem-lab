"""Working plot and segment choice of the Fit tab.

The measured curves are drawn right after loading (step 1), before any fit: every ticked
file overlaid, its segments numbered in recording order (deltaep.segment_bounds, the turn
detection the peak code uses), the curve that is fitted (blank-subtracted when a blank is
matched), the fit windows of step 3 shaded per segment, the points left out of the fit
faded, and the Diagnose baselines and windows of step 2 dashed ("diagnostic only").

A drag on the plot, or two clicks, fill the From/To fields of the target chosen beside it
(a segment's fit window, a Diagnose baseline window, the Diagnose analysis range). They
only fill the numeric fields, which stay editable and are what the fit, the session and
the manifest read: a result never depends on an unrecorded click. AppTest cannot click, so
the selection-to-fields step (apply_selection) is a plain function of the payload
Streamlit returns, tested on its own.

Inputs: the chosen files' arrays, the segment choice, the Diagnose rows and spec.
Outputs: the chart, and session-state values of the window fields.
"""

from __future__ import annotations

import math

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from app_parts import background_panel as bgp
from app_parts import display as dsp
from app_parts import restore as rs
from echemlab import deltaep, fit

# Display only: each file is thinned to about this many points on the plot (never for the
# fit), so a series of long files keeps the page responsive.
PLOT_POINTS = 4000
PLOT_KEY = "fit_working_plot"  # the chart's widget key (its selection state)
TARGET_KEY = "fit_plot_target"  # what a drag or two clicks fill
FILE_KEY = "fit_plot_file"  # the file whose segments are labelled and baselines drawn
PENDING_KEY = "fit_plot_click"  # (target, V) of a first click, waiting for the second
SEEN_KEY = "fit_plot_seen"  # last selection payload applied, per parameter
NOTE_KEY = "fit_plot_note"  # what the last selection did, shown under the plot
# Rounding of a potential read off the plot: 0.1 mV, finer than the fields show (%.3f).
ROUND_V = 4


def seg_keys(k: int) -> tuple[str, str, str]:
    """Session keys of segment k's fit choice: (fitted?, window from, window to)."""
    return f"fit_seg_use_{k}", f"fit_seg_lo_{k}", f"fit_seg_hi_{k}"


# Most waves per sweep Diagnose offers (peaks.MAX_WAVES; not imported, to keep this
# module free of the peak code).
MAX_WAVES = 4
# Baseline methods whose fields a selection fills: windows before, after, two points.
_FIELDS = {"w": ("constant", "linear", "two_sided"), "a": ("two_sided",), "p": ("two_point",)}
_WHAT = {"w": "baseline window (before the peak)", "a": "baseline window (after the peak)",
         "p": "two-point baseline"}  # fmt: skip


def _pk(wave: int) -> str:
    """Key prefix of a Diagnose wave's fields (peaks_panel.wkey): pk_ for wave 1, pk2_..."""
    return "pk_" if wave == 1 else f"pk{wave}_"


def diag_targets(n_waves: int = 1, methods: dict | None = None
                 ) -> dict[str, tuple[str, str, str]]:  # fmt: skip
    """Diagnose fields a selection can fill: {target: (from key, to key, label)}; keys of
    peaks_panel. Per wave and sweep, the windows and points of its baseline method
    (`methods`, {key of the method's selectbox: method}; None = every kind), each wave's
    potential range when there are several, and the analysis range."""
    out = {}
    for wave in range(1, n_waves + 1):
        p = _pk(wave)
        tail = f", wave {wave}" if n_waves > 1 else ""
        if n_waves > 1:
            out[f"{p}rng"] = (f"{p}rng0", f"{p}rng1", f"Diagnose: potential range{tail}")
        for tag, sweep in (("f", "forward"), ("r", "reverse")):
            method = (methods or {}).get(f"{p}base_{tag}")
            for kind, kinds in _FIELDS.items():
                if methods is not None and method not in kinds:
                    continue
                out[f"{p}{kind}:{tag}"] = (f"{p}{kind}{tag}0", f"{p}{kind}{tag}1",
                                           f"Diagnose: {sweep} {_WHAT[kind]}{tail}")  # fmt: skip
    out["pk_crop"] = ("pk_crop0", "pk_crop1", "Diagnose: analysis range")
    return out


DIAG_TARGETS = diag_targets()  # one wave, every kind of field


def targets(n_seg: int, ru: float = 0.0, n_waves: int = 1,
            methods: dict | None = None, fit_targets: bool = True) -> dict[str, str]:  # fmt: skip
    """{target: label} of what a selection on the plot can fill. The plot's potential is
    the recorded one: with Diagnose's E − i·R_u correction on (ru > 0) its baseline windows
    and points are on another axis and are not offered; the ranges (recorded) still are.
    fit_targets False (no model, step 3 not drawn): Diagnose's fields only."""
    out = {}
    if fit_targets:
        out = {f"fit:{k}": f"Fit window of segment {k}" for k in range(1, n_seg + 1)}
        out |= {f"bg:{k}:{j}": f"Background window {j} of segment {k}"
                for k in range(1, n_seg + 1) for j in range(1, bgp.N_WINDOWS + 1)}  # fmt: skip
    return out | {t: lab for t, (_, _, lab) in diag_targets(n_waves, methods).items()
                  if not ru > 0 or t == "pk_crop" or t.endswith("rng")}  # fmt: skip


def target_fields(target: str) -> tuple[str, str, dict]:
    """(from key, to key, other keys to set) of a target: a fit window ticks its segment,
    the analysis range turns its checkbox on."""
    if target.startswith("fit:"):
        use, lo, hi = seg_keys(int(target[4:]))
        return lo, hi, {use: True}
    if target.startswith("bg:"):
        k, j = (int(x) for x in target[3:].split(":"))
        lo, hi = bgp.window_keys(k, j)
        return lo, hi, {bgp.ON_KEY: True}
    lo, hi, _ = diag_targets(MAX_WAVES)[target]
    return lo, hi, ({"pk_crop_on": True} if target == "pk_crop" else {})


def _potential(entry) -> float | None:
    """The potential of a selection entry ({"potential_V": x}), or None."""
    if not isinstance(entry, dict):
        return None
    try:
        x = float(entry.get("potential_V"))
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def apply_selection(state, target: str | None, selection: dict | None) -> str | None:
    """Fill `target`'s From/To fields in `state` from a chart selection; a note, or None.

    `selection` is the `selection` part of the chart's state: {"drag": {"potential_V":
    [a, b]}, "click": [{"potential_V": x, ...}]}. Streamlit returns every parameter's
    current value on each event, so only a parameter that changed since the last call
    (SEEN_KEY) acts: an old click left selected does not refill a field after a drag, or
    after the user typed in it. A drag fills both fields; clicks fill them in pairs (the
    first waits in PENDING_KEY). Potentials are rounded to 0.1 mV.
    """
    selection = selection or {}
    seen = dict(state.get(SEEN_KEY) or {})
    drag, click = selection.get("drag") or {}, selection.get("click") or []
    new_drag, new_click = drag != seen.get("drag"), click != seen.get("click")
    state[SEEN_KEY] = {"drag": drag, "click": click}
    if target is None:
        return None
    pair = None
    if new_drag and isinstance(drag, dict):
        rng = drag.get("potential_V")
        if isinstance(rng, (list, tuple)) and len(rng) == 2:
            a, b = _potential({"potential_V": rng[0]}), _potential({"potential_V": rng[1]})
            if a is not None and b is not None and a != b:
                pair = (a, b)
                state.pop(PENDING_KEY, None)
    if pair is None and new_click and click:
        x = _potential(click[0] if isinstance(click, list) else click)
        if x is None:
            return None
        # the first click waits with its target: one made for another target is dropped
        # (otherwise it would complete the next target's window)
        held = state.get(PENDING_KEY)
        first = held[1] if isinstance(held, tuple) and held[0] == target else None
        if first is None or first == x:
            state[PENDING_KEY] = (target, x)
            return f"First point at {x:.4f} V: click the second one."
        pair = (first, x)
        state.pop(PENDING_KEY, None)
    if pair is None:
        return None
    lo, hi = round(min(pair), ROUND_V), round(max(pair), ROUND_V)
    lo_key, hi_key, more = target_fields(target)
    state[lo_key], state[hi_key] = lo, hi
    for k, v in more.items():
        state[k] = v
    label = targets(99).get(target) or targets(99, n_waves=MAX_WAVES).get(target, target)
    return f"{label}: {lo:.4f} to {hi:.4f} V."


def _on_select() -> None:
    """Chart callback: runs before the script, so it may set the fields drawn above."""
    ss = st.session_state
    event = ss.get(PLOT_KEY) or {}
    ss[NOTE_KEY] = apply_selection(ss, ss.get(TARGET_KEY), event.get("selection"))


# ------------------------------------------------------------------ segments
def segment_labels(E: np.ndarray) -> list[str]:
    """'1: 0.600 → -0.200 V' for every segment of one recorded potential."""
    return [f"{k}: {E[a]:.3f} → {E[b]:.3f} V"
            for k, (a, b) in enumerate(deltaep.segment_bounds(E), start=1)]  # fmt: skip


def fitted_segments(sweep: fit.Sweep) -> np.ndarray:
    """Segment number of each point of a sweep cut to its programmed waveform (as the fit
    numbers them); points past the waveform get 0."""
    E = np.asarray(sweep.potential, float)
    if sweep.time_s is None:
        t = fit.reconstruct_time(E, sweep.wave.scan_rate_V_s)
    else:
        t = np.asarray(sweep.time_s, float) - float(sweep.time_s[0])
    try:
        keep = t <= fit.solution.programme_duration(sweep.wave) * (1 + 1e-9)
    except ValueError:  # a waveform the table holds wrong: every point, as recorded
        keep = np.ones(E.size, bool)
    out = np.zeros(E.size, int)
    n = int(np.argmin(keep)) if not keep.all() else E.size  # keep is a prefix
    out[:n] = deltaep.segment_index(E[:n])
    return out


def sweep_tags(E: np.ndarray) -> dict[str, int]:
    """{"f": segment, "r": segment} of the sweeps the peak code reads (deltaep.sweep_pair)."""
    pair = deltaep.sweep_pair(np.asarray(E, float))
    if isinstance(pair, str):
        return {}
    first = 1 if pair[0] == 0 else 2
    return {"f": first, "r": first + 1}


def diagnose_window(spec, tag: str, ru: float = 0.0) -> tuple[float, float] | None:
    """The fit window a Diagnose sweep suggests: the span of its explicit baseline windows
    (before and after the peak), inside the analysis range; the range alone when no window
    is set; None when neither is. Never a baseline: only where to fit.

    With Diagnose's E − i·R_u correction on (ru > 0) the baseline windows are on the
    corrected potential and the fit windows on the recorded one: only the analysis range,
    set on the recorded potential, is offered.
    """
    if spec is None:
        return None
    _, before, after = spec.sweep(tag)
    wins = [w for w in (before, after) if w is not None] if not ru > 0 else []
    span = (min(w[0] for w in wins), max(w[1] for w in wins)) if wins else None
    if spec.crop is None:
        return span
    if span is None:
        return tuple(spec.crop)
    lo, hi = max(span[0], spec.crop[0]), min(span[1], spec.crop[1])
    return (lo, hi) if lo < hi else None


def copy_help(tag: str | None, available: bool, ru: float = 0.0) -> str:
    """Tooltip of a segment's *Use Diagnose window* button; when it is disabled, why
    (a disabled button must say why)."""
    if not tag:
        return "Diagnose reads the forward and reverse sweeps only."
    if not available:
        if ru > 0:  # baseline windows are on E − i·R_u: only the range is offered
            return ("Nothing to copy yet: with E − i·R_u on, set the analysis range for "
                    "this sweep in step 2 (Peak settings).")  # fmt: skip
        return ("Nothing to copy yet: set a baseline window or analysis range for this "
                "sweep in step 2 (Peak settings).")  # fmt: skip
    return ("Copies the span of this sweep's Diagnose baseline windows (inside the "
            "analysis range) as its fit window. Only the window: the baseline is never "
            "subtracted, since the model simulates that current itself.")  # fmt: skip


def _copy(k: int, window: tuple[float, float]) -> None:
    """Button callback: a Diagnose window becomes segment k's fit window (and ticks it)."""
    use, lo, hi = seg_keys(k)
    st.session_state[use] = True
    st.session_state[lo], st.session_state[hi] = float(window[0]), float(window[1])


# A loaded session's or fit.yaml's explicit choice of segments, kept until files that
# have every one of them are drawn: a segment the files lack is reported, never dropped.
LOADED_KEY = "fit_seg_loaded"


def missing_loaded(n_seg: int) -> list[int]:
    """Segments of a loaded choice that these files (n_seg segments) do not have."""
    return sorted(k for k in st.session_state.get(LOADED_KEY) or [] if k > n_seg)


def raw_fields(n_seg: int) -> tuple:
    """Step 3's fields exactly as held, for the fit fingerprint: an incomplete or inverted
    window must change it although it fits nothing."""
    ss = st.session_state
    fields = tuple(tuple(ss.get(key) for key in seg_keys(k)) for k in range(1, n_seg + 1))
    return fields, tuple(missing_loaded(n_seg))


def current_choice(n_seg: int) -> tuple[tuple[int, ...] | None, dict]:
    """(segments, windows) as step 3's fields hold them, read before step 3 is drawn: the
    fit fingerprint and the Diagnose panel, drawn above it, need them. An incomplete or
    inverted window counts as none here; step 3 reports it and blocks the fit."""
    ss, chosen, windows = st.session_state, [], {}
    for k in range(1, n_seg + 1):
        use, lo_key, hi_key = seg_keys(k)
        for key in (use, lo_key, hi_key):
            rs.take(key)
        if not ss.get(use, True):
            continue
        chosen.append(k)
        lo, hi = ss.get(lo_key), ss.get(hi_key)
        if lo is not None and hi is not None and lo < hi:
            windows[k] = (float(lo), float(hi))
    chosen += missing_loaded(n_seg)  # as segment_controls counts them: blocked
    return (None if len(chosen) == n_seg else tuple(chosen)), windows


def segment_controls(n_seg: int, labels: list[str], tags: dict[str, int], spec,
                     lsv: bool, ru: float = 0.0
                     ) -> tuple[tuple[int, ...] | None, dict, str | None]:  # fmt: skip
    """Step 3: which segments are fitted and a window per segment.

    Returns (segments, windows, error): segments None when every segment is fitted;
    windows {segment: (lo, hi)} of the fitted segments that have one; error names an
    empty choice or a window with From ≥ To (the Fit button is then disabled).
    """
    st.caption(
        "Tick the segments to fit (numbered in recording order, as on the plot) and, if "
        "needed, a window per segment; empty fields fit the whole segment. The whole scan "
        "is still simulated (a CV depends on its history): only the residual, C_dl, the "
        "per-file scale, R² and the point count use the selected points. A drag or two "
        "clicks on the plot fill a window."
        + ("" if lsv else " A two-segment CV: 1 is the forward sweep, 2 the reverse one.")
    )
    chosen, windows, errors = [], {}, []
    by_seg = {v: t for t, v in tags.items()}
    for k in range(1, n_seg + 1):
        use, lo_key, hi_key = seg_keys(k)
        for key in (use, lo_key, hi_key):
            rs.take(key)  # a loaded session's value, or the last one drawn
        st.session_state.setdefault(use, True)  # no value= below: callbacks set it too
        c0, c1, c2, c3 = st.columns([3, 2, 2, 2])
        label = labels[k - 1] if k <= len(labels) else f"{k}"
        on = c0.checkbox(f"Segment {label}", key=use)
        lo = c1.number_input("From (V)", value=None, format="%.3f", key=lo_key,
                             placeholder="segment start", disabled=not on)  # fmt: skip
        hi = c2.number_input("To (V)", value=None, format="%.3f", key=hi_key,
                             placeholder="segment end", disabled=not on)  # fmt: skip
        tag = by_seg.get(k)
        suggestion = diagnose_window(spec, tag, ru) if tag else None
        c3.button(
            "Use Diagnose window", key=f"fit_seg_copy_{k}", disabled=suggestion is None,
            on_click=_copy, args=(k, suggestion or (0.0, 0.0)),
            help=copy_help(tag, suggestion is not None, ru),
        )  # fmt: skip
        if not on:
            continue
        chosen.append(k)
        if lo is None and hi is None:
            continue
        if lo is None or hi is None:
            errors.append(f"segment {k}: give both From and To, or neither")
        elif hi <= lo:
            errors.append(f"segment {k}: the window needs From < To")
        else:
            windows[k] = (float(lo), float(hi))
    missing = missing_loaded(n_seg)
    if missing:
        # A loaded choice naming a segment these files lack is kept and reported, not
        # dropped (fit_sweeps refuses it too).
        names = ", ".join(map(str, missing))
        chosen += missing
        errors.append(f"the loaded choice names segment {names}, which these files lack "
                      f"(they have {n_seg})")  # fmt: skip
        st.button(f"Drop segment {names} from the loaded choice", key="fit_seg_drop",
                  on_click=lambda: st.session_state.pop(LOADED_KEY, None))  # fmt: skip
    else:
        st.session_state.pop(LOADED_KEY, None)  # the choice now lives in the fields
    if not chosen:
        errors.append("tick at least one segment")
    error = "; ".join(errors) or None
    segments = None if len(chosen) == n_seg else tuple(chosen)
    return segments, windows, error


# ------------------------------------------------------------------ the plot
def plot_frame(curves: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
               first_sign: dict[str, float]) -> pd.DataFrame:  # fmt: skip
    """Long table of the plot: (file, E, I, segment number, fitted mask) per curve, thinned
    to PLOT_POINTS per file for display. A 'run' counts the stretches of constant
    (segment, fitted), so lines break where a segment or a window starts."""
    frames = []
    for name, E, i, seg, fitted in curves:
        step = max(1, math.ceil(E.size / PLOT_POINTS))
        idx = np.arange(0, E.size, step)
        if idx[-1] != E.size - 1:
            idx = np.append(idx, E.size - 1)
        s, f = seg[idx], fitted[idx]
        bounds = deltaep.segment_bounds(E)
        sign = first_sign.get(name, 1.0)
        dirs = {k: ("forward" if np.sign(E[b] - E[a]) == sign else "reverse")
                for k, (a, b) in enumerate(bounds, start=1)}  # fmt: skip
        change = np.r_[True, (np.diff(s) != 0) | (np.diff(f.astype(int)) != 0)]
        frames.append(pd.DataFrame({
            "file": name, "potential_V": E[idx], "current_A": i[idx], "segment": s,
            "sweep": [dirs.get(int(k), "forward") for k in s], "fitted": f,
            "run": np.cumsum(change),
        }))  # fmt: skip
    return pd.concat(frames, ignore_index=True).reset_index(names="idx")


def working_chart(frame: pd.DataFrame, names: list[str], shown: dsp.Display,
                  windows: dict[int, tuple[float, float]], labelled: str | None,
                  diagnostics: list[pd.DataFrame], diag_windows: list[tuple[str, float]],
                  blanked: bool, bg_windows: dict | None = None,
                  bg_line: tuple[np.ndarray, np.ndarray] | None = None,
                  marks: pd.DataFrame | None = None
                  ) -> alt.LayerChart:  # fmt: skip
    """The working plot: curves (fitted points solid, left-out ones faded; forward solid,
    reverse dashed), fit windows shaded, Diagnose baselines and windows dashed, the
    Diagnose peaks of the labelled file (`marks`, peak_marks), its segment numbers, and the
    drag and click selections."""
    plotted, unit = dsp.scaled_currents(frame, ["current_A"], shown)
    factor = dsp.si_scale(frame[["current_A"]].to_numpy(), "A")[1]  # scaled_currents' own
    x_title, y_title = dsp.potential_title(shown), dsp.current_title(unit, shown)
    # Tick format from everything drawn on each axis, the same on every layer (baselines,
    # marks and windows count too)
    xs, ys = [plotted["potential_V"].to_numpy()], [plotted["current_A"].to_numpy()]
    xs += [np.ravel(list(windows.values())), np.ravel([w for v in (bg_windows or {}).values()
                                                       for w in v]),
           np.array([e for _, e in diag_windows], dtype=float)]  # fmt: skip
    if bg_line is not None:
        xs.append(np.asarray(bg_line[0], float))
        ys.append(np.asarray(bg_line[1], float) / factor)
    for d in diagnostics + ([marks] if marks is not None and not marks.empty else []):
        xs.append(d["E"].to_numpy(float))
        ys.append(d["I"].to_numpy(float) / factor)
    xa = dsp.axis_kw(np.concatenate([np.asarray(a, float).ravel() for a in xs]))
    ya = dsp.axis_kw(np.concatenate([np.asarray(a, float).ravel() for a in ys]))
    x = alt.X("potential_V:Q", title=x_title, **xa)
    y = alt.Y("current_A:Q", title=y_title, **ya)
    color = alt.Color("file:N", title="file", sort=None,
                      scale=alt.Scale(domain=list(names), range=dsp.FILE_PALETTE))  # fmt: skip
    dash = alt.StrokeDash("sweep:N", title="sweep", sort=["forward", "reverse"],
                          scale=alt.Scale(domain=["forward", "reverse"],
                                          range=[[1, 0], [6, 3]]))  # fmt: skip
    tooltip = ["file:N", "segment:Q", "sweep:N", alt.Tooltip("potential_V:Q", format=".4f"),
               alt.Tooltip("current_A:Q", format=".4g", title=f"I ({unit})")]  # fmt: skip
    base = alt.Chart(plotted).encode(x=x, y=y, color=color, strokeDash=dash, order="idx:Q")
    faded = base.mark_line(opacity=0.25, strokeWidth=1).encode(detail="segment:N")
    used = (base.transform_filter(alt.datum.fitted).mark_line(strokeWidth=1.6)
            .encode(detail="run:N", tooltip=tooltip))  # fmt: skip
    layers = []
    if windows:
        band = pd.DataFrame([{"lo": lo, "hi": hi, "what": f"fit window, segment {k}"}
                             for k, (lo, hi) in sorted(windows.items())])  # fmt: skip
        layers.append(alt.Chart(band).mark_rect(color="#999999", opacity=0.12)
                      .encode(x=alt.X("lo:Q", title=x_title, **xa), x2="hi:Q",
                              tooltip="what:N"))  # fmt: skip
    if bg_windows:
        band = pd.DataFrame([{"lo": lo, "hi": hi, "what": f"background window, segment {k}"}
                             for k, wins in sorted(bg_windows.items())
                             for lo, hi in wins])  # fmt: skip
        layers.append(alt.Chart(band).mark_rect(color="#d08c00", opacity=0.15)
                      .encode(x=alt.X("lo:Q", title=x_title, **xa), x2="hi:Q",
                              tooltip="what:N"))  # fmt: skip
    layers += [faded, used]
    if bg_line is not None:
        E_bg, I_bg = bg_line
        step = max(1, math.ceil(E_bg.size / PLOT_POINTS))
        line = pd.DataFrame({"E": E_bg[::step], "I": I_bg[::step] * shown.sign / factor,
                             "what": "background preview (windows only, before the fit)"}
                            ).reset_index(names="idx")  # fmt: skip
        layers.append(alt.Chart(line).mark_line(color="#d08c00", strokeDash=[5, 3],
                                                strokeWidth=1.4)
                      .encode(x=alt.X("E:Q", title=x_title, **xa),
                              y=alt.Y("I:Q", title=y_title, **ya),
                              order="idx:Q", tooltip="what:N"))  # fmt: skip
    for d in diagnostics:
        d = d.assign(I=d["I"] * shown.sign / factor)
        layers.append(alt.Chart(d).mark_line(color="#333333", strokeDash=[3, 3],
                                             strokeWidth=1)
                      .encode(x=alt.X("E:Q", title=x_title, **xa),
                              y=alt.Y("I:Q", title=y_title, **ya),
                              detail="sweep:N", order="idx:Q",
                              tooltip=["what:N", "sweep:N"]))  # fmt: skip
    if diag_windows:
        rules = pd.DataFrame([{"E": e, "what": f"{w} (diagnostic only)"} for w, e in diag_windows])
        layers.append(alt.Chart(rules).mark_rule(color="#333333", strokeDash=[2, 4])
                      .encode(x=alt.X("E:Q", title=x_title, **xa),
                              tooltip="what:N"))  # fmt: skip
    if marks is not None and not marks.empty:
        m = marks.assign(I=marks["I"] * shown.sign / factor)
        layers.append(alt.Chart(m).mark_point(shape="diamond", size=110, filled=True,
                                              color="#000000")
                      .encode(x=alt.X("E:Q", title=x_title, **xa),
                              y=alt.Y("I:Q", title=y_title, **ya),
                              tooltip=["peak:N"]))  # fmt: skip
    pick = plotted if labelled is None else plotted[plotted["file"] == labelled]
    if labelled is not None and not pick.empty:
        mid = _segment_midpoints(pick)
        layers.append(alt.Chart(mid).mark_text(fontWeight="bold", dy=-10, color="#000000")
                      .encode(x=alt.X("potential_V:Q", title=x_title, **xa),
                              y=alt.Y("current_A:Q", title=y_title, **ya),
                              text="label:N"))  # fmt: skip
    drag = alt.selection_interval(name="drag", encodings=["x"])
    click = alt.selection_point(name="click", fields=["potential_V"], on="click",
                                nearest=True, clear="dblclick")  # fmt: skip
    hits = (alt.Chart(pick).mark_point(opacity=0, size=40)
            .encode(x=x, y=y).add_params(drag, click))  # fmt: skip
    layers.append(hits)
    title = "Measured curves" + (" (blank subtracted where matched)" if blanked else "")
    return alt.layer(*layers).properties(title=title, height=380)


def _segment_midpoints(frame: pd.DataFrame) -> pd.DataFrame:
    """One point per segment (its middle sample), labelled with the segment number."""
    rows = []
    for k, g in frame.groupby("segment", sort=True):
        if k == 0:
            continue
        r = g.iloc[len(g) // 2]
        rows.append({"potential_V": r["potential_V"], "current_A": r["current_A"],
                     "label": str(int(k))})  # fmt: skip
    return pd.DataFrame(rows, columns=["potential_V", "current_A", "label"])


def peak_marks(rows: list[dict] | None, name: str | None, ru: float = 0.0) -> pd.DataFrame:
    """The Diagnose peaks of one file (data rows of peaks_panel), one per wave, cycle and sweep:
    E, I (A, IUPAC: its baseline at E_p plus I_p) and a label. With E − i·R_u on (ru > 0)
    a peak is placed at its recorded potential, the axis of the working plot."""
    out = []
    for r in rows or []:
        if r.get("source") != "data" or r.get("file") != name:
            continue
        wave = f"wave {r.get('wave', 1)} " if r.get("wave_range_V") is not None else ""
        if r.get("cycle", 1) > 1 or r.get("cycle_note"):  # every cycle read
            wave = f"cycle {r['cycle']} {wave}"
        for tag, sweep in (("f", "forward"), ("r", "reverse")):
            if r.get(f"{tag}_status") != "ok" or f"{tag}_E" not in r:
                continue
            E, base = np.ravel(r[f"{tag}_E"]), np.ravel(r[f"{tag}_base"])
            ep, ip = r[f"{tag}_Ep_V"], r[f"{tag}_Ip_A"]
            o = np.argsort(E, kind="stable")
            at = float(np.interp(ep, E[o], base[o])) + ip
            x = r.get(f"{tag}_Ep_recorded_V", ep) if ru > 0 else ep
            out.append({"E": x, "I": at,
                        "peak": f"{wave}{sweep} peak: Ep = {ep:.4f} V, Ip = "
                                f"{ip:.4g} A"})  # fmt: skip
    return pd.DataFrame(out, columns=["E", "I", "peak"])


def diagnostic_layers(rows: list[dict] | None, name: str | None, spec,
                      ru: float = 0.0
                      ) -> tuple[list[pd.DataFrame], list[tuple[str, float]]]:  # fmt: skip
    """The Diagnose baselines of one file (data rows of peaks_panel) and the explicit
    windows of the spec, for the working plot; currents in A, IUPAC."""
    lines, rules = [], []
    for r in rows or []:
        if r.get("source") != "data" or r.get("file") != name:
            continue
        for tag, sweep in (("f", "forward"), ("r", "reverse")):
            if f"{tag}_E" not in r:
                continue
            E, base = np.ravel(r[f"{tag}_E"]), np.ravel(r[f"{tag}_base"])
            lines.append(pd.DataFrame({"E": E, "I": base, "sweep": sweep,
                                       "what": "Diagnose baseline (diagnostic only)"})
                         .reset_index(names="idx"))  # fmt: skip
    if spec is not None and not ru > 0:
        for tag, sweep in (("f", "forward"), ("r", "reverse")):
            _, before, after = spec.sweep(tag)
            for w, where in ((before, "before"), (after, "after")):
                if w is not None:
                    rules += [(f"{sweep} baseline window {where} the peak", e) for e in w]
            points = spec.points(tag) if hasattr(spec, "points") else None
            if points is not None:  # a two-point baseline's potentials
                rules += [(f"{sweep} two-point baseline", e) for e in points]
    if spec is not None and spec.crop is not None:
        rules += [("analysis range", e) for e in spec.crop]
    return lines, rules


def working_plot(slot, curves, names: list[str], n_seg: int, windows: dict,
                 rows: list[dict] | None, spec, blanked: bool,
                 ru: float = 0.0, bg_windows: dict | None = None,
                 bg_lines: dict | None = None, fit_targets: bool = True) -> None:  # fmt: skip
    """Draw the working plot into `slot` (a container reserved under step 1), with the
    target and file selectors beside it. bg_windows: the background windows of step 3;
    bg_lines: {file: (E, baseline)} previews (background_panel.preview); fit_targets: offer
    step 3's windows as targets (not while the model is incomplete)."""
    if not curves:
        return
    with slot:
        st.markdown("**Working plot** — every ticked file; "
                    + ("solid lines are fitted, faded ones are left out (segment unticked, "
                       "or outside its window)." if fit_targets else
                       "the fit's windows come with a complete model (step 3)."))  # fmt: skip
        left, right = st.columns([4, 1])
        ss = st.session_state
        n_waves = int(ss.get("pk_nwaves", 1) or 1)
        methods = {f"{_pk(w)}base_{t}": ss.get(f"{_pk(w)}base_{t}", d)
                   for w in range(1, n_waves + 1)
                   for t, d in (("f", "linear"), ("r", "two_sided"))}  # fmt: skip
        opts = targets(n_seg, ru, n_waves, methods, fit_targets)
        if st.session_state.get(TARGET_KEY) not in opts:
            st.session_state[TARGET_KEY] = next(iter(opts))
        right.selectbox("A drag or two clicks fill", list(opts), key=TARGET_KEY,
                        # a first click waits for its own target only
                        on_change=lambda: st.session_state.pop(PENDING_KEY, None),
                        format_func=opts.get)  # fmt: skip
        if st.session_state.get(FILE_KEY) not in names:
            st.session_state[FILE_KEY] = names[0]
        labelled = right.selectbox("Segments and baselines of", names, key=FILE_KEY)
        right.caption("Drag across the plot, or click two points, to fill the From/To "
                      "fields of the choice above. The fields stay editable; the fit "
                      "reads them, never the click.")  # fmt: skip
        first_sign = {}
        for name, E, *_ in curves:
            moved = np.flatnonzero(np.abs(E - E[0]) > deltaep.TURN_TOL_V)
            first_sign[name] = 1.0 if moved.size and E[moved[0]] > E[0] else -1.0
        frame = plot_frame(curves, first_sign)
        # with E − i·R_u on, Diagnose's baselines and windows live on the corrected
        # potential: not drawn on this recorded-potential plot (the range still is)
        lines, rules = diagnostic_layers(rows if not ru > 0 else None, labelled, spec, ru)
        chart = working_chart(frame, names, dsp.settings(), windows, labelled, lines, rules,
                              blanked, bg_windows, (bg_lines or {}).get(labelled),
                              marks=peak_marks(rows, labelled, ru))  # fmt: skip
        left.altair_chart(chart, key=PLOT_KEY, on_select=_on_select,
                          selection_mode=["drag", "click"], width="stretch")  # fmt: skip
        note = st.session_state.get(NOTE_KEY)
        if note:
            left.caption(note)
        left.caption(
            "Segments numbered in recording order on the chosen file (forward solid, "
            "reverse dashed). Shaded: fit windows. Dashed grey: Diagnose baselines and "
            "windows, diagnostic only (never subtracted before the fit). Black diamonds: "
            "the Diagnose peaks (step 2's table)."
            + (" Orange: background windows, and the background fitted to their raw "
               "current alone (a preview: the fit re-estimates it with the model)."
               if bg_windows else "")
            + (" Long files are thinned on screen only; the fit uses every point."
               if any(c[1].size > PLOT_POINTS for c in curves) else "")
        )  # fmt: skip
