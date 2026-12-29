"""Publication figures: SVG, PNG or PDF of the app's main plots in one fixed style.

The screen draws with Altair in the browser; a file needs a renderer on this side, and
matplotlib is a declared dependency. Every figure is built from the DataFrame its CSV
exports, with the axis titles, SI prefix, sign and decimal-or-scientific ticks of
`display.py` and the per-file colours and dashes of the Fit plots, so the picture and the
numbers next to it cannot disagree. Nothing here changes a frame it is given.

Inputs:  the exported DataFrames (SI, IUPAC) and the Display choices.
Outputs: figure bytes for a download button; the display record in the file's metadata.
"""

from __future__ import annotations

import hashlib
import io as _io
import json
import threading

import pandas as pd
import streamlit as st
from matplotlib.figure import Figure
from matplotlib.ticker import ScalarFormatter

from app_parts import display as dsp

CM = 1 / 2.54  # inches per cm
WIDTH_CM = 8.5  # one journal column (ACS, RSC, Elsevier single column: 8.3-8.5 cm)
HEIGHT_CM = 6.4  # 4:3 of the width: room for a legend under four files
FONT_PT = 8  # smallest size most journals accept at print width
LINE_PT = 1.0
PNG_DPI = 600  # line-art resolution most journals ask for

# One style for every figure. DejaVu Sans ships with matplotlib, so the PNG and PDF look
# the same on every machine; the SVG keeps text as text (editable), named in that family.
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": FONT_PT,
    "axes.titlesize": FONT_PT,
    "axes.labelsize": FONT_PT,
    "xtick.labelsize": FONT_PT,
    "ytick.labelsize": FONT_PT,
    "legend.fontsize": FONT_PT,
    "legend.title_fontsize": FONT_PT,
    "lines.linewidth": LINE_PT,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "legend.frameon": False,
    "svg.fonttype": "none",  # text stays text: titles searchable and editable
    "svg.hashsalt": "echem-lab",  # stable ids: the same data give the same file
    "pdf.fonttype": 42,  # TrueType embedded, editable in Illustrator
    "path.simplify": True,
}

MIME = {"SVG": "image/svg+xml", "PNG": "image/png", "PDF": "application/pdf"}

# rc_context swaps process-wide rcParams: two Streamlit sessions building figures at once
# would restore each other's settings mid-figure. One lock, held while a figure
# is built and while it is saved; reentrant, as download() holds it over both.
_RC_LOCK = threading.RLock()


def styles(names: list[str]) -> dict[str, tuple[str, tuple]]:
    """{name: (colour, dash)} in the order of display.trace_style: the same look as on
    screen."""
    out = {}
    for k, name in enumerate(names):
        dash = dsp.FILE_DASHES[k % len(dsp.FILE_DASHES)]
        # Altair's [1, 0] is solid ("-"; an empty on-off tuple is not); matplotlib wants
        # the others as (offset, on-off sequence) in line widths
        out[name] = (dsp.FILE_PALETTE[k % len(dsp.FILE_PALETTE)],
                     "-" if dash == [1, 0] else (0, tuple(dash)))  # fmt: skip
    return out


def _figure() -> Figure:
    """An empty figure of the fixed size, its axes laid out with the fixed style."""
    fig = Figure(figsize=(WIDTH_CM * CM, HEIGHT_CM * CM), layout="constrained")
    fig.add_subplot()
    return fig


def _ticks(axis, values) -> None:
    """Scientific ticks on one matplotlib axis exactly when the screen uses them
    (display.axis_notation): a ×10ⁿ multiplier in math text over plain mantissas.

    Matplotlib's own formatter would add a multiplier or an offset of its own (a narrow
    range near 0.5, say), which the screen never shows: both are turned off, so a decimal
    axis stays decimal and a scientific one has only its ×10ⁿ."""
    scientific = dsp.axis_notation(values) == dsp.SCIENTIFIC
    # math text only for the ×10ⁿ: decimal labels stay plain text
    fmt = ScalarFormatter(useOffset=False, useMathText=scientific)
    if scientific:
        fmt.set_powerlimits((0, 0))  # always a power of ten: the decision was made above
    else:
        fmt.set_scientific(False)
    axis.set_major_formatter(fmt)


def _finish(fig: Figure, x_title: str, y_title: str, legend_title: str | None,
            x_values=(), y_values=()) -> Figure:  # fmt: skip
    """Axis titles, tick format from the plotted values and, when the traces are named
    (files, swept values), a legend: one file keeps its name too, as on screen."""
    ax = fig.axes[0]
    ax.set_xlabel(x_title)
    ax.set_ylabel(y_title)
    _ticks(ax.xaxis, x_values)
    _ticks(ax.yaxis, y_values)
    handles, _ = ax.get_legend_handles_labels()
    if handles:
        ax.legend(title=legend_title, loc="best")
    return fig


def render(build, *args, **kwargs) -> Figure:
    """Call a figure builder under the fixed style (rc applies when artists are made)."""
    import matplotlib as mpl

    with _RC_LOCK, mpl.rc_context(STYLE):
        return build(*args, **kwargs)


def to_bytes(fig: Figure, fmt: str, record: dict | None = None) -> bytes:
    """The figure as SVG, PNG or PDF bytes; `record` (the display record and the data it
    was drawn from) goes into the file's own metadata."""
    import matplotlib as mpl

    fmt = fmt.lower()
    text = json.dumps(record or {}, ensure_ascii=False)
    meta = {
        "svg": {"Title": "echem-lab figure", "Description": text, "Date": None},
        "png": {"Title": "echem-lab figure", "Description": text},
        "pdf": {"Title": "echem-lab figure", "Subject": text, "CreationDate": None},
    }[fmt]
    buf = _io.BytesIO()
    with _RC_LOCK, mpl.rc_context(STYLE):
        fig.savefig(buf, format=fmt, dpi=PNG_DPI, metadata=meta)
    return buf.getvalue()


# ------------------------------------------------------------------ the four figures
def _curve(df: pd.DataFrame, x: str, display: dsp.Display) -> Figure:
    """One simulated curve: current against potential or time; chronocoulometry's charge
    against time when the frame holds it (as on screen, q in C)."""
    if "charge_C" in df:
        fig = _figure()
        fig.axes[0].plot(df["time_s"], df["charge_C"], color=dsp.SINGLE_COLOUR)
        return _finish(fig, dsp.x_title("time_s", display), "q / C", None,
                       df["time_s"], df["charge_C"])  # fmt: skip
    shown, unit = dsp.scaled_currents(df, ["current_A"], display)
    fig = _figure()
    fig.axes[0].plot(shown[x], shown["current_A"], color=dsp.SINGLE_COLOUR)  # as on screen
    return _finish(fig, dsp.x_title(x, display), dsp.current_title(unit, display), None,
                   shown[x], shown["current_A"])  # fmt: skip


def simulate_figure(df: pd.DataFrame, x: str, display: dsp.Display) -> Figure:
    """Simulate tab: the curve of simulation.csv."""
    return render(_curve, df, x, display)


def _series(curves: pd.DataFrame, x: str, name: str, display: dsp.Display) -> Figure:
    """One line per swept value, in sweep order, Okabe–Ito colours and dashes."""
    shown, unit = dsp.scaled_currents(curves, ["current_A"], display)
    values = sorted(shown["value"].unique())
    look = styles([f"{v:.4g}" for v in values])
    fig = _figure()
    for v in values:
        part = shown[shown["value"] == v]
        colour, dash = look[f"{v:.4g}"]
        fig.axes[0].plot(part[x], part["current_A"], color=colour, linestyle=dash,
                         label=f"{v:.4g}")  # fmt: skip
    return _finish(fig, dsp.x_title(x, display), dsp.current_title(unit, display), name,
                   shown[x], shown["current_A"])  # fmt: skip


def series_figure(curves: pd.DataFrame, x: str, name: str, display: dsp.Display) -> Figure:
    """Series tab: the curves of series_curves.csv, labelled by the swept value."""
    return render(_series, curves, x, name, display)


def _fit(curves: pd.DataFrame, names: list[str], display: dsp.Display) -> Figure:
    """Measured as points, fit as lines, each file in its Fit-plot colour and dash."""
    shown, unit = dsp.scaled_currents(curves, ["current_A"], display)
    look = styles(names)
    fig = _figure()
    ax = fig.axes[0]
    for name in names:
        colour, dash = look[name]
        part = shown[shown["file"] == name]
        meas, fit = part[part["curve"] == "measured"], part[part["curve"] == "fit"]
        ax.plot(meas["potential_V"], meas["current_A"], linestyle="none", marker="o",
                markersize=1.2, alpha=0.5, color=colour)  # fmt: skip
        ax.plot(fit["potential_V"], fit["current_A"], color=colour, linestyle=dash, label=name)
    return _finish(fig, dsp.potential_title(display), dsp.current_title(unit, display), "file",
                   shown["potential_V"], shown["current_A"])  # fmt: skip


def fit_figure(curves: pd.DataFrame, names: list[str], display: dsp.Display) -> Figure:
    """Fit results: fit_curves.csv as points (measured) and lines (fit)."""
    return render(_fit, curves, names, display)


def _residuals(frame, x, x_title, y, y_title, names, window) -> Figure:
    """Residual per file, a zero line and the fit window shaded, as on screen."""
    look = styles(names)
    fig = _figure()
    ax = fig.axes[0]
    for w in dsp.bands(window):
        ax.axvspan(min(w), max(w), color="#999999", alpha=0.15, linewidth=0)
    ax.axhline(0.0, color="#666666", linewidth=0.6)
    for name in names:
        colour, dash = look[name]
        part = frame[frame["file"] == name].sort_values("idx")
        if "in_window" in part and not part["in_window"].all():
            # as on screen: points not fitted faded, fitted ones solid
            ax.plot(part[x], part[y], color=colour, linestyle=dash, alpha=0.25)
            used = part[y].where(part["in_window"].astype(bool))
            ax.plot(part[x], used, color=colour, linestyle=dash, label=name)
        else:
            ax.plot(part[x], part[y], color=colour, linestyle=dash, label=name)
    return _finish(fig, x_title, y_title, "file", frame[x], frame[y])


def residual_figure(
    frame: pd.DataFrame, x: str, x_title: str, y: str, y_title: str, names: list[str],
    window: tuple[float, float] | None = None,
) -> Figure:  # fmt: skip
    """The residual plot's own frame (already in display units) with its titles."""
    return render(_residuals, frame, x, x_title, y, y_title, names, window)


# ------------------------------------------------------------------ app side
def format_choice() -> str:
    """The figure format chosen in Sidebar → Display (SVG before it is drawn)."""
    fmt = st.session_state.get(dsp.FIGURE_KEY, "SVG")
    return fmt if fmt in dsp.FIGURE_FORMATS else "SVG"


BUILDERS = {}  # name → figure builder; filled below, read by figure_bytes


def _frame_digest(df: pd.DataFrame) -> str:
    """Every value, column name and dtype of a frame: Streamlit hashes only a 10 000-row
    sample of a frame over 50 000 rows, so a changed unsampled point would reuse a stale
    figure."""
    h = hashlib.sha256(pd.util.hash_pandas_object(df, index=True).to_numpy().tobytes())
    h.update(repr((list(df.columns), [str(t) for t in df.dtypes])).encode())
    return h.hexdigest()


@st.cache_data(max_entries=32, show_spinner=False, hash_funcs={pd.DataFrame: _frame_digest})
def figure_bytes(builder: str, args: tuple, fmt: str, record_json: str) -> bytes:
    """The file of one figure, cached on its data, display, format and record: reruns and
    unrelated widget changes reuse it instead of drawing again (a 600 dpi PNG is ~3 Mpx)."""
    with _RC_LOCK:
        return to_bytes(BUILDERS[builder](*args), fmt, json.loads(record_json))


def download(container, label: str, builder, args: tuple, stem: str, record: dict,
             key: str) -> None:  # fmt: skip
    """A 'Figure (SVG)' button under a plot: builder(*args) in the Sidebar's format."""
    fmt = format_choice()
    try:
        data = figure_bytes(builder.__name__, args, fmt,
                            json.dumps(record, ensure_ascii=False, sort_keys=True))  # fmt: skip
    except (ValueError, RuntimeError) as exc:  # a plot matplotlib cannot draw: say so
        container.caption(f"{label}: no figure ({exc}).")
        return
    container.download_button(f"{label} ({fmt})", data, f"{stem}.{fmt.lower()}",
                              MIME[fmt], key=key)  # fmt: skip


BUILDERS.update({f.__name__: f for f in (simulate_figure, series_figure, fit_figure,
                                         residual_figure)})  # fmt: skip
