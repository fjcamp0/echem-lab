"""Display units, sign convention and reference electrode: presentation only.

Every curve the app computes or reads is SI (A, V, s, C) with the IUPAC sign (anodic
current positive), and every export stays that way. This module only decides how a plot
or a number is *shown*: one SI prefix per plot (`si_scale`), the sign convention chosen in
the sidebar, axis titles that name the reference electrode, decimal or scientific ticks per
axis (`axis_notation`), and the record of those
choices that each manifest carries (`display_record`).

Inputs:  arrays in SI units; the sidebar's Display choices in session state.
Outputs: scaled copies for charts, formatted strings, a dict for the manifests.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from echemlab import reference as refel

# Prefixes offered for a plotted or reported quantity, smallest first.
PREFIXES = (("p", 1e-12), ("n", 1e-9), ("µ", 1e-6), ("m", 1e-3), ("", 1.0))

# Fallback when there is nothing to scale by (all zero or NaN): the bench's usual range.
FALLBACK_PREFIX = ("µ", 1e-6)

IUPAC = "iupac"
US = "us"
CONVENTIONS = {
    IUPAC: "Anodic positive (IUPAC)",
    US: "Cathodic positive (US)",
}

UNSPECIFIED = "unspecified"

# Okabe & Ito (2008), "Color Universal Design": distinguishable under the common colour
# vision deficiencies. Yellow goes last: it is the weakest on a white background. Shared by
# the Fit and Series plots and the exported figures (figures.py), so a file or a swept
# value looks the same on screen and on paper.
FILE_PALETTE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00",
                "#000000", "#F0E442"]  # fmt: skip
# One dash pattern per trace as well, so traces stay apart without colour (redundant
# encoding). Seven patterns against eight colours: a pair repeats only after 56 traces.
FILE_DASHES = [[1, 0], [6, 3], [2, 2], [8, 3, 2, 3], [4, 4], [12, 4], [6, 2, 2, 2, 2, 2]]
# A single curve (Simulate) on screen and in its figure.
SINGLE_COLOUR = FILE_PALETTE[0]

REF_KEY = "display_reference"  # the Custom label (the only field in sessions saved earlier)
REF_CHOICE_KEY = "display_reference_choice"  # SHE, a tabulated electrode, RHE or Custom
REF_OFFSET_KEY = "display_reference_offset"  # Custom offset vs SHE, V; empty = none
SIGN_KEY = "display_sign"
FIGURE_KEY = "figure_format"
FIGURE_FORMATS = ("SVG", "PNG", "PDF")  # figure downloads (app_parts/figures.py)

# What each manifest says about the numbers it carries next to the display record.
EXPORT_NOTE = (
    "Display choices only: exported curves and fitted values stay in SI units (A, V, s, C) "
    "with the IUPAC sign (anodic positive), whatever the plots showed."
)


@dataclass(frozen=True)
class Display:
    """How curves are shown: the working reference electrode and the sign convention.

    `reference` is the label on axes and in manifests; `working` carries what conversion
    needs (reference.Working). Changing either never changes a number.
    """

    reference: str = UNSPECIFIED
    convention: str = IUPAC
    working: refel.Working = refel.Working()

    @property
    def sign(self) -> float:
        """Factor from the IUPAC current to the displayed one: +1, or -1 for US."""
        return -1.0 if self.convention == US else 1.0


def si_scale(values, unit: str = "A", digits: int = 4) -> tuple[str, float]:
    """One prefixed unit for a whole plot or table: (label, factor), value/factor shown.

    The largest finite |value| decides, so every trace of an overlay shares one scale and
    reads between 1 and 1000 (pA and A at the ends take whatever is left). Rounding to
    `digits` significant figures can push 999.96 nA to "1000 nA": the next prefix is taken
    there (the check must use the precision the value is printed with).
    All zero, empty or NaN: µ, the bench's usual range.
    """
    arr = np.abs(np.asarray(values, dtype=float).ravel())
    arr = arr[np.isfinite(arr) & (arr > 0)]
    if arr.size == 0:
        prefix, factor = FALLBACK_PREFIX
        return prefix + unit, factor
    top = float(arr.max())
    chosen = PREFIXES[0]
    for prefix, factor in PREFIXES:
        if float(f"{top / factor:.{digits}g}") >= 1:  # the value rounded as it is shown
            chosen = (prefix, factor)
    return chosen[0] + unit, chosen[1]


def fmt_si(value: float, unit: str = "A", digits: int = 4) -> str:
    """'15.89 µA': one value with its own SI prefix; NaN and ±inf as such."""
    if value is None or not math.isfinite(value):
        return f"{value} {unit}"
    label, factor = si_scale([value], unit, digits)
    return f"{value / factor:.{digits}g} {label}"


def parse_offset(text) -> float | None:
    """The Custom offset field: a number in V, or None when empty or not a finite number."""
    text = str(text or "").strip().replace(",", ".").replace("−", "-")
    if not text:
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def working_reference() -> refel.Working:
    """The working reference of the sidebar (Custom with an empty label before it is drawn,
    and for sessions saved earlier, which had only the free-text label)."""
    ss = st.session_state
    choice = ss.get(REF_CHOICE_KEY, refel.CUSTOM)
    if choice not in refel.CHOICES:
        choice = refel.CUSTOM
    if choice != refel.CUSTOM:
        return refel.Working(name=choice, custom=False)
    label = str(ss.get(REF_KEY, "") or "").strip()
    return refel.Working(name=label, custom_offset_V=parse_offset(ss.get(REF_OFFSET_KEY)))


def model_reference() -> str | None:
    """The reference name a model built in the app declares (None when unspecified)."""
    return working_reference().declared or None


def settings() -> Display:
    """The Display choices of the sidebar (defaults before it is drawn)."""
    working = working_reference()
    conv = st.session_state.get(SIGN_KEY, IUPAC)
    return Display(reference=working.label or UNSPECIFIED,
                   convention=conv if conv in CONVENTIONS else IUPAC, working=working)  # fmt: skip


REF_HELP = (
    "The reference your files and typed potentials are against. Changing it relabels: no "
    "number you typed or loaded moves. Potentials that arrive declaring another reference "
    "(a mechanism file's `reference`) are converted on load, with a note. SHE is 0 V by "
    "definition. SCE (saturated KCl), Ag/AgCl (saturated or 3 M KCl) and Hg/Hg₂SO₄ "
    "(saturated K₂SO₄) take their offset at 25 °C from Table 4.1 of Smith and Stevenson, "
    "in Zoski (ed.), Handbook of Electrochemistry (2007). RHE is "
    "−(ln10·RT/F)·pH against SHE, evaluated at each run's or file's pH (E⁰ at the "
    "reference pH of E⁰). Custom: your label, and its offset against SHE if you "
    "want conversion; empty converts nothing. " + refel.LIMITS
)


def custom_note(working: refel.Working, raw) -> str:
    """What the Custom fields amount to: label only, a typed offset, or a built-in name."""
    raw = str(raw or "").strip()
    if raw and working.custom_offset_V is None:
        return f"'{raw}' is not a number in V: label only, nothing is converted."
    if working.declared != working.label:
        return (f"'{working.label}' as a Custom label only labels (files record "
                f"'{working.declared}'): pick it in the list to use it.")  # fmt: skip
    if not working.converts:
        return ("Label only: potentials declaring another reference load as written, with "
                "a warning.")  # fmt: skip
    return f"Conversions use {working.custom_offset_V:+.4g} V vs SHE (your value)."


def display_form(sb) -> None:
    """Sidebar block: reference electrode and sign convention, for plots and manifests."""
    ss = st.session_state
    for key in (REF_KEY, REF_OFFSET_KEY):  # kept while hidden (Custom not chosen)
        if key in ss:
            ss[key] = ss[key]
    if ss.get(REF_CHOICE_KEY) not in refel.CHOICES:
        ss[REF_CHOICE_KEY] = refel.CUSTOM
    with sb.expander("Display: reference electrode, current sign, figures"):
        choice = st.selectbox("Reference electrode", refel.CHOICES, key=REF_CHOICE_KEY,
                              help=REF_HELP)  # fmt: skip
        if choice == refel.CUSTOM:
            st.text_input(
                "Custom reference (label)",
                key=REF_KEY,
                placeholder=UNSPECIFIED,
                help="Free text, e.g. Ag/AgCl (3.5 M KCl), Hg/HgO or Fc⁺/Fc. Shown on every "
                "potential axis and written to every manifest and mechanism file; left "
                "empty it is recorded as 'unspecified'.",
            )
            st.text_input(
                "Its potential vs SHE (V), optional",
                key=REF_OFFSET_KEY,
                placeholder="empty: label only",
                help="Only for converting potentials that declare another reference. Empty "
                "converts nothing (it is not 0 V: 0 V vs SHE is SHE). Take it from your "
                "own source; Fc⁺/Fc has no fixed value (it depends on the solvent).",
            )
            st.caption(custom_note(working_reference(), ss.get(REF_OFFSET_KEY)))
        elif choice == refel.RHE:
            st.caption("RHE needs a pH: conversions refuse without one, and E⁰ refers to "
                       "RHE at the reference pH of E⁰.")  # fmt: skip
        elif choice in refel.TABULATED:
            st.caption(f"{refel.TABULATED[choice].offset_V:+.3f} V vs SHE at 25 °C "
                       f"({refel.TABULATED[choice].source}).")  # fmt: skip
        st.caption("Not in the list (no reliable tabulated value): Ag/AgCl in 3.5 M KCl "
                   "and Hg/HgO. Use Custom with your own value.")  # fmt: skip
        st.radio(
            "Current sign on plots",
            list(CONVENTIONS),
            format_func=CONVENTIONS.get,
            key=SIGN_KEY,
            help="Plots only. Exports and fits keep the IUPAC sign (anodic positive); "
            "measured files must be IUPAC on input (Fit data warns when they look reversed).",
        )
        st.selectbox(
            "Figure file format",
            FIGURE_FORMATS,
            key=FIGURE_KEY,
            help="For the Figure buttons under the plots: one fixed publication style "
            "(8.5 cm wide, 8 pt DejaVu Sans, 1 pt lines), the axes as on screen. SVG and "
            "PDF are vector; PNG is 600 dpi.",
        )


def potential_title(display: Display, symbol: str = "E") -> str:
    """Axis title of a potential: 'E / V vs Ag/AgCl', or the reference marked unspecified."""
    if display.reference == UNSPECIFIED:
        return f"{symbol} / V (reference unspecified)"
    return f"{symbol} / V vs {display.reference}"


def current_title(unit: str, display: Display, symbol: str = "I") -> str:
    """Axis title of a signed current: 'I / µA', marked when cathodic is plotted positive."""
    return f"{symbol} / {unit}" + (" (cathodic positive)" if display.sign < 0 else "")


def x_title(column: str, display: Display) -> str:
    """Axis title of the abscissa of a curve: potential or time."""
    return potential_title(display) if column.startswith("potential") else "t / s"


def scaled_currents(
    df: pd.DataFrame, columns: list[str], display: Display, signed: bool = True
) -> tuple[pd.DataFrame, str]:
    """Copy of df with the current columns in one prefixed unit (and the display sign).

    The scale comes from all the columns together (one scale per overlay). signed=False
    leaves the sign alone, for magnitudes such as |i_p|.
    """
    unit, factor = si_scale(df[columns].to_numpy(), "A")
    out = df.copy()
    k = (display.sign if signed else 1.0) / factor
    for c in columns:
        out[c] = df[c] * k
    return out, unit


def signed_columns(df: pd.DataFrame, columns: list[str], display: Display) -> pd.DataFrame:
    """Copy of a display table with its signed current columns in the display sign (the
    units are left as they are); the table that is exported stays IUPAC."""
    out = df.copy()
    if display.sign < 0:
        for c in columns:
            if c in out:
                out[c] = -out[c]
    return out


# ------------------------------------------------------------------ axis tick format
# An axis switches to scientific ticks only when its numbers, in
# the unit it shows, are awkward to read as decimals. si_scale keeps a current between 1
# and 1000 of its prefix, so currents and potentials in V stay decimal; what trips the rule
# is a quantity without a prefix (Γ in mol/cm², a fit residual far below the curve's unit).
# Below 1e-3 a decimal tick needs four or more leading zeros ("0.0002"); from 1e4 up it
# needs five digits before the point. Decided per axis from its largest |value|, so one
# axis never mixes "0.5" and "5e-4".
SCI_LOW = 1e-3
SCI_HIGH = 1e4
DECIMAL = "decimal"
SCIENTIFIC = "scientific"
# d3-format (Vega): up to three significant figures, trailing zeros trimmed, so a tick
# reads "1e-6" or "2.5e-6", never "1.000000e-6".
SCI_FORMAT = ".2~e"


def axis_notation(values) -> str:
    """DECIMAL or SCIENTIFIC for one axis, from its values in the unit it shows.

    Scientific when the largest finite |value| is >= SCI_HIGH or < SCI_LOW. Exact zeros,
    NaN and ±inf are ignored; nothing left (empty, all zero) stays decimal.
    """
    arr = np.abs(np.asarray(values, dtype=float).ravel())
    arr = arr[np.isfinite(arr) & (arr > 0)]
    if arr.size == 0:
        return DECIMAL
    top = float(arr.max())
    return SCIENTIFIC if (top >= SCI_HIGH or top < SCI_LOW) else DECIMAL


def axis_kw(values) -> dict:
    """Keyword for alt.X / alt.Y: {'axis': scientific ticks} when axis_notation says so,
    otherwise {} (Vega's own decimal ticks)."""
    if axis_notation(values) == SCIENTIFIC:
        return {"axis": alt.Axis(format=SCI_FORMAT)}
    return {}


def curve_chart(
    df: pd.DataFrame, x: str, y: str, color: str | None = None, display: Display | None = None
) -> alt.Chart:
    """Current against potential or time, sample order kept (CVs double back on E), in one
    SI prefix with the display sign; df[y] is in A, IUPAC."""
    display = display or settings()
    shown, unit = scaled_currents(df, [y], display)
    enc = {
        "x": alt.X(x, title=x_title(x, display), **axis_kw(shown[x])),
        "y": alt.Y(y, title=current_title(unit, display), **axis_kw(shown[y])),
        "order": "idx:Q",
    }
    if color:
        enc["color"] = alt.Color(f"{color}:N", title=None)
    mark = {} if color else {"color": SINGLE_COLOUR}  # as in the exported figure
    return alt.Chart(shown.reset_index(names="idx")).mark_line(**mark).encode(**enc).interactive()


def profile_chart(prof: pd.DataFrame, height: int = 220) -> alt.Chart:
    """Concentration profile at one time: c_mM against x_um, one line per species."""
    return (
        alt.Chart(prof)
        .mark_line()
        .encode(
            x=alt.X("x_um", **axis_kw(prof["x_um"])),
            y=alt.Y("c_mM", **axis_kw(prof["c_mM"])),
            color="species",
        )
        .properties(height=height)
    )


def trace_style(field: str, names: list[str], title: str | None = None) -> dict:
    """Colour and dash encodings of a nominal field: one fixed style per name, in order.

    The domain is the list itself, so a trace keeps its style in every plot drawn from the
    same list, and figures.styles gives the exported figure the same pairs. Same field and
    title on both channels: one merged legend.
    """
    domain = list(names)
    return {
        "color": alt.Color(f"{field}:N", title=title, sort=None,
                           scale=alt.Scale(domain=domain, range=FILE_PALETTE)),
        "strokeDash": alt.StrokeDash(f"{field}:N", title=title, sort=None,
                                     scale=alt.Scale(domain=domain, range=FILE_DASHES)),
    }  # fmt: skip


def bands(window) -> list[tuple[float, float]]:
    """Shaded potential windows: None → [], one (lo, hi) pair → [it], or a list of pairs."""
    if window is None or len(window) == 0:
        return []
    if np.isscalar(window[0]):
        return [(float(window[0]), float(window[1]))]
    return [(float(w[0]), float(w[1])) for w in window]


def display_record(display: Display | None = None, *, model=None, run_pH=None,
                   **shown_units: str) -> dict:  # fmt: skip
    """What a manifest records about the display: reference, sign, units shown, and that
    the exported numbers ignore all of it.

    `reference` gives the working reference's offset against SHE, its source and the
    temperature, evaluated at the pH the model's E⁰ values refer to (`model`, see
    reference.anchor); `run_pH` lists the pH of each run or file of a series or fit, where
    an RHE offset is evaluated once each.
    """
    display = display or settings()
    out = {
        "reference_electrode": display.reference,
        "sign_convention": CONVENTIONS[display.convention],
    }
    pH, T_K = refel.anchor(model) if model is not None else (None, refel.T_25C)
    working = display.working
    if not working.label and display.reference != UNSPECIFIED:  # a Display built by hand
        working = refel.Working(name=display.reference)
    ref = refel.record(working, pH, T_K)
    if run_pH is None and model is not None:  # one run: the pH it ran at
        lay = getattr(model, "surface", model)  # a mixed model's square is its layer's
        square = getattr(lay, "square", None)
        run = square.pH if square is not None else getattr(model, "pH", None)
        run_pH = None if run is None else [float(run)]
    if refel.offset_kind(working) == "rhe" and run_pH is not None:
        ref["offset_V_vs_SHE_per_run"] = [
            {"pH": p, "offset_V_vs_SHE": refel.offset(refel.RHE, p, T_K)}
            for p in run_pH
            if p is not None
        ]
    out["reference"] = ref
    if shown_units:
        out["units_shown"] = dict(shown_units)
    out["note"] = EXPORT_NOTE
    return out


# ------------------------------------------------------------------ sanity checks
# Below this relative deviation an applicable closed form reads as "agrees". The engine's
# own tests hold Randles–Ševčík and Cottrell to 1 % at the Normal preset; 2 % leaves room for
# the coarser Fast preset without hiding a wrong setup, which moves the peak by far more.
CHECK_REL_TOL = 0.02


def deviation_text(simulated: float, reference: float, unit: str) -> str:
    """Deviation of a simulated value from its closed form: % for currents and charges,
    mV for potentials; '—' where the reference is zero or either value is missing."""
    if not (math.isfinite(simulated) and math.isfinite(reference)):
        return "—"
    if unit == "V":
        return f"{(simulated - reference) * 1e3:+.2f} mV"
    if reference == 0:
        return "—"
    return f"{(simulated / reference - 1) * 100:+.2f} %"


def split_unit(name: str) -> tuple[str, str]:
    """'Randles–Ševčík |ip| (reversible), A' → (label, 'A'); also '... (C)' endings."""
    for unit in ("A", "C", "V"):
        if name.endswith(f", {unit}"):
            return name[: -len(unit) - 2], unit
        if name.endswith(f" ({unit})"):
            return name[: -len(unit) - 3], unit
    return name, ""


def check_metric(container, name: str, reference: float, simulated: float,
                 applies: bool = False) -> None:  # fmt: skip
    """One sanity-check line: the closed form, the simulated value, their deviation, and a
    pass/warn chip only when `applies` (the benchmark is exact for this run)."""
    label, unit = split_unit(name)
    fmt = (lambda v: f"{v:.4f} V") if unit == "V" else (lambda v: fmt_si(v, unit))
    if not unit:
        fmt = lambda v: f"{v:.4g}"  # noqa: E731
    dev = deviation_text(simulated, reference, unit)
    container.metric(label, fmt(reference), f"simulated {fmt(simulated)} ({dev})",
                     delta_color="off")  # fmt: skip
    if applies and unit != "V" and reference:
        rel = abs(simulated / reference - 1)
        if rel <= CHECK_REL_TOL:
            container.markdown(f":green-background[agrees] within {CHECK_REL_TOL:.0%}")
        else:
            container.markdown(
                f":orange-background[check] off by more than {CHECK_REL_TOL:.0%}: a coarse "
                "preset, or inputs outside the closed form's assumptions"
            )
