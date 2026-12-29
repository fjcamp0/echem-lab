"""The cell's R_u law and parallel R_p in the app (elements.CellResistance).

One sidebar group for every model kind, beside the model's own R_u field: no law (the
model's constant R_u, the field that is already there), the mixing law
R(θ) = R_red·(1 − θ) + R_ox·θ reading a block content, or the sigmoid law in E_eff; and an
optional R_p from E_eff to ground. The values are held like the sidebar's (session.py saves
them with the sidebar values); the record this run uses is kept in session state for the
tabs (current()), and a fit.yaml or session writes it as its `resistance:` block
(config.py). The library judges every combination: the panel only builds the record, and a
refusal is the library's own message.

Inputs:  the model kind and the model the forms built (its Ru_ohm).
Outputs: elements.CellResistance or None (nothing beyond the constant R_u), an error that
         blocks Simulate and Fit, the simulate keywords and the manifest record.
"""

from __future__ import annotations

import math

import streamlit as st

from app_parts.common import MIXED, SOLUTION
from app_parts.sidebar import FMT_G, HELD, held
from echemlab.elements import CellResistance, cell_parts

LAW_NONE = "constant"  # no law: the model's own Ru_ohm (the field above)
LAWS = {
    LAW_NONE: "Constant R_u (the R_u field)",
    "mixing": "Mixing law R(θ) = R_red·(1 − θ) + R_ox·θ",
    "sigmoid": "Sigmoid law in E_eff",
}
CELL_LAW, CELL_R_RED, CELL_R_OX, CELL_READS = "cell_law", "cell_R_red", "cell_R_ox", "cell_reads"
CELL_E_S, CELL_W, CELL_RP_ON, CELL_RP = "cell_E_s", "cell_w", "cell_Rp_on", "cell_Rp"
KEYS = (CELL_LAW, CELL_R_RED, CELL_R_OX, CELL_READS, CELL_E_S, CELL_W, CELL_RP_ON, CELL_RP)
NUMBER_KEYS = (CELL_R_RED, CELL_R_OX, CELL_E_S, CELL_W, CELL_RP)
# This run's record (None: nothing beyond the constant R_u) and the error that blocks a run
CELL_NOW, CELL_ERROR = "cell_now", "cell_error"
# Starting values, not data: a film whose resistance rises tenfold on oxidation (100 Ω to
# 1 kΩ, a conducting polymer switching off), a switch at 0 V over 50 mV, and a 1 MΩ leak
# (a few µA at 1 V: visible beside a layer's µA peaks, not swamping them).
STARTS = {CELL_LAW: LAW_NONE, CELL_R_RED: 100.0, CELL_R_OX: 1000.0, CELL_READS: "S1",
          CELL_E_S: 0.0, CELL_W: 0.05, CELL_RP_ON: False, CELL_RP: 1e6}  # fmt: skip


def build(values: dict) -> CellResistance:
    """The record of the panel's values (a law's own fields only, R_p when switched on)."""
    get = lambda k: values.get(k, STARTS[k])  # noqa: E731
    law = None if get(CELL_LAW) == LAW_NONE else get(CELL_LAW)
    kw: dict = {}
    if law is not None:
        kw |= {"R_red_ohm": float(get(CELL_R_RED)), "R_ox_ohm": float(get(CELL_R_OX))}
    if law == "mixing":
        kw["reads"] = str(get(CELL_READS)).strip()
    if law == "sigmoid":
        kw |= {"E_s_V": float(get(CELL_E_S)), "w_V": float(get(CELL_W))}
    if get(CELL_RP_ON):
        kw["R_p_ohm"] = float(get(CELL_RP))
    return CellResistance(law=law, **kw)


def widgets(cell: CellResistance | None) -> dict:
    """The panel's values of a record (a loaded `resistance:` block); {} for None."""
    if cell is None:
        return {}
    out: dict = {CELL_LAW: cell.law or LAW_NONE, CELL_RP_ON: math.isfinite(cell.R_p_ohm)}
    for key, value in ((CELL_R_RED, cell.R_red_ohm), (CELL_R_OX, cell.R_ox_ohm),
                       (CELL_E_S, cell.E_s_V), (CELL_W, cell.w_V),
                       (CELL_RP, cell.R_p_ohm)):  # fmt: skip
        if math.isfinite(value):  # unset (NaN) or no R_p (inf): the field keeps its start
            out[key] = float(value)
    if cell.law == "mixing":
        out[CELL_READS] = cell.reads
    return out


def check(cell: CellResistance, Ru_ohm: float) -> str | None:
    """The library's refusal of this record beside a model with Ru_ohm (None if it takes
    it): its own checks, then simulate's (a law replaces a constant R_u)."""
    try:
        cell.validate()
        cell_parts(float(Ru_ohm), cell.resistance(), cell.R_p_ohm)
    except ValueError as exc:
        return str(exc)
    return None


def _help(kind: str) -> str:
    """What the mixing law reads for this model kind."""
    if kind == SOLUTION:
        return ("A solution model has no block content to read: the mixing law is refused "
                "there (the run says so); the sigmoid law reads E_eff.")  # fmt: skip
    if kind == MIXED:
        return ("Mixing reads the layer's oxidised fraction ('S1'); on a mixed film the "
                "content holds amounts and a law that reads it is refused.")  # fmt: skip
    return (
        "Mixing reads a block content: 'S1' is the oxidised fraction of the layer (a "
        "film's mean: 'mean.S1', or 'mean.theta' for a film with tau_ratio ≠ 1). A fast "
        "layer behind a law may need a capacitance: Simulate's CPE at α = 1 is a C_dl."
    )


def cell_controls(box, kind: str, model) -> CellResistance | None:
    """Draw the cell's R_u law and R_p group in `box`; keep this run's record and its error
    for the tabs (current(), error()) and return the record (None: nothing beyond the
    constant R_u, or a refused record)."""
    ss = st.session_state
    was = ss.get(HELD, {})
    shown = was.get(CELL_LAW, LAW_NONE) != LAW_NONE or bool(was.get(CELL_RP_ON))
    with box.expander("Cell: R_u law and R_p (optional)", expanded=shown):
        st.caption(
            "An R_u that changes with the layer's state or with E_eff in place of the "
            "constant R_u field, which must then be 0; and a parallel resistance R_p from "
            "E_eff to ground (a leak). Behind R_u both run on the native core. " + _help(kind)
        )
        law = held(st.selectbox, "R_u", CELL_LAW, STARTS[CELL_LAW], options=list(LAWS),
                   format_func=LAWS.get)  # fmt: skip
        if law != LAW_NONE:
            c1, c2 = st.columns(2)
            held(
                c1.number_input,
                "R_red (Ω)",
                CELL_R_RED,
                STARTS[CELL_R_RED],
                min_value=0.0,
                format=FMT_G,
                help="R_u of the reduced state (below E_s for the sigmoid).",
            )
            held(c2.number_input, "R_ox (Ω)", CELL_R_OX, STARTS[CELL_R_OX], min_value=0.0,
                 format=FMT_G, help="R_u of the oxidised state (above E_s).")  # fmt: skip
        if law == "mixing":
            held(
                st.text_input,
                "Reads (block content)",
                CELL_READS,
                STARTS[CELL_READS],
                help="θ in R(θ): a block content by name, 'S1' the oxidised fraction.",
            )
        if law == "sigmoid":
            c1, c2 = st.columns(2)
            held(c1.number_input, "E_s (V)", CELL_E_S, STARTS[CELL_E_S], format="%.3f",
                 help="Where R_u is half-way between R_red and R_ox (E_eff).")  # fmt: skip
            held(c2.number_input, "w (V)", CELL_W, STARTS[CELL_W], min_value=0.0,
                 format=FMT_G, help="Width of the switch: R(E) = R_red + (R_ox − R_red)·"
                 "σ((E_eff − E_s)/w).")  # fmt: skip
        on = held(
            st.checkbox,
            "Parallel resistance R_p",
            CELL_RP_ON,
            STARTS[CELL_RP_ON],
            help="From E_eff to ground; its current E_eff/R_p is part of the total.",
        )
        if on:
            held(st.number_input, "R_p (Ω)", CELL_RP, STARTS[CELL_RP], min_value=0.0,
                 format="%.3e")  # fmt: skip
    cell = build({k: ss.get(k, was.get(k, STARTS[k])) for k in KEYS})
    error = check(cell, float(getattr(model, "Ru_ohm", 0.0) or 0.0)) if model else None
    if error:
        box.error(f"Cell resistance: {error}.")
    ss[CELL_ERROR] = error
    ss[CELL_NOW] = cell if cell.active and not error else None
    return ss[CELL_NOW]


def current() -> CellResistance | None:
    """This run's record (None: nothing beyond the constant R_u, or refused)."""
    return st.session_state.get(CELL_NOW)


def error() -> str | None:
    """Why this run's record is refused (None if it is not)."""
    return st.session_state.get(CELL_ERROR)


def behind(model, cell: CellResistance | None) -> bool:
    """True when something drops across an R_u: a constant R_u > 0 or a law."""
    ru = float(getattr(model, "Ru_ohm", 0.0) or 0.0)
    return ru > 0 or (cell is not None and cell.law is not None)


def sim_kwargs(cell: CellResistance | None) -> dict:
    """The simulate keywords (resistance, R_p_ohm) of the record; {} without one."""
    return {} if cell is None else cell.kwargs()


def record(cell: CellResistance | None) -> dict:
    """The manifest's record of the cell's law and R_p ({} without one), as fit.yaml's."""
    return {} if cell is None else {"resistance": cell.record()}


def in_library(model, cell: CellResistance | None) -> bool:
    """True when Simulate hands its CPE to the library instead of adding Q·ψ_α afterwards:
    behind an R_u, or beside R_p (the app's faradaic_A column would carry R_p's leak)."""
    return behind(model, cell) or cell is not None
