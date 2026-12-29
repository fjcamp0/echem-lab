"""The echem-lab page: the tabs, the page layout and the model's form (moved from app.py).

app.py is only the entry point Streamlit runs. A fit pool is spawned (fit.POOL_CONTEXT) and
spawn re-runs the main script in every worker as __mp_main__; while the page lived in app.py,
each worker imported Streamlit and every app_parts module it never uses (about 1.4 s per pool
start on an Apple M2, 10-15 s per worker on Windows). Here
those imports run in the Streamlit process only.

Inputs:  the widgets' state (st.session_state).
Outputs: the page, drawn by main().
"""

from __future__ import annotations

import streamlit as st

from app_parts import cell_panel as cp
from app_parts import session as session_io
from app_parts.about import model_references, tab_about
from app_parts.common import CUSTOM, MIXED, MODEL_PROBLEM, SURFACE, TEXT
from app_parts.display import display_form
from app_parts.fit_cv import show_cv_fit
from app_parts.fit_tab import tab_fit
from app_parts.literature_panel import apply_pending as apply_literature_case
from app_parts.literature_panel import panel as literature_panel
from app_parts.manual_tab import TABS_KEY, TABS_KEYED, TABS_LAST, tab_manual, which_model_link
from app_parts.mixed_form import mixed_builder, tab_simulate_mixed
from app_parts.series_tab import tab_series
from app_parts.session import session_panel, with_loaded_acquisition
from app_parts.sidebar import (
    ENTRY_KEY,
    engine_form,
    mechanism_builder,
    model_kind_control,
    sidebar,
    state_summary,
)
from app_parts.simulate_tab import tab_simulate, tab_simulate_surface
from app_parts.text_mode import keep_draft, mode_control, text_editor


def tabs(kind: str, chem, electrode, wave, missing: str | None, waiting: str) -> None:
    """The tabs, the same set whether the model is complete or not.

    Simulate and Series need the model: while it is incomplete or invalid (chem None) they
    say what is missing (`waiting`). Fit data is always drawn: its steps 1-2 (data, blanks,
    working plot, peak diagnostics) need no model, and its steps 3-5 say why they wait
    (`missing`). Manual and About are whole. One set of tabs on both paths, so an upload and
    the open tab survive an incomplete edit.

    The tabs are keyed so that *Which model?* can open the Manual tab; a switch of
    tab then reruns the page (the simulations are cached). A tab the layout lacks (Series,
    left out for a mixed model) falls back to the first; a switch of kind keeps the tab.
    """
    names = ["Simulate", "Series", "Fit data", "Manual", "About"]
    if kind == MIXED:
        names.remove("Series")  # series.py does not run mixed models yet
    ss, keyed = st.session_state, {}
    if TABS_KEYED:
        # A new set of labels (Series comes and goes with the kind) is a new widget for
        # Streamlit, which would open its first tab: give it back the tab last open.
        # Set on every run: only a value set this way passes to the new widget.
        last, now = ss.get(TABS_LAST), ss.get(TABS_KEY)
        ss[TABS_KEY] = now if now in names else last if last in names else names[0]
        keyed = {"key": TABS_KEY, "on_change": "rerun"}
    drawn = st.tabs(names, **keyed)
    if TABS_KEYED:
        ss[TABS_LAST] = ss.get(TABS_KEY)
    for name, tab in zip(names, drawn, strict=True):
        with tab:
            if name == "Simulate":  # drawn whatever the model holds, even nothing yet
                literature_panel()
            if name == "Fit data":
                tab_fit(chem, electrode, wave, missing=missing)
                if chem is not None:
                    show_cv_fit(kind)
            elif name == "Manual":
                tab_manual()
            elif name == "About":
                tab_about()
            elif chem is None:
                st.info(waiting)
            elif name == "Series":
                tab_series(chem, electrode, wave)
            elif kind == MIXED:
                tab_simulate_mixed(chem, electrode, wave)
            elif kind == SURFACE:
                tab_simulate_surface(chem, electrode, wave)
            else:
                tab_simulate(chem, electrode, wave)


def main() -> None:
    """Page layout: the title on its own row, the model kind, *Which model?* and the
    Text | Tables control on the row below (one row overlapped the title at laptop
    widths), a one-line summary of the inputs (the sidebar may be collapsed), then the
    model's form and the tabs, and for a surface or mixed model the papers it implements;
    the sidebar's Session group last, once every input of this run is known."""
    # looked up on its module at each run, as when this code was app.py (re-run every
    # time): a test's spy on app_parts.session.apply_pending must be the one called
    session_io.apply_pending()  # a session file loaded on the last run, before any widget
    apply_literature_case()  # after it, the Display group and the case's record
    st.title("echem-lab")
    # One horizontal row, each control as wide as its own segments: fixed columns cut
    # "Mixed surface–solution" at laptop widths; this row wraps instead (zoom, narrow
    # windows). Model comes first and is the wider.
    row = st.container(horizontal=True, vertical_alignment="bottom", gap="medium")
    kind = model_kind_control(row)  # above the page, not in the sidebar
    which_model_link(row)  # chapter 10 of the manual, in the Manual tab
    text = mode_control(row, kind) == TEXT  # the mechanism as text or as tables
    chem, electrode, wave, numerics_box = sidebar(kind, text)
    cell_box = st.sidebar.container()  # the cell's R_u law and R_p, once the model is built
    wave = with_loaded_acquisition(wave)  # a loaded file's acquisition block
    display_form(st.sidebar)  # reference electrode and current sign: plots and manifests only
    session_box = st.sidebar.container()
    model = page(kind, chem, electrode, wave, numerics_box, text, cell_box)
    # No Soft Potato footer; its notice is under the results it computed
    # (about.softpotato_notice), and a surface or mixed page cites its papers here
    model_references(kind)
    session_panel(session_box, kind, model, electrode, wave)


def page(kind: str, chem, electrode, wave, numerics_box, text: bool = False, cell_box=None):
    """The model's form, the summary and the tabs; returns the model the tabs ran (None
    while it is incomplete or unsupported).

    text: the model comes from the mechanism text above the tabs, not the forms;
    otherwise what the forms built, a draft too, is kept for a switch to Text.
    cell_box: where the cell's R_u law and R_p go (cell_panel; the sidebar's end by
    default), drawn once the model, and so its R_u, is known.
    """
    summary = st.empty()  # filled once the model is known (the builder is drawn below)
    st.session_state.pop(MODEL_PROBLEM, None)  # the form or text below says it again
    where = "text" if text else "form"
    if kind == MIXED:
        chem = text_editor(MIXED) if text else mixed_builder()
        if not text:
            keep_draft(kind, chem)
        summary.caption(state_summary(kind, chem, electrode, wave))  # its R_u is the form's
        waiting = (f"Complete the mixed model to simulate: the {where} above says what is "
                   "missing.")  # fmt: skip
        fallback = f"the mixed model is incomplete (the {where} above says what is missing)"
    elif kind == SURFACE:
        if text:
            chem = text_editor(SURFACE)
        else:
            keep_draft(kind, chem)
        summary.caption(state_summary(kind, chem, electrode, wave))
        waiting = "Complete the mechanism text above to simulate."
        fallback = "the mechanism text above is incomplete"
        if chem is not None:
            try:
                chem.validate()
            except ValueError as exc:  # unsupported combination: say why, simulate nothing
                st.error(f"Surface model not supported: {exc}")
                waiting = ("Nothing to simulate: change the "
                           + ("mechanism text" if text else "surface layer in the sidebar")
                           + " (see the message above).")  # fmt: skip
                st.session_state[MODEL_PROBLEM] = f"surface model not supported: {exc}"
                chem = None
    else:
        if text:
            chem = text_editor(kind)
        elif chem is None:  # a builder entry: the mechanism comes from the tables
            chem = mechanism_builder(entry=st.session_state.get(ENTRY_KEY, CUSTOM))
        if not text:
            keep_draft(kind, chem)
        # Drawn here, into the Numerics group, because native's scope depends on the model
        engine_form(numerics_box, chem, electrode, wave)
        summary.caption(state_summary(kind, chem, electrode, wave))
        where = "text" if text else "builder"
        waiting = f"Complete the mechanism to simulate: the {where} above says what is missing."
        fallback = f"the mechanism is incomplete (the {where} above says what is missing)"
    missing = None if chem is not None else st.session_state.get(MODEL_PROBLEM, fallback)
    cp.cell_controls(st.sidebar if cell_box is None else cell_box, kind, chem)
    tabs(kind, chem, electrode, wave, missing, waiting)
    return chem
