"""Simulate's *Load literature case*: a selector of the cited cases under
examples/literature/, each named by its mechanism type and listed solution, surface, then
mixed, with its one-line caption and citation. Loading one puts its whole fit.yaml (model,
electrode, waveform, numerics) into the app through the session loader, as Session → Load
would, with the potentials converted to the working reference when the case declares one
(literature.rebased). From then on every Simulate manifest records the case (origin) and
whether the model is still as cited.
"""

from __future__ import annotations

import streamlit as st

from app_parts import display as dsp
from echemlab import config, literature

CHOICE_KEY = "lit_case_choice"
LOADED_KEY = "lit_case_loaded"  # the key of the case loaded last (cleared by a session load)
PENDING_KEY = "lit_case_pending"  # set with the session loader's pending file; survives its reset
NOTE_KEY = "lit_case_note"  # the conversion note, shown once
NONE = "—"


@st.cache_data(show_spinner=False)
def _cases() -> dict[str, literature.Case]:
    """Every case under examples/literature/, by key (read once per process)."""
    return literature.cases()


def load(case: literature.Case) -> None:
    """Hand the case's fit.yaml to the session loader for the next run (and rerun), its
    potentials converted to the working reference. The loader's reset clears the Display
    group; its values are kept here and put back by apply_pending, so a case never changes
    the working reference."""
    from app_parts import session as sess  # session imports simulate_tab, which imports us

    ss = st.session_state
    cfg, note = literature.rebased(case, dsp.working_reference())
    sf = config.read_session(case.text)
    sf.model = cfg
    display = {k: ss[k] for k in sess.DISPLAY_KEYS if k in ss}
    ss[sess.PENDING] = (f"{case.key}/case.yaml (literature case)", sf)
    ss[PENDING_KEY] = (case.key, note, display, cfg.chemistry)


def apply_pending() -> None:
    """After the session loader has applied a case (app.main, before any widget): the
    Display group as it was, and the case with the model as loaded (converted)."""
    ss = st.session_state
    pending = ss.pop(PENDING_KEY, None)
    if pending is None:
        return
    key, note, display, model = pending
    ss.update(display)
    ss[LOADED_KEY] = (key, model)
    if note:
        ss[NOTE_KEY] = note


def loaded() -> tuple[literature.Case, object] | None:
    """(the case the app's inputs were last loaded from, its model as loaded), or None."""
    got = st.session_state.get(LOADED_KEY)
    if not got:
        return None
    case = _cases().get(got[0])
    return None if case is None else (case, got[1])


def _kind(model) -> str:
    """solution (the quick form or a builder mechanism), surface or mixed."""
    from echemlab.mixed import MixedModel
    from echemlab.surface import SurfaceModel

    if isinstance(model, SurfaceModel):
        return "surface"
    return "mixed" if isinstance(model, MixedModel) else "solution"


GROUPS = ("solution", "surface", "mixed")  # the selector's groups, in order


def ordered(cases: dict[str, literature.Case]) -> list[str]:
    """The case keys as the selector lists them: solution models first, then surface, then
    mixed (the kind of the case's model); within a group by mechanism type in
    literature.TYPES order, then by the year of the citation."""

    def rank(key: str) -> tuple:
        case = cases[key]
        return (GROUPS.index(_kind(case.model)), literature.TYPES.index(case.type),
                case.year, key)  # fmt: skip

    return sorted(cases, key=rank)


def record(model) -> dict:
    """The manifest's `literature_case` entry for a run of `model` ({} when no case is
    loaded, or when `model` is another kind of model, solution, surface or mixed: a switch
    of model kind leaves the case behind): the case's origin and citation, and whether the
    model is still the one the case loaded (`model_as_cited`, its potentials as
    converted)."""
    got = loaded()
    if got is None or _kind(model) != _kind(got[1]):
        return {}
    case, cited = got
    return {"literature_case": case.origin()
            | {"model_as_cited": literature.same_model(model, cited)}}  # fmt: skip


def panel() -> None:
    """The selector, the chosen case's caption, citation and source, and the Load button."""
    ss = st.session_state
    note = ss.pop(NOTE_KEY, None)
    if note:  # the conversion of a case's potentials
        st.info(note)
    cases = _cases()
    with st.expander("Load literature case", expanded=False):
        choice = st.selectbox(
            "Case", [NONE, *ordered(cases)], key=CHOICE_KEY,
            format_func=lambda k: k if k == NONE else cases[k].entry,
            help="A published result as a cited model with the paper's own conditions. "
            "Loading replaces the model, electrode, technique and numerics (as Session → "
            "Load does). Manual, chapter 8.",
        )  # fmt: skip
        if choice == NONE:
            st.caption("Cited models that reproduce a printed table: manual, chapter 8.")
            return
        case = cases[choice]
        st.markdown(case.caption)
        st.caption(f"{case.citation} DOI {case.doi}. Target: {case.source}. "
                   f"Potentials: {case.potentials}.")  # fmt: skip
        if st.button("Load case", key="lit_case_load", type="primary",
                     help="Replaces every input, as loading a session does."):  # fmt: skip
            load(case)
            st.rerun()
    current = loaded()
    if current is not None:
        st.caption(f"Inputs loaded from the literature case *{current[0].title}*; its "
                   "citation goes into the manifest.")  # fmt: skip
