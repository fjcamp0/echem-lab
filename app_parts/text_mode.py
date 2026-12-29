"""Mechanism as text: the *Define the mechanism: Text | Tables* control above the
page, and the text editor with the variables list it generates, above the tabs.

The text carries the structure, one reaction per line (echemlab.notation); every
number is in the variables list under it. The model kind follows the text: the model
control above the page is switched, with a notice. Values survive editing the text
(notation.carry_over): a variable that persists keeps its value, a new one starts empty, a
renamed species is asked about, never moved silently. A text with an error keeps the last
valid mechanism, its diagram and its values.

Switching never loses anything: Tables → Text renders what the tables hold (a draft too,
recorded each run as DRAFTS) and takes its values; Text → Tables writes the model the
text builds into the tables of its kind (the solution builder as Custom, the surface
form's fields, the mixed form). Settings the text has no syntax for (name, pH, reference
pH, R_u, T, the square's pH; Frumkin interactions and E⁰′ dispersion where the structure
allows them) come from the model the tables held, and the few that are inputs are drawn
under the text.

Inputs:  the session state of the tables (drafts) and of this editor.
Outputs: the model the text builds (MechanismSpec, SurfaceModel or MixedModel), or None
         while it is incomplete; the session block that saves mode, text and values.
"""

from __future__ import annotations

import inspect
import math
import numbers
from dataclasses import replace

import pandas as pd
import streamlit as st

from app_parts import display as dsp
from app_parts.common import (
    CUSTOM,
    KIND_PENDING,
    MECH_MODES,
    MIXED,
    MODE_KEY,
    MODE_LAST,
    SOLUTION,
    SURFACE,
    TABLES,
    TEXT,
    note_problem,
)
from app_parts.mixed_form import MIXED_BASE, MIXED_DRAFT, MIXED_HELD, SOL_PREFIX
from app_parts.sidebar import (
    ENTRY_KEY,
    ENTRY_PENDING,
    HELD,
    KIND_KEY,
    KIND_LAST,
    RU_KEY,
    T_HELP,
    T_KEY,
    TPL_FROM,
    _keep_entry,
    checklist_lines,
    checklist_markdown,
    checklist_notes,
    equilibrium_choice,
    network_notices,
    scheme_view,
)
from echemlab import notation
from echemlab.mechanism import MechanismSpec, from_chemistry
from echemlab.mixed import MixedModel
from echemlab.params import Chemistry
from echemlab.sense import notes as sense_notes
from echemlab.surface import SurfaceModel, SurfaceSquare
from echemlab.tables import (
    MISSING,
    checklist,
    describe,
    parse_number,
    proton_warnings,
    sci_text,
    spec_to_tables,
)

STATE = "text_state"  # the editor: raw text, last valid scheme, values, versions, base model
TEXT_AREA = "mech_text"  # the text area's widget key
DRAFTS = "tables_drafts"  # {kind: model the tables built on their last run, a draft too}
NOTICE = "text_notice"  # one message for the next run (a kind switched, a switch refused)

# The app's kind names and the notation's.
KIND_OF = {notation.SOLUTION: SOLUTION, notation.SURFACE: SURFACE, notation.MIXED: MIXED}
WHY_KIND = {
    SOLUTION: "every species in the text is dissolved",
    SURFACE: "every species in the text is on the electrode, (ads) or (film)",
    MIXED: "the text has dissolved and surface species, (ads) or (film)",
}
PHASE_TITLES = {
    notation.SOL: "**Dissolved species and their reactions**",
    notation.ADS: "**Adsorbed layer**",
    notation.FILM: "**Film**",
}
COLUMNS = ["for", "variable", "unit", "value", "note"]
SYNTAX = (
    "One reaction per line, `=` for every step, `#` starts a comment. Electrons `e` or "
    "`2e`, protons `H+`, stoichiometry `2 B`. Phases: none or `(sol)` dissolved, `(ads)` "
    "adsorbed monolayer, `(film)` thick film; `(solid)` is not modelled yet. Attributes "
    "in brackets at the end: `[irreversible]`, `[fast]`, `[base]`, `[acid]`, `[cycle]`; "
    "an exchange `X(ads) = Y(sol)` is Langmuir, `[solubility]` or `[ksp]` a solid "
    "dissolving at its solubility; `X(film) = Y(sol)` the same through a film's outer "
    "face (a release, or a dissolution at the state's fraction). "
    "Example: `A + e = B`, `B = C [irreversible]`, `C + e = D`. The numbers go in the "
    "variables list below."
)
_SEGMENTED_REQUIRED = "required" in inspect.signature(st.segmented_control).parameters


# ------------------------------------------------------------------ the mode control
def mode_control(box, kind: str) -> str:
    """*Define the mechanism: Text | Tables*, above the page; converts on a switch.

    The switch is read from session state before the control is drawn, so a refused one
    (a mechanism the text cannot express) puts the control back on Tables in this run.
    """
    ss = st.session_state
    last = ss.get(MODE_LAST, TABLES)
    if ss.get(MODE_KEY) is None:  # first run, back from a reset, or deselected
        ss[MODE_KEY] = last
    mode = ss[MODE_KEY]
    if mode == TEXT and last == TABLES:
        if not enter(kind):
            mode = ss[MODE_KEY] = TABLES
    elif mode == TABLES and last == TEXT:
        if not leave():
            mode = ss[MODE_KEY] = TEXT
    elif mode == TEXT and _kind_switched(kind):
        # The model control was switched by hand: the text's model goes to its own kind's
        # tables, and the text now shows what the chosen kind's tables hold.
        if not leave():  # its tables cannot hold it: back to the text's own kind
            ss[KIND_PENDING] = ss[STATE]["kind"]
            st.rerun()
        if not enter(kind):
            mode = ss[MODE_KEY] = TABLES
    extra = {"required": True} if _SEGMENTED_REQUIRED else {}
    box.segmented_control(
        "Define the mechanism", MECH_MODES, key=MODE_KEY,
        help="Text: one reaction per line, as in DigiSim or KISSA, with the values in a "
        "list the text generates; the model kind follows the text. Tables: the forms of "
        "each model kind. Switching converts and keeps every value.",
        **extra,
    )  # fmt: skip
    ss[MODE_LAST] = mode
    if mode == TABLES and NOTICE in ss:  # a refused switch: said here, the text is not drawn
        kind_of, message = ss.pop(NOTICE)
        getattr(st, kind_of)(message)
    return mode


def _kind_switched(kind: str) -> bool:
    """True when the model control shows another kind than the text's (switched by hand)."""
    state = st.session_state.get(STATE)
    return state is not None and state.get("kind") not in (None, kind)


def keep_draft(kind: str, model) -> None:
    """Record what the tables of `kind` built this run, for a switch to Text."""
    ss = st.session_state
    if kind == SOLUTION:
        model = from_chemistry(model) if isinstance(model, Chemistry) else ss.get("builder_draft")
    elif kind == MIXED:
        model = ss.get(MIXED_DRAFT)
    ss.setdefault(DRAFTS, {})[kind] = model


def enter(kind: str) -> bool:
    """Tables → Text: render the tables' model of `kind`; False (and a notice) if the text
    cannot express it."""
    ss = st.session_state
    model = (ss.get(DRAFTS) or {}).get(kind)
    state = ss.get(STATE) or {}
    # the last text of this kind: same structure → returned as typed (comments, names)
    previous = state.get("raw") if state.get("kind") == kind else None
    previous = previous or (state.get("texts") or {}).get(kind)
    if model is None:
        # Nothing drawn for this kind yet (or a mixed form without a layer): an empty text
        _set_state(kind, state.get("raw", "") if previous else "", None, {}, None)
        return True
    try:
        rendered = notation.from_model(model, previous=previous)
    except Exception as exc:  # a draft the renderer cannot read: stay in Tables, say why
        ss[NOTICE] = ("error", f"This mechanism cannot be written as text ({exc}); it stays "
                      "in the tables.")  # fmt: skip
        return False
    if rendered.problems:
        ss[NOTICE] = ("error", "This mechanism stays in the tables: "
                      + "; ".join(rendered.problems) + ".")  # fmt: skip
        return False
    values = dict(rendered.values)
    if state.get("kind") == kind:
        # Values typed while unused (k⁰ of a Nernstian transfer, a layer's α) have no place
        # in the tables: kept from the last text
        off = notation.inactive(rendered.scheme, values)
        for key in off:
            old = (state.get("values") or {}).get(key)
            # unused, so the model holds no value of its own: a filler (α 0.5) or nothing
            if old is not None and not _is_empty(old):
                values[key] = old
    _set_state(kind, rendered.text, rendered.scheme, values, model)
    ss[STATE]["entered"] = _fingerprint(ss[STATE])  # back untouched: the tables stay as they are
    if rendered.notes:
        ss[NOTICE] = ("info", "From the tables: " + "; ".join(rendered.notes) + ".")
    return True


def _set_state(kind: str, text: str, scheme, values: dict, base) -> None:
    """A new editor state; every widget of the editor restarts under new keys."""
    ss = st.session_state
    old = ss.get(STATE) or {}
    ss[STATE] = {
        "kind": kind,
        "raw": text,
        "scheme": scheme,
        "values": values,
        "removed": {},
        "renames": [],  # [(carry, old scheme, new scheme, Rename)] still to be answered
        "v": old.get("v", 0) + 1,
        "bv": old.get("bv", 0) + 1,  # the settings' widget keys
        "base": base,
        "texts": old.get("texts", {}),  # {kind: its last text}, for coming back to it
    }
    ss[TEXT_AREA] = text


def _fingerprint(state: dict) -> str:
    """What the text and its values were, to tell an untouched round trip."""
    return repr((state.get("raw"), sorted(state["values"].items()), _settings_of(state["base"])))


def leave() -> bool:
    """Text → Tables: the model the text builds (the last valid one) into its kind's tables;
    False (and a notice) when those tables cannot hold it.

    Nothing is written when the text and its values are as they came from the tables: a
    look at the text leaves E, EC or EC' in their quick form, not in the builder.
    """
    ss = st.session_state
    state = ss.get(STATE)
    if not state or state.get("scheme") is None:
        return True  # nothing valid written yet: the tables keep what they held
    if state.get("entered") == _fingerprint(state):
        return True
    kind = KIND_OF[state["scheme"].kind]
    built = notation.build(state["scheme"], state["values"], _base(kind, state))
    model = built.model
    if model is None:
        return True
    limits = _form_limits(model) if kind == SURFACE else []
    if limits:
        ss[NOTICE] = ("error", "The sidebar's surface form cannot hold this model ("
                      + "; ".join(limits) + "): it stays in Text.")  # fmt: skip
        return False
    state.setdefault("texts", {})[kind] = state.get("raw", "")
    if kind == SOLUTION:
        _put_solution(model)
    elif kind == SURFACE:
        _put_surface(model)
    else:
        _put_mixed(model)
    ss.setdefault(DRAFTS, {})[kind] = model
    if not notation.parse(state.get("raw", "")).ok:
        ss[NOTICE] = ("warning", "The text had errors: the tables got the last valid "
                      "mechanism.")  # fmt: skip
    return True


def _kinetics_of(couple) -> str:
    """A surface couple's kinetics as the form's single selector reads it."""
    return "nernst" if couple.reversible else "marcus" if couple.marcus else "butler_volmer"


def _form_limits(model: SurfaceModel) -> list[str]:
    """What the sidebar's surface form has no field for: it takes
    one to three one-electron couples sharing one kinetics."""
    out = []
    if len(model.couples) > 3:
        out.append(f"{len(model.couples)} couples, the form takes up to 3")
    if any(c.n != 1 for c in model.couples):
        out.append("a couple with n > 1, the form's couples are one-electron")
    if len({_kinetics_of(c) for c in model.couples}) > 1:
        out.append("couples with different kinetics, the form has one choice for all")
    return out


def _solution_tables(spec: MechanismSpec, v: int) -> dict:
    """The builder's tables_base of `spec` under widget version v."""
    on = spec.pH is not None
    return {"v": v, "tables": spec_to_tables(spec),
            "pH": (on, spec.pH if on else 7.0, spec.pH_ref)}  # fmt: skip


def _put_builder(spec: MechanismSpec, prefix: str = "") -> None:
    """Give the builder with this key prefix `spec`, its tables restarting under new keys."""
    ss = st.session_state
    ss[f"{prefix}tpl"] = spec
    v = ss.get(f"{prefix}tpl_version", 0) + 1
    ss[f"{prefix}tpl_version"] = v
    ss[f"{prefix}tables_base"] = ss[f"{prefix}tables_held"] = _solution_tables(spec, v)


def _put_solution(spec: MechanismSpec) -> None:
    """A solution model into the builder, as the Custom entry (a loaded file does the same)."""
    ss = st.session_state
    if ss.get(TPL_FROM) not in (None, CUSTOM):
        _keep_entry()  # the template entry keeps its own tables for when it is chosen again
    _put_builder(spec)
    ss[TPL_FROM] = CUSTOM
    ss.setdefault(HELD, {})[ENTRY_KEY] = CUSTOM
    ss.pop(ENTRY_KEY, None)  # the selector, not drawn in Text, starts from HELD
    ss.pop(ENTRY_PENDING, None)


def _put_surface(model: SurfaceModel) -> None:
    """A surface model into the sidebar form's fields (as a session restores them)."""
    from app_parts.session import _surface_widgets  # session imports this module

    ss = st.session_state
    values: dict = {}
    _surface_widgets(model, values)
    store = ss.setdefault(HELD, {})
    for key in [k for k in store if isinstance(k, str) and k.startswith("s_")]:
        if key.partition(".")[0] in ("s_S", "s_SQ") or key.startswith("s_ET"):
            del store[key]  # values of another structure
    for key, value in values.items():
        store[key] = value
        ss.pop(key, None)  # a widget still holding its old value would ignore HELD


def _put_mixed(model: MixedModel) -> None:
    """A mixed model into its form and its solution builder, under new widget keys."""
    ss = st.session_state
    ss["mixed_tpl"] = model
    ss["mixed_version"] = ss.get("mixed_version", 0) + 1
    ss.pop(MIXED_BASE, None)
    ss.pop(MIXED_HELD, None)
    _put_builder(model.solution, SOL_PREFIX)


# ------------------------------------------------------------------ settings and base
def _default_base(kind: str):
    """A base with nothing set, for a text whose kind had no model in the tables."""
    spec = MechanismSpec("Mechanism (text)", (), ())
    if kind == SOLUTION:
        return spec
    if kind == SURFACE:
        return SurfaceModel()
    return MixedModel(spec, SurfaceModel())


def _base(kind: str, state: dict):
    """The model whose settings the text keeps (state["base"]), as a model of `kind`."""
    base = state.get("base")
    if kind == SOLUTION:
        if isinstance(base, MixedModel):
            return base.solution
        return base if isinstance(base, MechanismSpec) else _default_base(kind)
    if kind == SURFACE:
        if isinstance(base, (MixedModel, MechanismSpec)):  # the cell's R_u and T go along
            t = base.T_K if isinstance(base, MechanismSpec) else base.surface.T_K
            return replace(SurfaceModel(), Ru_ohm=base.Ru_ohm, T_K=t)
        return base if isinstance(base, SurfaceModel) else _default_base(kind)
    if isinstance(base, MixedModel):
        return base
    if isinstance(base, MechanismSpec):
        # the cell's R_u moves from the solution to the mixed model
        return MixedModel(replace(base, Ru_ohm=0.0), SurfaceModel(T_K=base.T_K),
                          Ru_ohm=base.Ru_ohm)  # fmt: skip
    if isinstance(base, SurfaceModel):  # the cell's R_u and T go along
        spec = replace(_default_base(SOLUTION), T_K=base.T_K)
        return MixedModel(spec, SurfaceModel(T_K=base.T_K), Ru_ohm=base.Ru_ohm)
    return _default_base(kind)


def _settings(kind: str, state: dict, scheme):
    """The inputs the text has no syntax for, drawn under it; returns the base model."""
    ss = st.session_state
    base = _base(kind, state)
    bv = state["bv"]
    if kind in (SOLUTION, MIXED):
        spec = base.solution if kind == MIXED else base
        c1, c2, c3 = st.columns(3)
        on = c1.checkbox("pH-dependent", value=spec.pH is not None, key=f"txt_ph_on{bv}")
        pH = (
            c2.number_input("pH", 0.0, 14.0, float(spec.pH if spec.pH is not None else 7.0),
                            0.1, key=f"txt_ph{bv}")
            if on
            else None
        )  # fmt: skip
        ref = c3.number_input("Reference pH of E⁰", 0.0, 14.0, float(spec.pH_ref), 0.1,
                              key=f"txt_phref{bv}", disabled=not on)  # fmt: skip
        spec = replace(spec, pH=pH, pH_ref=float(ref))
        if kind == SOLUTION:
            # the cell's R_u is the sidebar's (Electrode group), as for the tables
            base = replace(spec, Ru_ohm=float(ss.get(RU_KEY, 0.0) or 0.0),
                           T_K=float(ss.get(T_KEY, 298.15) or 298.15))  # fmt: skip
        else:
            ru = st.number_input(
                "R_u, uncompensated resistance (Ω)", min_value=0.0, value=float(base.Ru_ohm),
                format="%.4g", key=f"txt_mRu{bv}",
                help="One R_u for the cell: the layer, the solution and C_dl all see "
                "E − i·R_u.",
            )  # fmt: skip
            T = st.number_input("T, temperature (K)", 200.0, 400.0, float(base.surface.T_K),
                                key=f"txt_mT{bv}", help=T_HELP)  # fmt: skip
            base = replace(
                base,
                solution=replace(spec, T_K=float(T)),
                Ru_ohm=float(ru),
                surface=replace(base.surface, T_K=float(T)),
            )  # one cell, one T
    else:
        c1, c2, c3 = st.columns(3)
        T = c1.number_input("T (K)", 200.0, 400.0, float(base.T_K), key=f"txt_T{bv}")
        ru = c2.number_input("R_u (Ω)", min_value=0.0, value=float(base.Ru_ohm),
                             format="%.4g", key=f"txt_sRu{bv}")  # fmt: skip
        base = replace(base, T_K=float(T), Ru_ohm=float(ru))
        if scheme.regime == notation.SQUARE:
            sq = base.square if base.square is not None else SurfaceSquare()
            pH = c3.number_input("pH (at the surface)", -2.0, 16.0, float(sq.pH), 0.1,
                                 key=f"txt_spH{bv}")  # fmt: skip
            base = replace(base, square=replace(sq, pH=float(pH)))
        extra = []
        if base.has_interactions:
            extra.append("Frumkin interactions")
        if base.sigma_E0_V > 0:
            extra.append("E⁰′ dispersion")
        if extra:
            st.caption(f"Kept from the tables where the text allows: {', '.join(extra)}.")
    state["base"] = base
    return base


# ------------------------------------------------------------------ following the text
def _follow(state: dict, scheme) -> None:
    """A new valid scheme: carry the values over, flag renames and n/H⁺ edits."""
    old = state.get("scheme")
    if old == scheme:
        return
    carry = notation.carry_over(state["values"], old, scheme)
    state["values"] = carry.values
    state["removed"] = {**state.get("removed", {}), **carry.removed}
    state["renames"] = [(carry, old, scheme, r) for r in carry.renames]
    state["scheme"] = scheme
    state["kind"] = KIND_OF[scheme.kind]
    state["v"] += 1
    if carry.changed:
        st.session_state[NOTICE] = ("info", "; ".join(carry.changed) + ".")


def _renames(state: dict) -> None:
    """Ask about each species that may have been renamed: move its values, or not."""
    for i, (carry, old, new, r) in enumerate(list(state["renames"])):
        where = {notation.SOL: "dissolved", notation.ADS: "adsorbed", notation.FILM: "film"}
        role = "" if r.same_role else " (it does not take part in the same reactions)"
        st.warning(
            f"{r.old} ({where.get(r.phase, r.phase)}) left the text and {r.new} came in"
            f"{role}. Is {r.new} {r.old} renamed? Its values are not moved unless you say so."
        )
        c1, c2 = st.columns(2)
        v = state["v"]
        if c1.button(f"Yes: give {r.new} the values of {r.old}", key=f"txt_ren_y{v}_{i}"):
            moved = notation.apply_rename(carry, old, new, r)
            fresh = notation.defaults(state["scheme"])
            for key, value in moved.items():
                # only into variables still empty since the edit: a typed value stays
                if (
                    key in state["values"]
                    and key in carry.new
                    and repr(state["values"][key]) == repr(fresh.get(key))
                ):
                    state["values"][key] = value
            state["renames"].pop(i)
            state["v"] += 1
            st.rerun()
        if c2.button(f"No: {r.new} is new", key=f"txt_ren_n{v}_{i}"):
            state["renames"].pop(i)
            st.rerun()


def _choices(state: dict, scheme) -> None:
    """One selector per choice (a transfer's or a couple's kinetics, a dissolution's
    reprecipitation), before the numbers."""
    rows = [v for v in notation.variables(scheme) if v.choices]
    if not rows:
        return
    cols = st.columns(min(3, len(rows)))
    changed = False
    for i, var in enumerate(rows):
        now = state["values"].get(var.key, var.default)
        if not isinstance(now, str) or now not in var.choices:
            now = var.default
        pick = cols[i % len(cols)].selectbox(
            f"{var.owner}: {var.label}", var.choices, index=var.choices.index(now),
            key=f"txt_kin{state['v']}_{i}",
        )  # fmt: skip
        if pick != state["values"].get(var.key):
            state["values"][var.key] = pick
            changed = True
    if changed:  # the "not used" marks follow: the tables restart from the values
        state["v"] += 1


def _frame(state: dict, scheme, rows) -> pd.DataFrame:
    """The variables of one phase as an editor table, values as text (1e-5 stays 1e-5)."""
    off = notation.inactive(scheme, state["values"])
    data = []
    for var in rows:
        note = "not used" if var.key in off else "optional" if var.optional else ""
        data.append([var.owner, var.label, var.unit,
                     sci_text(state["values"].get(var.key, var.default)), note])  # fmt: skip
    return pd.DataFrame(data, columns=COLUMNS).astype({"value": object})


def _read(cell):
    """An edited value cell: a number, NaN when empty, or the text itself (reported)."""
    try:
        return parse_number(cell)
    except ValueError:
        return cell if isinstance(cell, str) else math.nan


def _variables(state: dict, scheme) -> None:
    """The generated variables list, one table per phase; edits go into state values."""
    v = state["v"]
    if state.get("frames_v") != v:  # new widget keys: the tables restart from the values
        state["frames"] = {}
        state["frames_v"] = v
    numeric = [var for var in notation.variables(scheme) if not var.choices]
    for phase in (notation.SOL, notation.ADS, notation.FILM):
        rows = [var for var in numeric if var.phase == phase]
        if not rows:
            continue
        st.markdown(PHASE_TITLES[phase])
        base = state["frames"].setdefault(phase, _frame(state, scheme, rows))
        edited = st.data_editor(
            base, key=f"txt_vars{v}_{phase}", hide_index=True, num_rows="fixed",
            disabled=["for", "variable", "unit", "note"],
            column_config={
                "value": st.column_config.TextColumn(
                    help="A number (1e-5 or 0.00001); empty: still to fill in. "
                    "'not used': the kinetics chosen above does not need it."
                ),
            },
        )  # fmt: skip
        for var, cell in zip(rows, edited["value"], strict=True):
            state["values"][var.key] = _read(cell)


# ------------------------------------------------------------------ the editor
def text_editor(kind: str):
    """The mechanism as text above the tabs; returns the model, or None while it is
    incomplete (what is missing is said there)."""
    ss = st.session_state
    state = ss.get(STATE)
    if state is None:  # e.g. a session saved in Text without one: start empty
        _set_state(kind, "", None, {}, None)
        state = ss[STATE]
    with st.expander("Mechanism as text", expanded=True):
        notice = ss.pop(NOTICE, None)
        if notice:
            getattr(st, notice[0])(notice[1])
        st.caption(SYNTAX)
        if TEXT_AREA not in ss:  # not drawn on the last run: start from what was kept
            ss[TEXT_AREA] = state.get("raw", "")
        raw = st.text_area(
            "Mechanism, one reaction per line", key=TEXT_AREA, height=140,
            help="Press Ctrl+Enter (⌘+Enter) or click outside to apply.",
        )  # fmt: skip
        state["raw"] = raw
        parsed = notation.parse(raw)
        if parsed.ok:
            _follow(state, parsed.scheme)
            state["valid"] = raw  # saved with a session while the text has an error
        elif raw.strip():
            st.error("\n".join(f"- {e}" for e in parsed.errors) or "- the text is not valid")
            if state.get("scheme") is not None:
                st.caption("Meanwhile the last valid mechanism and its values are kept below.")
        scheme = state.get("scheme")
        if scheme is None:
            st.info("Write the mechanism above: its variables appear here.")
            note_problem(["the mechanism text " + ("has errors" if raw.strip() else "is empty")])
            return None
        if KIND_OF[scheme.kind] != kind:  # the model control follows the text
            new = KIND_OF[scheme.kind]
            ss[KIND_PENDING] = new
            ss[NOTICE] = ("info", f"Model set to {new}: {WHY_KIND[new]}.")
            st.rerun()
        _renames(state)
        base = _settings(kind, state, scheme)
        diagram = st.container()
        _choices(state, scheme)
        _variables(state, scheme)
        built = notation.build(scheme, state["values"], base)
        for note in built.notes:
            st.caption(note)
        return _checked(kind, built, diagram, scheme, state["values"])


def _layer_missing(scheme, values: dict) -> list[str]:
    """The layer's values (adsorbed or film) still to fill in, named as in the list; the
    dissolved ones are named by the builder's checklist."""
    off = notation.inactive(scheme, values)
    empty = [
        f"{var.owner}: {var.label}"
        for var in notation.variables(scheme)
        if var.phase != notation.SOL and not var.optional and not var.choices
        and var.key not in off and _is_empty(values.get(var.key))
    ]  # fmt: skip
    return [f"Still to fill in: {', '.join(empty)}"] if empty else []


def _is_empty(x) -> bool:
    """An empty value: None or NaN (text that is not a number is a problem of its own)."""
    return x is None or (isinstance(x, float) and math.isnan(x))


def _checked(kind: str, built, diagram, scheme, values: dict):
    """The built model with the working reference, checked as the tables check it."""
    model = built.model
    problems = list(built.problems)
    ref = dsp.model_reference()  # values typed here are in the working reference
    missing = _layer_missing(scheme, values)
    if kind == SURFACE:
        model = replace(model, reference=ref)
        problems += missing
        soft = sense_notes(model)  # a square's chemical-sense warnings
        if soft:
            st.warning("\n".join(f"- {w}" for w in soft))
        if problems:
            st.warning("\n".join(f"- {p}" for p in problems))
            note_problem(problems)
            return None
        return model  # page() shows validate()'s message, as for the form
    spec = model.solution if kind == MIXED else model
    spec = replace(spec, reference=ref)
    scheme_view(diagram, spec, prefix="txt_")
    for line in describe(spec):
        st.text(line)
    _, et_df, ch_df = spec_to_tables(spec)
    # the mixed model's layer square is checked too
    layer = sense_notes(replace(model.surface, reference=ref)) if kind == MIXED else []
    soft = proton_warnings(et_df, spec.pH) + spec.pH_range_warnings() + sense_notes(spec) + layer
    if soft:
        st.warning("\n".join(f"- {w}" for w in soft))
    items = checklist(spec, et_df, ch_df)
    check = spec
    if kind == MIXED and spec.species and all(sp.c_mM == 0 for sp in spec.species):
        # validate() asks for some bulk; a mixed model may start with none (as the form)
        check = replace(spec, species=(replace(spec.species[0], c_mM=1.0), *spec.species[1:]))
    # the fast steps in the form the Numerics group runs them (mixed: lumped)
    rows = "lumped" if kind == MIXED else equilibrium_choice()
    others = problems + missing + check.problems(include_missing=False, equilibrium=rows)
    notes = checklist_notes(items)
    if notes:
        st.caption(notes)
    if others or items[MISSING]:
        st.warning(checklist_markdown(items, others))
        note_problem(checklist_lines(items, others))
        return None
    network_notices(spec)  # the solution side of a mixed model too, as in its builder
    if kind == SOLUTION:
        st.success("Mechanism complete.")
        return spec
    model = replace(model, solution=spec, surface=replace(model.surface, reference=ref))
    try:
        model.validate()
    except ValueError as exc:
        st.warning(f"Mixed model not supported: {exc}")
        note_problem([f"mixed model not supported: {exc}"])
        return None
    st.success("Mixed model complete.")
    return model


# ------------------------------------------------------------------ sessions
def _plain(x):
    """A value as YAML writes it: None for empty, else the number or the text."""
    if isinstance(x, float) and math.isnan(x):
        return None
    if hasattr(x, "item"):
        x = x.item()
    return x


def _settings_of(base) -> dict:
    """The settings of a base model the text keeps, as plain data."""
    if isinstance(base, MechanismSpec):
        return {"name": base.name, "notes": base.notes, "pH": base.pH,
                "pH_ref": base.pH_ref, "Ru_ohm": base.Ru_ohm,
                **({"T_K": base.T_K} if base.T_K != 298.15 else {})}  # fmt: skip
    if isinstance(base, SurfaceModel):
        return {"T_K": base.T_K, "Ru_ohm": base.Ru_ohm, "beta": base.beta,
                "gamma": base.gamma, "lam": base.lam, "mu": base.mu,
                "sigma_E0_V": base.sigma_E0_V,
                "square_pH": base.square.pH if base.square is not None else None}  # fmt: skip
    if isinstance(base, MixedModel):
        return {"solution": _settings_of(base.solution), "Ru_ohm": base.Ru_ohm}
    return {}


# The ranges of the fields that show each setting (a value outside one would make
# Streamlit refuse to draw the field).
SETTING_RANGES = {"pH": (0.0, 14.0), "pH_ref": (0.0, 14.0), "T_K": (200.0, 400.0),
                  "Ru_ohm": (0.0, math.inf), "square_pH": (-2.0, 16.0)}  # fmt: skip


def _number(s: dict, key: str, default, none_ok: bool = False):
    """A setting as a finite float in its field's range (or None where allowed);
    ValueError otherwise."""
    x = s.get(key, default)
    if x is None and none_ok:
        return None
    if isinstance(x, bool) or not isinstance(x, numbers.Real) or not math.isfinite(x):
        raise ValueError(f"{key} must be a finite number, not {x!r}")
    lo, hi = SETTING_RANGES.get(key, (-math.inf, math.inf))
    if not lo <= x <= hi:
        raise ValueError(f"{key} must be from {lo:g} to {hi:g}, not {x!r}")
    return float(x)


def _base_of(kind: str, s) -> object:
    """A base model of `kind` from _settings_of's data; ValueError when malformed."""
    if not isinstance(s, dict):
        raise ValueError("settings must be a mapping")
    if kind == SOLUTION:
        name, notes = s.get("name", "Mechanism (text)"), s.get("notes", "")
        if not isinstance(name, str) or not isinstance(notes, str):
            raise ValueError("name and notes must be text")
        return MechanismSpec(name, (), (), pH=_number(s, "pH", None, True),
                             pH_ref=_number(s, "pH_ref", 0.0), notes=notes,
                             Ru_ohm=_number(s, "Ru_ohm", 0.0),
                             T_K=_number(s, "T_K", 298.15))  # fmt: skip
    if kind == SURFACE:
        sq = _number(s, "square_pH", None, True)
        return SurfaceModel(
            T_K=_number(s, "T_K", 298.15), Ru_ohm=_number(s, "Ru_ohm", 0.0),
            beta=_number(s, "beta", 0.0), gamma=_number(s, "gamma", 0.0),
            lam=_number(s, "lam", 0.0), mu=_number(s, "mu", 0.0),
            sigma_E0_V=_number(s, "sigma_E0_V", 0.0),
            square=None if sq is None else SurfaceSquare(pH=sq),
        )  # fmt: skip
    sol = _base_of(SOLUTION, s.get("solution") or {})
    return MixedModel(sol, SurfaceModel(T_K=sol.T_K), Ru_ohm=_number(s, "Ru_ohm", 0.0))


def session_block() -> dict:
    """Mode, text, values and kept settings, for the session file's `app` block."""
    ss = st.session_state
    out: dict = {"mode": ss.get(MODE_LAST, TABLES)}
    state = ss.get(STATE)
    if state is not None:
        out["text"] = state.get("raw", "")
        valid = state.get("valid")
        if state.get("scheme") is not None and not notation.parse(out["text"]).ok and valid:
            out["valid_text"] = valid  # the last valid mechanism, which the app still runs
        out["values"] = {k: _plain(v) for k, v in sorted(state["values"].items())}
        kind = state.get("kind")
        if kind is not None:
            out["kind"] = kind
            out["settings"] = _settings_of(_base(kind, state))
    return out


def restore_block(block, kind: str, notes: list[str]) -> None:
    """A session's text block back: mode, text, values (each checked), settings."""
    ss = st.session_state
    if not block:
        return
    if not isinstance(block, dict):
        notes.append("mechanism text not restored: not a mapping")
        return
    mode = block.get("mode", TABLES)
    if mode not in MECH_MODES:
        notes.append(f"mechanism mode {mode!r} not known: Tables")
        mode = TABLES
    text = block.get("text")
    if text is not None:
        if not isinstance(text, str):
            notes.append("mechanism text not restored: not text")
            text = None
    if text is not None:
        values = {}
        for key, value in (block.get("values") or {}).items():
            if value is None:
                values[str(key)] = math.nan
            elif isinstance(value, str) or (
                isinstance(value, numbers.Real) and not isinstance(value, bool)
            ):
                values[str(key)] = float(value) if not isinstance(value, str) else value
            else:
                notes.append(f"text variable {key} not restored: {value!r}")
        parsed = notation.parse(text)
        scheme = parsed.scheme if parsed.ok else None
        valid = block.get("valid_text")
        if scheme is None and isinstance(valid, str) and notation.parse(valid).ok:
            scheme = notation.parse(valid).scheme  # the text has an error: run the last valid
        if scheme is not None:
            values = notation.carry_over(values, None, scheme).values
            kind = KIND_OF[scheme.kind]
        if not parsed.ok and text.strip():
            notes.append(
                "the saved mechanism text has errors: fix them"
                + (" (the last valid mechanism runs meanwhile)" if scheme else "")
            )
        try:
            base = _base_of(kind, block.get("settings") or {})
        except (TypeError, ValueError) as exc:
            notes.append(f"settings of the mechanism text not restored ({exc})")
            base = None
        _set_state(kind, text, scheme, values, base)
        if scheme is not None and isinstance(valid, str) and not parsed.ok:
            ss[STATE]["valid"] = valid
        if mode == TEXT:  # the model kind follows the text, as while editing it
            ss[KIND_KEY] = ss[KIND_LAST] = kind
    ss[MODE_KEY] = ss[MODE_LAST] = mode


def reset() -> None:
    """Forget the editor (a session load replaces every input)."""
    ss = st.session_state
    for key in (STATE, TEXT_AREA, DRAFTS, NOTICE, MODE_KEY, MODE_LAST, KIND_PENDING):
        ss.pop(key, None)
    # the editor's widgets: a restored editor restarts its versions at 1, and an old
    # widget under the same key would replay its value over the session's
    for key in [k for k in ss.keys() if isinstance(k, str) and k.startswith("txt_")]:
        del ss[key]
