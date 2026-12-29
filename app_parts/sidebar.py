"""Sidebar: mechanism builder, surface form, electrode, waveform, numerics, engine; and the
model-kind control and state summary that app.main draws in the main area.

The sidebar is in collapsible groups (Chemistry or Surface layer, Electrode, Technique,
Numerics), and every widget keeps its value across a switch of model kind (held). The mixed
model's own form (layer, exchanges) is in app_parts/mixed_form.py; its sidebar holds only
the electrode, the sweep and the numerics (mixed_sidebar). The engine of a solution model
(engine_form) is drawn into the Numerics group by app.main, once the model is known.
"""

from __future__ import annotations

import inspect
import math
import numbers
from dataclasses import replace
from typing import NamedTuple

import streamlit as st
import yaml

from app_parts import display as dsp
from app_parts.common import (
    CUSTOM,
    KIND_PENDING,
    MIXED,
    MODE_LAST,
    SOLUTION,
    SOLUTION_KINETICS,
    SURFACE,
    SURFACE_KINETICS,
    SURFACE_LABELS,
    SURFACE_REGIMES,
    TEXT,
    label,
    note_problem,
)
from echemlab import background as bgm
from echemlab import engine, io, scheme, surface
from echemlab import reference as refel
from echemlab.config import load_yaml, mechanism_from_yaml, mechanism_to_yaml
from echemlab.mechanism import TEMPLATES, MechanismSpec, from_chemistry
from echemlab.mixed import MixedModel
from echemlab.params import (
    NUMERICS_PRESETS,
    RETIRED_ENGINES,
    Acquisition,
    Chemistry,
    Electrode,
    Numerics,
    Pulse,
    Waveform,
)
from echemlab.sense import notes as sense_notes
from echemlab.surface import SurfaceCouple, SurfaceModel, SurfaceSquare
from echemlab.tables import (
    DERIVED,
    ET_KINETICS,
    FORMS,
    KINDS,
    MISSING,
    NERNST,
    SCI_CHEMISTRY,
    SCI_HELP,
    SCI_SPECIES,
    SCI_TRANSFERS,
    UNUSED,
    checklist,
    describe,
    from_editor,
    proton_warnings,
    same_tables,
    spec_to_tables,
    tables_to_spec,
    to_editor,
    units_table,
    with_pka_columns,
)

# Session-state key of the solution sidebar's R_u field, which the builder also reads; and
# the value a loaded mechanism file sets it to on the next run (a widget's value cannot be
# set once it is drawn, and the sidebar is drawn before the builder).
RU_KEY = "sol_Ru"
RU_PENDING = "sol_Ru_from_file"
RU_NOTICE = "sol_Ru_notice"  # says, once, that a loaded file changed R_u
REF_NOTICE = "ref_notice"  # says, once, what a loaded file's reference did to E⁰
# A copy of the field's value that Streamlit keeps: it drops a widget's state on a run that
# does not draw it (Surface, Mixed), and the builder would then run its mechanism at R_u 0.
RU_KEPT = "sol_Ru_kept"
# The solution sidebar's temperature field, as R_u's: its key (the builder reads it), the
# value a loaded file sets it to on the next run, and the copy kept across Surface/Mixed.
T_KEY, T_PENDING, T_KEPT = "sol_T", "sol_T_from_file", "sol_T_kept"
T_RANGE_K = (200.0, 400.0)  # the surface form's range (its "T (K)" field)
T_HELP = (
    "Uniform cell temperature (298.15 K = 25 °C). It enters only F/RT: Nernst, the "
    "Butler–Volmer and Marcus–Hush–Chidsey exponents, the pH slope and the cycle checks. "
    "D, k⁰, E⁰′, α, λ, k and pKa are not converted: give their values at this temperature "
    "(manual: Known limitations)."
)
# st.data_editor took `placeholder` (text of an empty cell) after the streamlit>=1.40 floor.
_EDITOR_PLACEHOLDER = "placeholder" in inspect.signature(st.data_editor).parameters
# st.segmented_control took `required` (no deselecting) after the floor too.
_SEGMENTED_REQUIRED = "required" in inspect.signature(st.segmented_control).parameters

# Every sidebar widget's last value, by key. Streamlit drops the state of a
# widget on any run that does not draw it, so a trip to another model kind reset the whole
# form; held() starts a widget from this copy instead of from its default.
HELD = "sidebar_held"

# Display formats of the number fields: constants that span decades in scientific
# notation, potentials to the mV, everything else to four significant figures. A field in
# scientific notation gets a row of its own: two to a row cut "7.000e-6" to "7.00e-".
FMT_SCI, FMT_E, FMT_G = "%.3e", "%.3f", "%.4g"

# The model kind, chosen above the page rather than in the sidebar.
KIND_KEY = "model_kind"
KIND_LAST = "model_kind_last"  # what a deselected control falls back to
MODEL_KINDS = (SOLUTION, SURFACE, MIXED)

# One selector for every mechanism of a solution model: the single-couple
# cases keep their quick form (Chemistry, the 1.0 path: fit names, closed-form checks), the
# builder's templates load into the builder above the tabs, Custom keeps what it holds.
# Only discovery is unified; the simple path is not switched to MechanismSpec.
# Schemes only: a template of one chemical system (dopamine) stays in TEMPLATES, the mixed
# form's Start from and examples/mechanisms/, not in the selector. EC₂ and DISP are two
# classic schemes the core runs. Cited values of real systems load from Simulate's *Load
# literature case*.
QUICK = ("E", "EC", "EC'")
SCHEMES = ("ECE", "EE", "Square scheme (1e⁻/1H⁺)", "EC₂", "DISP")
MECHANISMS = (*QUICK, *SCHEMES, CUSTOM)
# Entries of 1.1 sessions that left the selector, and where they restore (session.py).
OLD_ENTRIES = {"Dopamine (2e⁻/2H⁺, cyclization)": CUSTOM}
ENTRY_TEXT = {
    "E": "One redox couple, Ox + n e⁻ ⇌ Red.",
    "EC": "One couple; the species the electrode makes decays, first order, to an inactive "
    "product.",
    "EC'": "One couple; a substrate in excess turns the species the electrode makes back "
    "into the starting one (catalysis, pseudo-first order).",
    "ECE": "Two couples joined by a first-order step: A + e⁻ ⇌ B, B → C, C + e⁻ ⇌ D.",
    "EE": "Two one-electron transfers in a row, A ⇌ B ⇌ C.",
    "Square scheme (1e⁻/1H⁺)": "Ox/Red and HOx/HRed joined by two protonations; one pKa "
    "follows from the cycle (pH-dependent).",
    "EC₂": "One couple; the species the electrode makes dimerizes, 2 B → B₂ (second order).",
    "DISP": "A + e⁻ ⇌ B, B ⇌ C, then C takes its electron from B in solution: "
    "B + C → A + D (disproportionation).",
    CUSTOM: "What the builder holds: a template you edited, or a mechanism or fit.yaml you "
    "loaded there.",
}
ENTRY_KEY = "sol_mechanism"
# The entry a loaded file switches the selector to on the next run (the selector is drawn
# before the builder, and a widget's value cannot be set once it is drawn).
ENTRY_PENDING = "sol_mechanism_from_file"
# The entry whose mechanism the builder holds, and what each other builder entry held when
# it was left ({entry: (spec, tables_held)}): coming back to an entry restores its tables.
TPL_FROM = "tpl_from"
TPL_KEPT = "tpl_kept"
# What the sidebar's model group says while the mechanism is defined as text.
TEXT_SIDEBAR = (
    "The mechanism is defined as text above the tabs. Choose *Tables* there to edit it in "
    "this group's form instead; switching keeps every value."
)


# characters Windows refuses in a file name; a literature case's mechanism name has some
# ('GOx/glucose', 'Cu(II)/Cu(I)/Cu(Hg)'), and the browser rewrote them its own way
_NOT_IN_FILE_NAMES = str.maketrans({c: "_" for c in '/\\:*?"<>|'})


_RESERVED = {"con", "prn", "aux", "nul"} | {f"{d}{k}" for d in ("com", "lpt") for k in range(1, 10)}


def _file_stem(name: str) -> str:
    """name as a file name on Windows: forbidden characters → _, reserved names (con, nul…)
    suffixed with _."""
    stem = name.translate(_NOT_IN_FILE_NAMES)
    return f"{stem}_" if stem.lower() in _RESERVED else stem


def held(draw, label: str, key: str, default, **kwargs):
    """Draw widget `draw` (e.g. box.number_input) under `key`, starting from the value it had
    the last time it was drawn, else from `default`.

    The starting value goes in through session state and the widget gets no value= or
    index=: Streamlit warns about a widget that has both.
    """
    store = st.session_state.setdefault(HELD, {})
    if key not in st.session_state:
        st.session_state[key] = store.get(key, default)
    value = draw(label, key=key, **kwargs)
    store[key] = value
    return value


def _kind_not_cleared() -> None:
    """Clicking the selected kind again deselects it (before `required`): reselect it."""
    if st.session_state.get(KIND_KEY) is None:
        st.session_state[KIND_KEY] = st.session_state.get(KIND_LAST, SOLUTION)


def model_kind_control(box) -> str:
    """Solution / Surface / Mixed as a segmented control in the main area.

    Each kind keeps its sidebar values across a switch (held) and the builder its tables.
    """
    if KIND_PENDING in st.session_state:  # the kind a text asked for on the last run
        st.session_state[KIND_KEY] = st.session_state.pop(KIND_PENDING)
    if KIND_KEY not in st.session_state:
        st.session_state[KIND_KEY] = SOLUTION
    extra = {"required": True} if _SEGMENTED_REQUIRED else {}
    kind = box.segmented_control(
        "Model", MODEL_KINDS, key=KIND_KEY, on_change=_kind_not_cleared,
        help="Species diffusing in solution, confined to the electrode (adsorbed layer, "
        "drop-cast film), or both: a Langmuir layer whose states exchange with species in "
        "solution (echem-lab's native solver). Each keeps its inputs when you switch.",
        **extra,
    )  # fmt: skip
    kind = kind or st.session_state.get(KIND_LAST, SOLUTION)
    st.session_state[KIND_LAST] = kind
    return kind


def _load_template(name: str, prefix: str = "") -> None:
    """Put template `name` into the builder, under new editor keys (its tables restart)."""
    # A template declaring a reference (dopamine: SCE, its literature case's) is
    # converted to the working one, as a loaded file is; the note says by how much.
    spec, ref_note = refel.rebase_mechanism(TEMPLATES[name](), dsp.working_reference())
    st.session_state[f"{prefix}tpl"] = spec
    if ref_note:
        st.session_state[f"{prefix}{REF_NOTICE}"] = ref_note
    st.session_state[f"{prefix}tpl_version"] = st.session_state.get(f"{prefix}tpl_version", 0) + 1


def _keep_entry() -> None:
    """Keep the builder's mechanism, tables and pH under the entry that owns them (TPL_FROM),
    for when that entry is chosen again."""
    owner = st.session_state.get(TPL_FROM)
    if owner is not None and "tpl" in st.session_state:
        st.session_state.setdefault(TPL_KEPT, {})[owner] = (
            st.session_state["tpl"],
            st.session_state.get("tables_held"),
        )


def _restore_entry(entry: str) -> bool:
    """Put back what `entry` held when it was left, under new editor keys; False if none."""
    kept = st.session_state.get(TPL_KEPT, {}).get(entry)
    if kept is None:
        return False
    spec, tables = kept
    st.session_state["tpl"] = spec
    v = st.session_state.get("tpl_version", 0) + 1
    st.session_state["tpl_version"] = v
    if tables is not None:  # the editors restart from these tables, not from the spec
        st.session_state["tables_base"] = {**tables, "v": v}
    return True


def builder_entry(entry: str) -> None:
    """Give the solution builder the mechanism of the sidebar's entry.

    Each builder entry (a template or Custom) keeps its own tables: leaving it for another
    one and coming back restores them; a first visit to a template loads its values; Custom
    starts from what the builder held (the first template, as in 1.0, if nothing). The
    button starts the chosen template again.
    """
    owner = st.session_state.get(TPL_FROM)
    again = entry in TEMPLATES and st.button(
        "Start again from the template", key="tpl_load",
        help="Your values in the tables below are lost. Choosing another entry and coming "
        "back keeps them.",
    )  # fmt: skip
    if again:
        _load_template(entry)
    elif owner != entry:
        _keep_entry()
        if not _restore_entry(entry):
            if entry in TEMPLATES:
                _load_template(entry)
            elif "tpl" not in st.session_state:
                _load_template(next(iter(TEMPLATES)))
            # else Custom on a first visit: a copy of what the builder holds
    st.session_state[TPL_FROM] = entry


def _tables_now(prefix: str) -> tuple[tuple, tuple] | None:
    """(tables, pH) the builder with this prefix holds, as of its last run: its edited
    tables if drawn since the mechanism last changed, else those it will start from; None
    if it holds no mechanism yet."""
    ss = st.session_state
    tpl = ss.get(f"{prefix}tpl")
    if tpl is None:
        return None
    v = ss.get(f"{prefix}tpl_version", 0)
    for key in ("tables_held", "tables_base"):
        got = ss.get(f"{prefix}{key}")
        if got is not None and got["v"] == v:
            return got["tables"], tuple(got["pH"])
    return spec_to_tables(tpl), _template_pH(tpl)


def _template_pH(spec: MechanismSpec) -> tuple:
    """The builder's pH fields (on, pH, reference pH) for a freshly loaded mechanism."""
    return spec.pH is not None, spec.pH or 7.0, spec.pH_ref


def template_held(prefix: str) -> str | None:
    """The template whose unedited tables (and pH fields) the builder holds, or None: edited,
    loaded from a file or a session, or empty."""
    now = _tables_now(prefix)
    if now is None:
        return None
    tables, ph = now
    tpl: MechanismSpec = st.session_state[f"{prefix}tpl"]
    for name, make in TEMPLATES.items():
        spec = make()
        # What the tables do not show counts too: a file with a template's tables but its
        # own name, notes or R_u is not that template.
        own = (tpl.name, tpl.notes, tpl.Ru_ohm) == (spec.name, spec.notes, spec.Ru_ohm)
        if own and tuple(ph) == _template_pH(spec) and same_tables(tables, spec_to_tables(spec)):
            return name
    return None


def template_choice(prefix: str) -> None:
    """'Start from' and 'Load template' of a builder that offers its own templates (the
    mixed form's solution side).

    Choosing a template loads it at once while the tables hold an unedited template (or
    nothing): nothing is lost. Tables with edits (or a loaded file) are kept until Load
    template is pressed: once the choice is changed to another mechanism, a notice says the
    tables and the scheme are still the old one, and the button is primary. Load template
    always replaces the tables.
    """
    ss = st.session_state
    key = f"{prefix}tpl_choice"
    held_name = template_held(prefix)
    if held_name is not None:
        # The choice shows the template the tables hold when they were not changed through
        # it: a file, a session, a trip to another model kind (Streamlit drops the box).
        ss[key] = held_name
    c1, c2 = st.columns([3, 1])
    choice = held(
        c1.selectbox, "Start from", key, next(iter(TEMPLATES)), options=list(TEMPLATES),
        on_change=_choice_changed, args=(prefix,),
    )  # fmt: skip
    if f"{prefix}tpl" not in ss:  # first visit
        _load_template(choice, prefix)
        held_name = choice
    # Edited tables differ from the choice once the box was changed while they held them
    # (not merely because a file or a session put a mechanism there) and names another one.
    changed = ss.get(f"{prefix}tpl_choice_changed") == ss.get(f"{prefix}tpl_version")
    differs = held_name is None and changed and choice != ss[f"{prefix}tpl"].name
    # on_click: loaded before this run draws anything, so the button and the notice
    # already show the tables as replaced
    c2.button(
        "Load template", width="stretch", key=f"{prefix}tpl_load",
        type="primary" if differs else "secondary", on_click=_load_chosen, args=(prefix,),
        help="Replace the tables with the chosen template; your edits to them are lost.",
    )  # fmt: skip
    if differs:
        tpl: MechanismSpec = ss[f"{prefix}tpl"]
        st.warning(template_notice(choice, tpl.name))


def _choice_changed(prefix: str) -> None:
    """A new 'Start from' choice: load it at once if the tables hold an unedited template."""
    ss = st.session_state
    if template_held(prefix) is not None:
        _load_template(ss[f"{prefix}tpl_choice"], prefix)
    else:  # edits to keep: the notice shows until the tables change (a new tpl_version)
        ss[f"{prefix}tpl_choice_changed"] = ss.get(f"{prefix}tpl_version")


def _load_chosen(prefix: str) -> None:
    """Load template: the chosen template replaces the tables, edited or not (as in 1.0)."""
    _load_template(st.session_state[f"{prefix}tpl_choice"], prefix)


def template_notice(choice: str, holding: str) -> str:
    """The builder's notice when 'Start from' differs from the edited tables it holds."""
    if holding in TEMPLATES:
        return (
            f"Selected: {choice}. The tables and the scheme below are still {holding}, with "
            "your edits. Press Load template to replace them; your edits will be lost."
        )
    return (
        f"Selected: {choice}. The tables and the scheme below still hold {holding} (loaded "
        "or edited). Press Load template to replace them; what they hold will be lost."
    )


def mechanism_builder(
    title: str = "Mechanism builder",
    empty_bulk_ok: bool = False,
    prefix: str = "",
    entry: str | None = None,
) -> MechanismSpec | None:
    """Edit a general mechanism as three tables; returns it when valid, else None.

    empty_bulk_ok: the solution side of a mixed model, whose material may all start on the
    electrode (every bulk concentration 0), as MixedModel.validate accepts.
    prefix: of every session-state and widget key, so the mixed form's solution side ("mx_")
    and the solution builder never overwrite each other.
    entry: the sidebar's mechanism entry (solution builder): it chooses the template.
    None (the mixed form): the builder offers its own template choice.
    """
    with st.expander(title, expanded=True):
        if entry is not None:
            builder_entry(entry)
        else:
            template_choice(prefix)
        up = st.file_uploader(
            "…or load a mechanism (.yaml, also a fit.yaml exported in builder mode)",
            type=["yaml", "yml"],
            key=f"{prefix}mech_upload",
        )
        if up is None:  # removed: the same file uploaded again loads again
            st.session_state.pop(f"{prefix}mech_loaded", None)
        if up is not None and st.session_state.get(f"{prefix}mech_loaded") != up.file_id:
            try:
                text = io.decode_text(up.getvalue())
                spec = mechanism_from_yaml(text)
                # A file declaring another reference is converted to the working one,
                # once, here; the note says by how much (or why not).
                spec, ref_note = refel.rebase_mechanism(spec, dsp.working_reference())
                # The loader does not validate (drafts load), but R_u is used at once.
                ru = spec.Ru_ohm
                if isinstance(ru, bool) or not isinstance(ru, numbers.Real):
                    raise ValueError(f"Ru_ohm must be a number (Ω), not {ru!r}")
                try:  # a 400-digit integer is Real, but isfinite() overflows on it
                    usable = math.isfinite(ru) and ru >= 0
                except OverflowError:
                    usable = False
                if not usable:
                    raise ValueError(f"Ru_ohm must be finite and ≥ 0 Ω, not {ru!r}")
                # the solution builder only: a mixed model is native-only, no radio
                engine_choice = None if prefix else engine_from_file(text)
                rows_choice = None if prefix else equilibrium_from_file(text)
                leaving = entry is not None and entry != CUSTOM  # the file goes to Custom
                if leaving:  # the template entry keeps its tables (the last run's) first
                    _keep_entry()
                st.session_state[f"{prefix}tpl"] = spec
                if ref_note:
                    st.session_state[f"{prefix}{REF_NOTICE}"] = ref_note
                else:
                    st.session_state.pop(f"{prefix}{REF_NOTICE}", None)
                if engine_choice is not None:  # set before engine_form draws the radio
                    st.session_state[ENGINE_KEY] = engine_choice
                if rows_choice is not None:  # likewise for the fast-equilibria radio
                    st.session_state[EQUILIBRIUM_KEY] = rows_choice
                st.session_state[f"{prefix}tpl_version"] += 1
                st.session_state[f"{prefix}mech_loaded"] = up.file_id
                again = False  # the sidebar is drawn: a value it shows changes on a rerun
                if leaving:
                    # The builder holds the file, not the entry's template: the sidebar
                    # says Custom on the next run.
                    st.session_state[TPL_FROM] = CUSTOM
                    st.session_state[ENTRY_PENDING] = CUSTOM
                    again = True
                if not prefix and spec.T_K != st.session_state.get(T_KEY, 298.15):
                    st.session_state[T_PENDING] = float(spec.T_K)  # drawn: on the rerun
                    again = True
                if not prefix and spec.Ru_ohm != st.session_state.get(RU_KEY, 0.0):
                    # The file's R_u (0 if it names none) goes into the sidebar field, so
                    # field, run, fit and manifest agree; the field is drawn: run again.
                    st.session_state[RU_PENDING] = float(spec.Ru_ohm)
                    why = "" if spec.Ru_ohm else ": the file names no R_u"
                    st.session_state[RU_NOTICE] = (
                        f"Sidebar R_u set to {spec.Ru_ohm:g} Ω from {up.name}{why}."
                    )
                    again = True
                if again:
                    st.rerun()
            except (ValueError, yaml.YAMLError) as exc:
                st.error(f"{up.name}: {exc}")
        tpl: MechanismSpec = st.session_state[f"{prefix}tpl"]
        v = st.session_state[f"{prefix}tpl_version"]  # new widget keys when a template is loaded
        if tpl.notes:
            st.caption(tpl.notes)
        if not prefix and RU_NOTICE in st.session_state:
            st.info(st.session_state.pop(RU_NOTICE))
        ref_note = st.session_state.pop(f"{prefix}{REF_NOTICE}", None)
        if ref_note:  # converted: info; loaded as written: warning
            (st.warning if "Not converted" in ref_note else st.info)(ref_note)
        if prefix and tpl.Ru_ohm:  # the mixed model holds the cell's R_u, not its solution
            st.caption(
                f"This file's R_u = {tpl.Ru_ohm:g} Ω is not used here: set the mixed "
                "model's own R_u."
            )
        # Back from another model kind: Streamlit dropped the editors' state, so they
        # restart, under new keys, from the tables they last returned and the pH they had.
        last = st.session_state.get(f"{prefix}tables_held")
        if last is not None and last["v"] == v and f"{prefix}sp{v}" not in st.session_state:
            v += 1
            st.session_state[f"{prefix}tpl_version"] = v
            if st.session_state.get(f"{prefix}tpl_choice_changed") == v - 1:
                # same tables under new keys: a Start-from notice still stands
                st.session_state[f"{prefix}tpl_choice_changed"] = v
            st.session_state[f"{prefix}tables_base"] = {**last, "v": v}
        base = st.session_state.get(f"{prefix}tables_base")
        if base is not None and base["v"] == v:
            (sp_df, et_df, ch_df), (ph_on, ph_value, ph_ref) = base["tables"], base["pH"]
        else:
            sp_df, et_df, ch_df = spec_to_tables(tpl)
            ph_on, ph_value, ph_ref = tpl.pH is not None, tpl.pH or 7.0, tpl.pH_ref
        et_df = with_pka_columns(et_df)  # older saved tables have no pKa columns
        # The scheme is drawn above the tables but from what they hold after this run's
        # edits, so its place is reserved here and filled once the spec is read.
        diagram = st.container()

        # Empty cells show "—" (NaN or None underneath; the scientific columns are text,
        # tables.to_editor/from_editor). `placeholder` came after the streamlit>=1.40
        # floor: pass it when known.
        ed = {"placeholder": "—"} if _EDITOR_PLACEHOLDER else {}
        st.markdown("**Species** — D in cm²/s, bulk concentration in mM (0 if not present)")
        sp_df = st.data_editor(
            to_editor(sp_df, SCI_SPECIES),
            num_rows="dynamic",
            key=f"{prefix}sp{v}",
            hide_index=True,
            column_config={
                "name": st.column_config.TextColumn(
                    help="A short name, used by the transfers and steps below."
                ),
                "D (cm²/s)": st.column_config.TextColumn(
                    help=f"Diffusion coefficient, cm²/s. Required. {SCI_HELP}"
                ),
                "c bulk (mM)": st.column_config.NumberColumn(
                    format="%.3g",
                    help="Bulk concentration, mM. Empty or 0: not present at the start. "
                    "With a pH-dependent pair, the total of both forms (split by pH).",
                ),
            },
            **ed,
        )
        sp_df = from_editor(sp_df, SCI_SPECIES)
        st.markdown(
            "**Electron transfers** — ox + n e⁻ (+ H⁺) ⇌ red. E⁰ in V; with H⁺ > 0, at the "
            "reference pH. k⁰ in cm/s, λ in eV. Each row's *kinetics* says which it uses."
        )
        et_df = st.data_editor(
            to_editor(et_df, SCI_TRANSFERS),
            num_rows="dynamic",
            key=f"{prefix}et{v}",
            hide_index=True,
            column_config={
                "n": st.column_config.NumberColumn(
                    min_value=1, step=1, help="Electrons transferred, a whole number ≥ 1."
                ),
                "H⁺": st.column_config.NumberColumn(
                    min_value=0,
                    step=1,
                    help="Protons taken up with the electrons (0: none). With H⁺ > 0, E⁰ "
                    "is the value at the reference pH set below."
                    # what the slope assumes, and empty vs 0
                    " E⁰′ then moves by −59 mV·(H⁺/n) per pH unit at 25 °C, a straight line "
                    "valid only between the pKa of Ox and of Red; when both are known, the "
                    "square scheme describes the couple at every pH. Empty is read as 0.",
                ),
                # the validity range of that straight line, never used to compute
                "pKa Ox": st.column_config.NumberColumn(
                    format="%.3g",
                    help="Optional: pKa of the oxidised form. Below it the linear pH "
                    "dependence is not valid, and a pH there is warned about. Not used in "
                    "the calculation.",
                ),
                "pKa Red": st.column_config.NumberColumn(
                    format="%.3g",
                    help="Optional: pKa of the reduced form. Above it the linear pH "
                    "dependence is not valid, and a pH there is warned about. Not used in "
                    "the calculation.",
                ),
                "E⁰ (V)": st.column_config.NumberColumn(
                    format="%.3f", help="Standard potential, V vs your reference. Required."
                ),
                "kinetics": st.column_config.SelectboxColumn(
                    options=ET_KINETICS,
                    required=True,
                    default=NERNST,
                    help="Nernstian: k⁰, α and λ not used. Butler–Volmer: k⁰ and α "
                    "required, λ not used. Marcus–Hush–Chidsey: k⁰ and λ required, n = 1, "
                    "α not used.",
                ),
                "k⁰ (cm/s)": st.column_config.TextColumn(
                    help=f"Standard rate constant, cm/s. Butler–Volmer and Marcus only. {SCI_HELP}"
                ),
                "α": st.column_config.NumberColumn(
                    min_value=0.05,
                    max_value=0.95,
                    help="Transfer coefficient. Butler–Volmer only.",
                ),
                "λ (eV)": st.column_config.NumberColumn(
                    min_value=0.01,
                    max_value=100.0,
                    format="%.3g",
                    help="Reorganisation energy, eV. Marcus–Hush–Chidsey only.",
                ),
            },
            **ed,
        )
        et_df = from_editor(et_df, SCI_TRANSFERS)
        st.markdown(
            "**Chemical steps** — names separated by commas; the units of k follow the "
            "kind (table below). A pKa gates the rate at the solution pH."
        )
        ch_df = st.data_editor(
            to_editor(ch_df, SCI_CHEMISTRY),
            num_rows="dynamic",
            key=f"{prefix}ch{v}",
            hide_index=True,
            column_config={
                "kind": st.column_config.SelectboxColumn(
                    options=KINDS,
                    required=True,
                    help="first_order A → B (k s⁻¹); reversible A ⇌ B (k_f, k_b s⁻¹); "
                    "second_order A + B → C (products C, D, or B, B for A + C → 2 B), "
                    "dimerization 2A → A2, disproportionation 2B → A + C (k M⁻¹ s⁻¹; a k_b "
                    "makes them reversible, its unit in the units table); protonation "
                    "base + H⁺ ⇌ acid (k M⁻¹ s⁻¹ by H⁺, backward rate from the pKa).",
                ),
                "reactants": st.column_config.TextColumn(
                    help="Species names, separated by commas."
                ),
                "products": st.column_config.TextColumn(
                    help="Species names, separated by commas; empty: an inactive product."
                ),
                "k": st.column_config.TextColumn(
                    help="Forward rate constant: s⁻¹ for first-order and reversible steps, "
                    f"M⁻¹ s⁻¹ for the others (see the units table). {SCI_HELP}",
                ),
                "k_b (s⁻¹)": st.column_config.TextColumn(
                    help="Backward rate constant: s⁻¹ for a reversible step (required); on a "
                    "second-order step optional, a value makes it reversible, in s⁻¹ with one "
                    "product and M⁻¹ s⁻¹ with two (units table); '?' keeps it reversible "
                    f"with k_b still to fill in. {SCI_HELP}"
                ),
                "pKa": st.column_config.NumberColumn(
                    format="%.3g",
                    help="With reacting form base/acid: the pKa of the reactant that gates "
                    "the rate. Protonation: the pKa of the acid formed; empty with form "
                    "'cycle' in a square scheme, where it follows from the square.",
                ),
                "reacting form": st.column_config.SelectboxColumn(
                    options=FORMS,
                    help="any: not pH-gated. base/acid: only that form of the reactant "
                    "reacts (needs a pKa). cycle: protonation in a square scheme, its pKa "
                    "derived from the other three constants.",
                ),
                "fast": st.column_config.CheckboxColumn(
                    help="Reversible or protonation steps only: lumped as an equilibrium "
                    "(its forms become one species split by K; k is not fitted). Valid "
                    "when K·√((k_f + k_b)·RT/nFv) ≥ 50; below that the run warns."
                ),
            },
            **ed,
        )
        ch_df = from_editor(ch_df, SCI_CHEMISTRY)
        units = units_table(ch_df)
        if len(units):
            st.dataframe(units, hide_index=True)  # width= takes "stretch" only after 1.40
        c1, c2, c3 = st.columns(3)
        uses_pH = c1.checkbox("pH-dependent", value=ph_on, key=f"{prefix}ph_on{v}")
        pH = (
            c2.number_input("pH", 0.0, 14.0, ph_value, 0.1, key=f"{prefix}ph{v}")
            if uses_pH
            else None
        )
        pH_ref = c3.number_input(
            "Reference pH of E⁰", 0.0, 14.0, ph_ref, 0.1, key=f"{prefix}phref{v}",
            disabled=not uses_pH,
        )  # fmt: skip
        st.session_state[f"{prefix}tables_held"] = {
            "v": v,
            "tables": (sp_df, et_df, ch_df),
            "pH": (uses_pH, ph_value if pH is None else pH, pH_ref),
        }
        # The solution builder runs behind the sidebar's R_u; the mixed side has none.
        ru = 0.0 if prefix else float(st.session_state.get(RU_KEY, 0.0))
        spec, problems = tables_to_spec(
            tpl.name, sp_df, et_df, ch_df, pH, pH_ref, tpl.notes, Ru_ohm=ru
        )
        # the solution builder runs at the sidebar's T; the mixed side at the mixed form's
        if not prefix:
            spec = replace(spec, T_K=float(st.session_state.get(T_KEY, 298.15)))
        # both builders' potentials are in the working reference
        spec = replace(spec, reference=dsp.model_reference())
        # the draft, complete or not, is what a switch to Text renders
        st.session_state[f"{prefix}builder_draft"] = spec
        scheme_view(diagram, spec, prefix)
        for line in describe(spec):
            st.text(line)
        # soft warnings of a pH-dependent mechanism; they never block a run
        soft = proton_warnings(et_df, pH) + spec.pH_range_warnings() + sense_notes(spec)
        if soft:
            st.warning("\n".join(f"- {w}" for w in soft))
        items = checklist(spec, et_df, ch_df)
        if ru:
            st.text(f"Cell: R_u = {ru:g} Ω (sidebar)")
        st.download_button(
            "Save mechanism (.yaml)",
            mechanism_to_yaml(spec),
            f"{_file_stem((spec.name.split() or ['custom'])[0].lower())}_mechanism.yaml",
            "application/x-yaml",
        )
        check = spec
        if empty_bulk_ok and spec.species and all(sp.c_mM == 0 for sp in spec.species):
            # validate() asks for some bulk; a mixed model may start with none
            first = replace(spec.species[0], c_mM=1.0)
            check = replace(spec, species=(first, *spec.species[1:]))
        # The missing values go in the readable checklist; the rest as validate() says them.
        # the fast steps checked in the form the Numerics group runs them in (a
        # mixed model's solution side has no choice: lumped)
        rows = "lumped" if prefix else equilibrium_choice()
        others = problems + check.problems(include_missing=False, equilibrium=rows)
        notes = checklist_notes(items)
        if notes:
            st.caption(notes)
        if others or items[MISSING]:
            st.warning(checklist_markdown(items, others))
            note_problem(checklist_lines(items, others))  # Fit data's reason
            return None
        network_notices(spec)
        st.success("Mechanism complete.")
        return spec


def network_notices(spec: MechanismSpec, box=st) -> None:
    """One warning per compiler warning of a complete mechanism's reaction network, in
    `box` (MechanismSpec.network_warnings: an illegal loop, a loop the check could not
    finish, no conservation law, a duplicate, a non-stationary bulk); they never block a
    run, and the manifest records them too. Judged on the complete values only (k_b = 0
    makes a step one-way), a few ms per rerun."""
    for w in spec.network_warnings():
        box.warning(f"**Reaction network** (a warning; the run is not stopped). {w}")


def scheme_view(box, spec: MechanismSpec, prefix: str = "") -> None:
    """The live reaction scheme of the builder, in `box`: entered constants, or (for a
    pH-dependent mechanism) what runs at its pH, with that view's text equivalent."""
    with box:
        view = scheme.ENTERED
        if spec.pH_dependent:
            # held: kept across a trip to another model kind or entry
            label = held(
                st.radio, "Scheme shows", f"{prefix}scheme_view", scheme.VIEWS[scheme.ENTERED],
                options=list(scheme.VIEWS.values()), horizontal=True,
                help="Entered parameters: E⁰ at the reference pH, intrinsic k, bulk as "
                "typed. At this pH: effective E⁰′, effective rates, the bulk of each "
                "acid/base family split at equilibrium: what the simulation runs.",
            )  # fmt: skip
            view = next(k for k, v in scheme.VIEWS.items() if v == label)
        try:
            dot = scheme.to_dot(spec, view)
        except Exception as exc:  # the diagram is an aid: it never takes the builder down
            st.caption(f"Scheme not drawn: {exc}")
            return
        st.graphviz_chart(dot)
        key = scheme.legend(spec, view)
        if key:
            st.caption(f"Scheme lines: {key}. The text below says the same.")
        if view == scheme.AT_PH:
            for line in scheme.ph_lines(spec):
                st.text(line)


def checklist_markdown(items: dict, others: list[str]) -> str:
    """The builder's warning: values still to fill in, grouped by table, then any other
    problem."""
    parts = []
    if items[MISSING]:
        parts.append("**Still to fill in**")
        for table, lines in items[MISSING].items():
            parts.append(f"- *{table}*: " + "; ".join(lines))
    if others:
        parts.append("**To fix**")
        parts += [f"- {p}" for p in others]
    return "\n".join(parts)


def checklist_lines(items: dict, others: list[str]) -> list[str]:
    """The builder's warning as plain lines for Fit data's reason: the missing values
    as one count by table (the checklist above names each), then the other problems."""
    missing = items[MISSING]
    n = sum(len(v) for v in missing.values())
    head = [f"still to fill in: {n} value{'s' * (n > 1)} ({', '.join(missing)})"] if n else []
    return head + list(others)


def checklist_notes(items: dict) -> str:
    """One caption line each for the cells that are not used and the derived values, so a
    blank cell not named as missing reads as intended."""
    out = []
    for status, title in ((UNUSED, "Not used"), (DERIVED, "Derived")):
        lines = [line for group in items[status].values() for line in group]
        if lines:
            out.append(f"{title}: " + "; ".join(lines) + ".")
    return "  \n".join(out)


def engine_from_file(text: str) -> str | None:
    """The Engine radio's value for a loaded fit.yaml's numerics.engine, or None.

    A file without the key reads as "auto", and "native" and the retired
    "softpotato" as "auto": there is one engine, so the app draws no radio and the held
    value only keeps sessions and files round-tripping. A mechanism-only
    file (no `fit` and no `numerics` key) names no engine: None, and the choice stays as it
    was.
    """
    data = load_yaml(text) or {}  # bounded, duplicate keys refused
    if "fit" not in data and "numerics" not in data:
        return None
    numerics = data.get("numerics") or {}
    if not isinstance(numerics, dict):  # e.g. `numerics: native`
        raise ValueError("numerics must map rtol, mesh_refine and engine to values")
    engine_name = numerics.get("engine", "auto")
    engine_name = RETIRED_ENGINES.get(engine_name, engine_name)  # 1.x "softpotato"
    choice = Numerics(engine=engine_name)
    choice.validate()  # an unknown engine is the loader's error message, not a silent default
    return OLD_ENGINES.get(choice.engine, choice.engine)


def equilibrium_from_file(text: str) -> str | None:
    """The form of the fast steps a loaded fit.yaml names (numerics.equilibrium; absent:
    lumped), or None for a mechanism-only file, as engine_from_file."""
    data = load_yaml(text) or {}  # bounded, duplicate keys refused
    if "fit" not in data and "numerics" not in data:
        return None
    numerics = data.get("numerics") or {}
    if not isinstance(numerics, dict):
        raise ValueError("numerics must map rtol, mesh_refine and engine to values")
    choice = Numerics(equilibrium=numerics.get("equilibrium", "lumped"))
    choice.validate()
    return choice.equilibrium


def surface_form(sb) -> SurfaceModel:
    """Sidebar form of a SurfaceModel: only the fields its regime's param_keys() name.

    The structure (regime, number of couples, kinetics) is chosen first; a model of
    that structure is built with neutral placeholder values and its param_keys() decide
    which numbers are asked for. Langmuir layers hide σ and the interaction
    coefficients (both are fixed at 0 there). The result is not validated here: main()
    shows validate()'s message, so an unsupported combination is explained, not hidden.
    """
    regime = SURFACE_REGIMES[
        held(sb.selectbox, "Regime", "s_regime", next(iter(SURFACE_REGIMES)),
             options=list(SURFACE_REGIMES))
    ]  # fmt: skip
    n_couples = 1
    if regime not in ("frumkin", "square"):
        n_couples = int(
            held(
                sb.number_input, "Couples in the chain", "s_ncouples", 1,
                min_value=1, max_value=3,
                help="2 for Med ⇌ Med•+ ⇌ Med²⁺: couple j oxidises S(j-1) to Sj.",
            )
        )  # fmt: skip
    kinetics = held(
        sb.radio, "Electron transfer", "s_kinetics", next(iter(SURFACE_KINETICS)),
        options=list(SURFACE_KINETICS),
        format_func=SURFACE_KINETICS.get,
        help="Every couple shares the choice. Marcus–Hush–Chidsey (Weber & Creager 1994): "
        "one-electron couples on a Langmuir layer, with or without E⁰′ dispersion; k_s is "
        "the rate at E⁰′ and the rate levels off beyond an overpotential of ~λ. In a finite "
        "film the rate acts at the electrode/film boundary (Andrieux & Savéant 1980) and k_s "
        "= k⁰/d, with d the film thickness: κ = k_s·τ compares it with transport through "
        "the film.",
    )  # fmt: skip
    # Placeholders that only fix the regime of the structural model; every one of them
    # is shown as an editable field below (E0′ spaced 0.25 V so a chain gives separate
    # waves, ks = 10 s⁻¹ quasi-reversible at 0.1 V/s, Γ = 1e-10 mol/cm² about a monolayer,
    # λ = 1 eV a round mid-range reorganisation energy, not a literature value).
    ks = math.inf if kinetics == "nernst" else 10.0
    lam = 1.0 if kinetics == "marcus" else None
    couples = tuple(
        SurfaceCouple(E0=0.1 + 0.25 * j, ks_s=ks, lambda_eV=lam) for j in range(n_couples)
    )
    base = law_placeholders(
        SurfaceModel(couples=couples, tau_film_s=1.0 if regime == "film" else None), regime
    )
    keys = base.param_keys()
    if regime == "layer":
        hidden = ("sigma_E0", "beta", "gamma", "lambda", "mu")
        keys = [k for k in keys if k.partition(".")[2] not in hidden]
    keys = [k for k in keys if k != "S.tau_ratio"]  # the film's D(θ) has no field yet

    def draw(name: str, key: str, value: float, fmt: str) -> float:
        if regime == "film" and key.endswith(".ks"):  # the film's k_s is k⁰/d
            name = name.replace("k_s (s⁻¹)", "k_s = k⁰/d (s⁻¹)")
        return held(sb.number_input, name, f"s_{key}", value, format=fmt)

    model = surface_law_fields(draw, base, keys)
    if regime == "film" and kinetics != "nernst":
        kappas = ", ".join(f"{c.ks_s * model.tau_film_s:.3g}" for c in model.couples)
        sb.caption(
            f"κ = k_s·τ = {kappas}: well above the film's w = nfvτ (and √w) the boundary is "
            "in equilibrium, as in the Nernstian film; Simulate and Fit data give w, κ and "
            "Λ_f per sweep."
        )
    # the caption sits under the coefficients but needs T and R_u, drawn below
    caption = sb.empty() if regime == "frumkin" else None
    T = held(sb.number_input, "T (K)", "s_T", 298.15, min_value=200.0, max_value=400.0,
             help=T_HELP)  # fmt: skip
    model = replace(model, T_K=float(T))
    ru = held(
        sb.number_input, SURFACE_LABELS["Ru_ohm"], "s_Ru", 0.0, min_value=0.0, format=FMT_G,
        help="Measured (EIS, positive feedback); 0 = none. Simulate charges a double "
        "layer only when the Electrode group's Capacitance adds one; Fit data couples "
        "each file's C_dl through R_u (Roullier & Laviron 1983) and offers R_u itself as "
        "a fit parameter, strongly correlated with a slow k_s (and, in a film, with τ).",
    )  # fmt: skip
    model = replace(model, Ru_ohm=float(ru))
    if caption is not None:
        caption.caption(frumkin_caption(model))
    if regime == "square":
        pH = held(sb.number_input, SQUARE_PH_LABEL, "s_pH", 7.0, **SQUARE_PH_FIELD)
        model = model.at_pH(pH)
        text = square_caption(model)
        if text:
            sb.caption(text)
        square_warnings(sb, model)
    return model


# The square's surface pH field, the sidebar's and the mixed form's.
SQUARE_PH_LABEL = "pH (at the surface)"
SQUARE_PH_FIELD = dict(
    min_value=-2.0, max_value=16.0, step=0.1,
    help="An input, not fitted. In Fit data each file takes the pH in its name "
    "(e.g. 'pH7.4'), editable in the file table.",
)  # fmt: skip


# Placeholders that only fix a law's structure, each shown as an editable field (the
# surface sidebar's and the mixed form's): λ·θ_T = 0.5 a moderate attraction, σ =
# 30 mV a typical SAM dispersion; for the square, pKa 5 and 9 bracket a neutral pH (the
# -59 mV/pH region shows) and k_H = 1e10 M⁻¹ s⁻¹ is about diffusion-controlled protonation.
# None are literature values.
LAW_LAM, LAW_SIGMA_V, LAW_SQUARE_KS, LAW_SQUARE_KH = 0.5, 0.03, 10.0, 1e10


def law_placeholders(model: SurfaceModel, regime: str) -> SurfaceModel:
    """`model` with the placeholder coefficients of `regime` ('frumkin', 'dispersion',
    'square'; any other unchanged). The square is kinetic when couple 1 is."""
    if regime == "frumkin":
        return replace(model, lam=LAW_LAM)
    if regime == "dispersion":
        return replace(model, sigma_E0_V=LAW_SIGMA_V)
    if regime == "square":
        kinetic = not model.couples[0].reversible
        ks, kh = (LAW_SQUARE_KS, LAW_SQUARE_KH) if kinetic else (math.inf, math.inf)
        return replace(model, square=SurfaceSquare(ks_s=ks, kH_ox=kh, kH_red=kh))
    return model


def law_format(key: str) -> str:
    """Number format of a surface key's field: decades in scientific notation."""
    attr = key.partition(".")[2]
    if attr in ("Gamma", "ks", "tau_film", "kH_ox", "kH_red"):  # span decades
        return FMT_SCI
    return FMT_E if attr == "E0" else "%.3g"


def surface_law_fields(draw, model: SurfaceModel, keys) -> SurfaceModel:
    """`model` with each of `keys` set from a number field: draw(label, key, value, format)
    draws it (held() in the sidebar, a versioned widget in the mixed form) and returns the
    value. One set of labels and formats for both forms."""
    for key in keys:
        value = draw(label(key, surface_model=True), key, float(model.get(key)), law_format(key))
        model = model.with_value(key, value)
    return model


def square_warnings(container, model: SurfaceModel) -> None:
    """The square's chemical-sense warnings (sense.notes) as one warning box in
    `container` (the sidebar or the mixed form); nothing when there are none. They never
    block a run."""
    soft = sense_notes(model)
    if soft:
        container.warning("\n".join(f"- {w}" for w in soft))


def square_caption(model: SurfaceModel) -> str | None:
    """E⁰′ of HOx/HRed and the apparent E_r of a square at its pH; None if validate()
    refuses the model (its message is shown elsewhere)."""
    try:
        model.validate()
    except ValueError:
        return None
    return (
        f"E⁰′(HOx/HRed) = {surface.square_E0_H(model):.3f} V, fixed by the cycle "
        f"(Laviron 1980 eq. 30). Apparent E_r at this pH = "
        f"{surface.square_apparent_E0(model):.3f} V (eq. 41)."
    )


def frumkin_caption(model: SurfaceModel) -> str:
    """Caption under the Frumkin fields: νGθ_T, its limits and, past 2, the phase regime.

    Past νGθ_T = 2 a kinetic couple runs as a mean-field phase transition; the
    caption gives its slow-scan hysteresis W₀ (scan-rate independent) when the model is
    one validate() accepts, and the limits otherwise.
    """
    g = model.g
    text = (
        f"νGθ_T = λ − γ − μ + β = {g:.3g} (> 0 attraction, < 0 repulsion; 2 is the "
        f"critical point). Up to {surface.G_LIMIT} with a Nernstian couple; past 2 with "
        f"finite k_s, up to {surface.G_PHASE_MAX:g}: a phase transition (mean field)."
    )
    if g > 2:
        try:
            model.validate()
        except ValueError:
            return text  # main() shows validate()'s message
        w0 = surface.phase_hysteresis_V(model) * 1e3
        e_lo, e_hi = surface.phase_spinodals_V(model)
        # behind R_u W₀ is still the layer's own, at E_eff: the iR drop adds to it
        ohmic = " Behind R_u the peaks separate further by the iR drop." if model.Ru_ohm else ""
        return (
            f"νGθ_T = λ − γ − μ + β = {g:.3g}: phase transition (mean field). Slow-scan "
            f"hysteresis {w0:.0f} mV, the spinodals at {e_lo:.3f} and {e_hi:.3f} V; each "
            "jump lags its spinodal more as v/k_s grows. The current is averaged over each "
            f"output interval.{ohmic}"
        )
    return text + " Reversible data identify only νGθ_T and sθ_T."


DISC, OTHER_SHAPE = "Disc (radius)", "Other shape (area)"


def planar_electrode(sb, prefix: str = "") -> Electrode:
    """Planar electrode from its disc radius (default) or, for other shapes, its area."""
    shape = held(sb.radio, "Shape", f"{prefix}shape", DISC, options=[DISC, OTHER_SHAPE],
                 horizontal=True,
                 help="A disc is given by its radius and the area is πr². For a "
                 "band, square or printed pad, type the geometric area.")  # fmt: skip
    if shape == DISC:
        # 1.5 mm: the 3 mm diameter glassy carbon or screen-printed disc.
        radius = held(sb.number_input, "Radius (mm)", f"{prefix}disc_radius", 1.5,
                      min_value=1e-4, format=FMT_G)  # fmt: skip
        electrode = Electrode.disc(radius)
        sb.caption(f"Area πr² = {electrode.area_mm2:.4g} mm²")
        return electrode
    area = held(sb.number_input, "Area (mm²)", f"{prefix}area", 7.07, min_value=1e-6,
                format=FMT_G)  # fmt: skip
    return Electrode(geometry="planar", area_mm2=area)


def second_vertex(sb, technique: str, E_start: float, E_vertex: float, prefix: str = ""):
    """Optional second CV vertex: E_start → E_vertex → E_vertex2 → E_start."""
    if technique != "CV":
        return None
    if not held(sb.checkbox, "Second vertex (three segments)", f"{prefix}three_seg", False,
                help="For a scan that starts between its two vertices, as PSTrace "
                "and NOVA run them: E_start → E_vertex → E_vertex2 → E_start."):  # fmt: skip
        return None
    # Default: as far past E_start as E_vertex is on the other side.
    return held(sb.number_input, "E_vertex2 (V)", f"{prefix}Evert2",
                round(2 * E_start - E_vertex, 3), step=0.05, format=FMT_E)  # fmt: skip


def sweep_form(box, prefix: str) -> Waveform:
    """CV, LSV, a staircase CV/LSV, a potential step (CA) or chronocoulometry
    of a surface or mixed model, in `box`."""
    label = held(box.selectbox, "Technique", f"{prefix}technique", "CV",
                 options=LAYER_TECHNIQUES, help=LAYER_TECHNIQUE_HELP)  # fmt: skip
    if label in ("CA", CHRONOCOULOMETRY):
        return layer_step_form(box, label, prefix)
    if label in PULSE_LABELS:  # around the default couples, as the sweep's window
        return pulse_form(box, label, prefix, -0.2, 0.9)
    technique = STAIRCASE_LABELS.get(label, label)
    c1, c2 = box.columns(2)
    # Defaults open the window around the default couples (E0′ = 0.1, 0.35, 0.6 V).
    E_start = held(c1.number_input, "E_start (V)", f"{prefix}Estart", -0.2, step=0.05,
                   format=FMT_E)  # fmt: skip
    E_vertex = held(c2.number_input, "E_vertex / E_end (V)", f"{prefix}Evert", 0.9,
                    step=0.05, format=FMT_E)  # fmt: skip
    scan_rate = held(c1.number_input, "Scan rate (V/s)", f"{prefix}rate", 0.1,
                     min_value=1e-5, format=FMT_G)  # fmt: skip
    cycles = (
        held(c2.number_input, "Cycles", f"{prefix}cycles", 1, min_value=1, max_value=10)
        if technique == "CV"
        else 1
    )
    E_vertex2 = second_vertex(box, technique, E_start, E_vertex, prefix=prefix)
    acq = (staircase_acquisition(box, label, prefix) if label in STAIRCASE_LABELS
           else Acquisition())  # fmt: skip
    return Waveform(technique=technique, E_start=E_start, E_vertex=E_vertex,
                    scan_rate_V_s=scan_rate, n_cycles=int(cycles),
                    E_vertex2=E_vertex2, acquisition=acq)  # fmt: skip


def layer_step_form(box, label: str, prefix: str) -> Waveform:
    """A potential step of a surface or mixed model: CA of currents or
    chronocoulometry, from E_rest to E_step for a duration, as a solution model's."""
    c1, c2 = box.columns(2)
    # Defaults step across the default couples (E0′ = 0.1, 0.35, 0.6 V), as the sweep's
    # window: every couple is oxidised at E_step. 1 s relaxes a layer with k_s ≳ 10 s⁻¹.
    E_rest = held(c1.number_input, "E_rest (V)", f"{prefix}Erest", -0.2, step=0.05,
                  format=FMT_E, help=LAYER_E_REST_HELP)  # fmt: skip
    E_step = held(c2.number_input, "E_step (V)", f"{prefix}Estep", 0.9, step=0.05,
                  format=FMT_E)  # fmt: skip
    duration = held(box.number_input, "Duration (s)", f"{prefix}duration", 1.0,
                    min_value=1e-4, format=FMT_G)  # fmt: skip
    observation = "charge" if label == CHRONOCOULOMETRY else "current"
    return Waveform(technique="CA", E_start=E_rest, E_step=E_step, duration_s=duration,
                    observation=observation)  # fmt: skip


GEOMETRIES = ("planar", "sphere", "hemisphere", "cylinder")


def electrode_form(box, prefix: str, planar_prefix: str = "") -> Electrode:
    """Electrode of any geometry: planar (planar_electrode, keys `planar_prefix`), or a
    sphere, hemisphere or cylinder from its radius (and length). The solution models'
    form (prefix "sol_") and the mixed models' ("m_", planar "m_")."""
    geometry = held(box.selectbox, "Geometry", f"{prefix}geometry", "planar",
                    options=list(GEOMETRIES))  # fmt: skip
    if geometry == "planar":
        return planar_electrode(box, prefix=planar_prefix)
    # 5 µm: a microelectrode radius, where radial diffusion shows at ordinary scan rates
    radius = held(box.number_input, "Radius (µm)", f"{prefix}radius_um", 5.0, min_value=1e-3,
                  format=FMT_G)  # fmt: skip
    length = 1.0
    if geometry == "cylinder":
        length = held(box.number_input, "Length (mm)", f"{prefix}length_mm", 1.0,
                      min_value=1e-3, format=FMT_G)  # fmt: skip
    return Electrode(geometry=geometry, radius_um=radius, length_mm=length)


def electrode_widgets(electrode: Electrode, prefix: str, planar_prefix: str = "") -> dict:
    """{widget key: value} that electrode_form(…, prefix, planar_prefix) draws `electrode`
    from (a loaded session or fit.yaml)."""
    out: dict = {f"{prefix}geometry": electrode.geometry}
    if electrode.geometry != "planar":
        out[f"{prefix}radius_um"] = float(electrode.radius_um)
        out[f"{prefix}length_mm"] = float(electrode.length_mm)
    elif electrode.disc_radius_mm is not None:
        out[f"{planar_prefix}shape"] = DISC
        out[f"{planar_prefix}disc_radius"] = float(electrode.disc_radius_mm)
    else:
        out[f"{planar_prefix}shape"] = OTHER_SHAPE
        out[f"{planar_prefix}area"] = float(electrode.area_mm2)
    return out


# ------------------------------------------------------------------ Simulate's capacitance
# The Electrode group's capacitance, Simulate only (a fit fits its own in step 3): none,
# an ideal C_dl in µF, or a CPE (Q in µF s^(α−1), α).
# Held like the sidebar's values, so a session saves and restores them. The Q and α keys
# keep the older expander's names, so its sessions restore them unchanged; its checkbox
# (SIM_CPE_ON) becomes the kind through migrate_cpe_on.
SIM_CAP_KIND, SIM_CDL = "sim_cap_kind", "sim_cdl_uF"
SIM_CPE_Q, SIM_CPE_ALPHA = "sim_cpe_Q", "sim_cpe_alpha"
SIM_CPE_ON = "sim_cpe_on"  # the older expander's checkbox (migrate_cpe_on)
CAP_NONE, CAP_CDL, CAP_CPE = "none", "cdl", "cpe"
SIM_CAP_LABELS = {CAP_NONE: "None", CAP_CDL: "C_dl", CAP_CPE: "CPE"}
SIM_CAP_KEYS = (SIM_CAP_KIND, SIM_CDL, SIM_CPE_Q, SIM_CPE_ALPHA)
# Starting values, not data. 1 µF: ~20 µF cm⁻² on the default 3 mm disc (0.07 cm²). Q
# 10 µF s^(α−1): a printed carbon pad's order (a few mm², tens of µF cm⁻² s^(α−1)); α 0.85
# a start inside the fit's 0.5–1 range, near the ideal capacitor (α = 1) but not at it.
SIM_CDL_START, SIM_CPE_Q_START, SIM_CPE_ALPHA_START = 1.0, 10.0, 0.85
# No technique's own name in it beyond the ramps: tests read the page's captions for the
# chosen technique's (test_staircase_app reads "chronocoulometry" as that run's caption).
SIM_CAP_RAMP_ONLY = (
    "Simulate adds a capacitance to a CV or LSV ramp only: a staircase, a potential step "
    "or a pulse technique runs without one here."
)


class SimCapacitance(NamedTuple):
    """Simulate's capacitance: (Q in F s^(α−1), α) and its kind, CAP_CDL (α = 1, Q = C_dl
    in F) or CAP_CPE. `pair` is what the library and add_cpe take: a C_dl is the CPE at
    α = 1, which engine.run and surface.simulate turn into Cdl_F = Q (the ideal capacitor,
    on the Kirchhoff row behind R_u), so the two choices give the same current by
    construction."""

    Q: float
    alpha: float
    kind: str

    @property
    def pair(self) -> tuple[float, float]:
        """(Q in F s^(α−1), α), as engine.run's and surface.simulate's `cpe`."""
        return float(self.Q), float(self.alpha)

    @property
    def ideal(self) -> bool:
        """An ideal capacitor C > 0 (a C_dl, or a CPE at α = 1): behind R_u the Kirchhoff
        row is differential, not the C_dl = 0 root."""
        return self.alpha == 1.0 and self.Q > 0


def ramp_capacitance(wave: Waveform | None) -> bool:
    """True when Simulate takes a capacitance: a CV or LSV ramp (the app adds ψ_α of a
    ramp, background.cpe_current)."""
    return wave is not None and wave.technique in ("CV", "LSV") and wave.is_ramp


def migrate_cpe_on(values: dict) -> dict:
    """`values` (held widget values or a session's) with the older checkbox SIM_CPE_ON
    turned into SIM_CAP_KIND: on → CPE (its Q and α are kept under their own keys), off →
    none. A kind already there wins; a non-boolean older value counts as off."""
    if SIM_CPE_ON not in values:
        return values
    out = {k: v for k, v in values.items() if k != SIM_CPE_ON}
    out.setdefault(SIM_CAP_KIND, CAP_CPE if values[SIM_CPE_ON] is True else CAP_NONE)
    return out


def capacitance_form(box, wave: Waveform) -> None:
    """Simulate's capacitance in the Electrode group `box`: none, C_dl (µF) or CPE (Q, α).
    Drawn after the technique (it reads `wave`), disabled with the reason when the technique
    has no ramp; the values stay held meanwhile."""
    store = st.session_state.setdefault(HELD, {})
    if SIM_CPE_ON in store:  # a live session still holding the older checkbox
        store.update(migrate_cpe_on(store))
        store.pop(SIM_CPE_ON, None)
    st.session_state.pop(SIM_CPE_ON, None)
    ramp = ramp_capacitance(wave)
    kind = held(
        box.radio, "Capacitance (Simulate)", SIM_CAP_KIND, CAP_NONE,
        options=list(SIM_CAP_LABELS), format_func=SIM_CAP_LABELS.get, horizontal=True,
        disabled=not ramp,
        help="Simulate only; a fit fits its own (Fit data, step 3). C_dl: an ideal "
        "double-layer capacitor, i = C_dl·dE/dt charged from rest. CPE: a constant phase "
        "element, i = Q·ψ_α(t) (background.cpe_current); α = 1 is the C_dl Q. Behind R_u "
        "both drop across it: a C_dl on the Kirchhoff row, a CPE as its R–C ladder "
        "(slower). The sanity checks read the Faradaic current alone.",
    )  # fmt: skip
    if not ramp:
        box.caption(SIM_CAP_RAMP_ONLY)
        return
    if kind == CAP_CDL:
        held(box.number_input, "C_dl (µF)", SIM_CDL, SIM_CDL_START, min_value=0.0,
             format=FMT_G)  # fmt: skip
    elif kind == CAP_CPE:
        c1, c2 = box.columns(2)
        lo, hi = bgm.ALPHA_BOUNDS
        held(c1.number_input, "Q (µF s^(α−1))", SIM_CPE_Q, SIM_CPE_Q_START, min_value=0.0,
             format=FMT_G)  # fmt: skip
        held(c2.number_input, "α", SIM_CPE_ALPHA, SIM_CPE_ALPHA_START, min_value=lo,
             max_value=hi, step=0.01, format="%.3f")  # fmt: skip


def simulate_capacitance(wave: Waveform | None) -> SimCapacitance | None:
    """Simulate's capacitance from the Electrode group's values (capacitance_form), in F;
    None when none is chosen or the technique has no ramp. Read from session state, so the
    Numerics group's engine caption (drawn before it on a rerun) sees it too."""
    if not ramp_capacitance(wave):
        return None
    store = migrate_cpe_on(st.session_state.get(HELD, {}))
    get = lambda k, d: st.session_state.get(k, store.get(k, d))  # noqa: E731
    kind = get(SIM_CAP_KIND, CAP_NONE)
    if kind == CAP_CDL:
        return SimCapacitance(float(get(SIM_CDL, SIM_CDL_START)) * 1e-6, 1.0, CAP_CDL)
    if kind == CAP_CPE:
        q = float(get(SIM_CPE_Q, SIM_CPE_Q_START)) * 1e-6
        return SimCapacitance(q, float(get(SIM_CPE_ALPHA, SIM_CPE_ALPHA_START)), CAP_CPE)
    return None


# The electrode of a fit.yaml loaded in the mixed form (mixed_form._load_upload):
# the sidebar is drawn before the form, so the form leaves it here and reruns, and
# mixed_sidebar puts it into its widgets before drawing them.
MIXED_ELECTRODE_PENDING = "mixed_electrode_pending"


def mixed_sidebar(sb) -> tuple[Electrode, Waveform, object]:
    """Electrode and technique of a mixed model: any geometry; CV, LSV, a staircase, CA or
    chronocoulometry (mixed.simulate's scope).

    Returns the Numerics group too, like sidebar().
    """
    sb.caption("The layer, the solution mechanism and the exchanges are set above the tabs.")
    pending = st.session_state.pop(MIXED_ELECTRODE_PENDING, None)
    if pending is not None:
        store = st.session_state.setdefault(HELD, {})
        for key, value in electrode_widgets(pending, "m_", "m_").items():
            st.session_state[key] = store[key] = value
    ebox = sb.expander("Electrode", expanded=True)
    electrode = electrode_form(ebox, "m_", "m_")
    wave = sweep_form(sb.expander("Technique", expanded=True), prefix="m_")
    capacitance_form(ebox, wave)  # after the technique, which it reads
    box = sb.expander("Numerics")
    numerics_form(box, native=True)
    return electrode, wave, box


def numerics_form(box, native: bool = False) -> None:
    """The accuracy preset (read back by current_numerics), in the Numerics group `box`."""
    # A solution model's engine is named by engine_form, drawn later: read here, the
    # widget's state could still name an engine the run does not use.
    solver = " (echem-lab's native solver)" if native else ""
    preset = held(
        box.radio, "Accuracy", "numerics_preset", "Normal", options=list(NUMERICS_PRESETS),
        horizontal=True,
        help="Normal: integrator rtol 1e-8, validated against Nicholson's and "
        "Laviron's tables. Fast: rtol 1e-6, which can break the "
        "reverse wave on wide windows (quick look only). Strict: rtol 1e-10 and a "
        "mesh twice as fine, about 2-4× slower. Check convergence in Simulate tells "
        "whether the choice matters for your inputs.",
    )  # fmt: skip
    p = NUMERICS_PRESETS[preset]
    box.caption(f"rtol {p.rtol:g}, mesh ×{p.mesh_refine:g}{solver}")


# Session-state key of the engine choice. There is one engine,
# echem-lab's native core, and no Engine radio: the Soft Potato cross-check left with Soft
# Potato's runtime dependency (the app imports nothing from it). The key stays, holding
# "auto", so sessions and fit.yaml files of every version round-trip; OLD_ENGINES: values
# saved before (1.x's "native", 2.0-dev's "softpotato") and what they read as.
ENGINE_KEY = "solver_engine"
ENGINE_LABELS = {"auto": "Automatic"}
OLD_ENGINES = {"native": "auto", **RETIRED_ENGINES}
# What the summary line and the captions call the engine that runs
RAN_LABELS = {"native": "echem-lab native"}
# Session-state key of the fast-equilibria radio (Numerics.equilibrium), and its labels
EQUILIBRIUM_KEY = "solver_equilibrium"
EQUILIBRIUM_LABELS = {"lumped": "Lumped", "algebraic": "Algebraic rows"}


def equilibrium_choice() -> str:
    """The fast-equilibria choice (Numerics.equilibrium) of a solution model: the radio's
    value, else the one held from the last time it was drawn, else lumped. Read by the
    builder before engine_form draws the radio, so a change shows on the rerun it makes."""
    store = st.session_state.get(HELD, {})
    value = st.session_state.get(EQUILIBRIUM_KEY, store.get(EQUILIBRIUM_KEY, "lumped"))
    return value if value in EQUILIBRIUM_LABELS else "lumped"


def engine_choice() -> str:
    """The held engine choice, "auto" (the only one); a value saved before
    (OLD_ENGINES: 1.x's "native", 2.0-dev's "softpotato") reads as "auto"."""
    value = st.session_state.get(ENGINE_KEY, "auto")
    value = OLD_ENGINES.get(value, value)
    return value if value in ENGINE_LABELS else "auto"


# Which runs read the cell group: its law or R_p reaches Simulate and fits (series
# runs without it: series_tab). A refused cell group runs nothing there.
CELL_SCOPE = "Simulate and fits"
CELL_REFUSED = "the cell group refuses its values"  # cell_refused's "what": none run


def _cell_now(model):
    """The cell group's record from its widget values (cell_panel.cell_controls draws it
    after engine_form, so its CELL_NOW is still last rerun's): None when empty, False when
    refused (cell_panel.check beside `model`'s R_u, or a mixing law, which a solution model
    has no block content for: solution.simulate refuses it), and then nothing runs."""
    from app_parts import cell_panel as cp  # imported here: cell_panel imports this module

    store = st.session_state.get(HELD, {})
    cell = cp.build({k: st.session_state.get(k, store.get(k, cp.STARTS[k])) for k in cp.KEYS})
    if not cell.active:
        return None
    ru = float(getattr(model, "Ru_ohm", 0.0) or 0.0)
    return False if cp.check(cell, ru) or cell.law == "mixing" else cell


def cell_refused(model, wave: Waveform | None = None) -> tuple[str, str] | None:
    """(CELL_REFUSED, CELL_SCOPE) when the cell group refuses its values, so Simulate and
    fits do not run; None otherwise, and for a programme."""
    if model is None or wave is None or not wave.is_ramp:
        return None
    return (CELL_REFUSED, CELL_SCOPE) if _cell_now(model) is False else None


def engine_ran(model, wave: Waveform | None = None) -> str:
    """The engine a solution model's runs use: "native", the only one (resolved
    by engine.resolve_engine via current_numerics). model None (an incomplete builder):
    "auto" resolves native too."""
    if wave is not None and not wave.is_ramp:
        return "native"
    return current_numerics(model).engine


def engine_form(box, model, electrode: Electrode, wave: Waveform) -> None:
    """Engine caption and fast-equilibria choice of a solution model.

    There is one engine, echem-lab's native solver, for every model: a caption
    says so (or that Simulate and fits do not run, when the cell group refuses its values),
    and no Engine radio is drawn. model may be None (an incomplete builder). Drawn in the
    Numerics group `box` that sidebar() returns.
    """
    refusal = engine.native_refusal(model, electrode, wave)
    store = st.session_state.setdefault(HELD, {})
    # no radio draws the key: set it here, "auto" (the only choice), so that
    # sessions, the session saver and a restored or held value of an earlier version
    # (OLD_ENGINES: "native", "softpotato") all read it, as when the radio drew it
    st.session_state[ENGINE_KEY] = store[ENGINE_KEY] = engine_choice()
    ran = engine_ran(model, wave)
    if cell_refused(model, wave):
        box.caption(f"{CELL_SCOPE} do not run: {CELL_REFUSED} (its message says why); "
                    f"series run on {RAN_LABELS[ran]}.")  # fmt: skip
    else:
        box.caption(f"Runs on {RAN_LABELS[ran]}.")
    fast = any(getattr(c, "fast", False) for c in getattr(model, "chemistry", ()))
    if refusal and equilibrium_choice() == "algebraic":
        # the rows run on the native core only: back to lumped, and the page drawn again,
        # since the builder above already checked the mechanism as rows
        st.session_state[EQUILIBRIUM_KEY] = "lumped"
        st.session_state.setdefault(HELD, {})[EQUILIBRIUM_KEY] = "lumped"
        st.rerun()
    rows = held(
        box.radio, "Fast equilibria", EQUILIBRIUM_KEY, "lumped",
        options=list(EQUILIBRIUM_LABELS), format_func=EQUILIBRIUM_LABELS.get,
        horizontal=True, disabled=bool(refusal),
        help="How the steps marked fast run. Lumped (default): their forms merge into one "
        "species split by K. Algebraic rows: every form keeps its own state, held at "
        "equilibrium by an algebraic row at every node, on echem-lab's native solver; "
        "it runs what lumping refuses (Marcus on a lumped "
        "form, parallel transfers with unequal α, a slow step between two forms), at "
        "about 1.7× the cost. Without a step marked fast the choice changes nothing. "
        "Fits, convergence checks, manifests and fit.yaml (numerics.equilibrium) follow it.",
    )  # fmt: skip
    del rows, fast  # one engine: nothing more to say


# Largest size of the sidebar's mini scheme, inches (Graphviz `size`: it only shrinks): about
# the sidebar's width, and short enough to leave the quick form in view below it.
MINI_SIZE = "3.0,2.8"


def mini(dot: str) -> str:
    """`dot` (scheme.to_dot) capped at MINI_SIZE, for the sidebar."""
    return dot.replace("graph [", f'graph [size="{MINI_SIZE}", ', 1)


def quick_preview(box, chem: Chemistry) -> None:
    """The mini scheme of a quick-form entry, in `box`: the MechanismSpec the engine runs
    (from_chemistry), so EC and EC' point the way the bulk species sets."""
    try:
        dot = mini(scheme.to_dot(from_chemistry(chem)))
    except Exception as exc:  # an aid: never takes the form down
        box.caption(f"Scheme not drawn: {exc}")
        return
    box.graphviz_chart(dot)


def solution_chemistry(box) -> Chemistry | None:
    """The Chemistry group of a solution model: one selector for every mechanism, with
    a one-line description each; the quick form and its mini scheme for E, EC and EC'. None
    for a builder entry (a template or Custom): the builder above the tabs holds it."""
    if ENTRY_PENDING in st.session_state:  # a file loaded in the builder: Custom from here on
        st.session_state[ENTRY_KEY] = st.session_state.pop(ENTRY_PENDING)
    mechanism = held(
        box.selectbox, "Mechanism", ENTRY_KEY, "E", options=list(MECHANISMS),
        help="E, EC and EC′: one couple, set here. The others open the mechanism builder "
        "above the tabs on their template (illustrative values, or a literature case's for "
        "dopamine: replace them with yours), which draws the scheme and says what is still "
        "missing. Choosing a template entry again keeps your values; another one starts "
        "from its own template.",
    )  # fmt: skip
    box.caption(ENTRY_TEXT[mechanism])
    if mechanism not in QUICK:
        box.caption(
            "Species, steps and pH are set in the mechanism builder above the tabs, which "
            "draws the scheme."
        )
        return None
    preview = box.container()  # the mini scheme, drawn once the form is read
    kinetics = held(
        box.radio, "Electron transfer", "sol_kinetics", "nernst",
        options=["nernst", "butler_volmer", "marcus"],
        horizontal=True,
        format_func=SOLUTION_KINETICS.get,
        help="Marcus–Hush–Chidsey: symmetric, one electron (n = 1), with the "
        "reorganisation energy λ; at large λ it tends to Butler–Volmer with α = ½.",
    )  # fmt: skip
    c1, c2 = box.columns(2)
    E0 = held(c1.number_input, "E⁰′ (V)", "sol_E0", 0.0, step=0.01, format=FMT_E)
    n = held(c2.number_input, "n", "sol_n", 1, min_value=1, max_value=4)
    # D and k⁰ span decades: one to a row, so the field shows every digit
    D_ox = held(box.number_input, "D_Ox (cm²/s)", "sol_Dox", 7.0e-6, format=FMT_SCI)
    D_red = held(box.number_input, "D_Red (cm²/s)", "sol_Dred", 7.0e-6, format=FMT_SCI)
    c1, c2 = box.columns(2)
    c_ox = held(c1.number_input, "c_Ox (mM)", "sol_cox", 1.0, min_value=0.0, format=FMT_G)
    c_red = held(c2.number_input, "c_Red (mM)", "sol_cred", 0.0, min_value=0.0, format=FMT_G)
    # A field this kinetics or mechanism hides keeps the value typed or loaded before (held),
    # and so does the model: the saved file holds it, so a file with its own unused
    # values reloads with no difference reported. The defaults are the fields' own.
    store = st.session_state.get(HELD, {})
    k0, alpha, lam = (store.get(k, d) for k, d in (("sol_k0", 1.0e-2), ("sol_alpha", 0.5),
                                                   ("sol_lambda", 1.0)))  # fmt: skip
    if kinetics != "nernst":
        k0 = held(box.number_input, "k⁰ (cm/s)", "sol_k0", 1.0e-2, format=FMT_SCI)
    if kinetics == "butler_volmer":
        alpha = held(box.number_input, "α", "sol_alpha", 0.5, min_value=0.05, max_value=0.95)
    if kinetics == "marcus":
        lam = held(box.number_input, "λ (eV)", "sol_lambda", 1.0, min_value=0.01,
                   max_value=100.0, format="%.3g")  # fmt: skip
        box.caption(
            "For couples in solution, Butler–Volmer with α ≠ ½ often fits as well or "
            "better: symmetric Marcus fixes α = ½ at E⁰′, and λ is weakly determined by "
            "CVs at one temperature (Henstridge et al., Electrochim. Acta 2012; "
            "Laborda et al., Chem. Soc. Rev. 2013)."
        )
    k_chem = store.get("sol_kchem", 1.0)
    if mechanism != "E":
        k_chem = held(
            box.number_input, "k_chem (s⁻¹)", "sol_kchem", 1.0, min_value=0.0, format=FMT_G,
            help="EC: decay of the electrogenerated species. "
            "EC': pseudo-first-order regeneration, k·c_Z*.",
        )  # fmt: skip
    chem = Chemistry(
        E0=E0,
        n=int(n),
        D_ox_cm2_s=D_ox,
        D_red_cm2_s=D_red,
        c_ox_mM=c_ox,
        c_red_mM=c_red,
        kinetics=kinetics,
        k0_cm_s=k0,
        alpha=alpha,
        lambda_eV=lam,
        mechanism=mechanism,
        k_chem_s=k_chem,
    )
    quick_preview(preview, chem)
    try:  # the quick form's mechanism, as its manifest records it
        chem.validate()
    except ValueError:  # said where the model is refused
        return chem
    network_notices(from_chemistry(chem), box)
    return chem


# CA's start potential (Waveform.E_start). Behind R_u the cell starts at rest at it:
# every electron transfer at equilibrium with E_rest, so it moves the curve.
E_REST_HELP = (
    "The potential held before the step (the waveform's E_start). On the native solver "
    "behind R_u > 0 the cell starts at rest there: the bulk is put at equilibrium with "
    "E_rest, so no current flows at t = 0 and the step's current depends on it. Without "
    "R_u the bulk is the one typed and E_rest does not change the Faradaic current."
)


# Technique labels of a solution model: views of the structured
# fields, not stored values. A staircase is a CV/LSV with a staircase acquisition block,
# chronocoulometry a CA observed as charge. Surface and mixed models: CV, LSV, the staircases,
# CA and chronocoulometry (surface.simulate / mixed.simulate, which refuse by name what
# they cannot run).
STAIRCASE_LABELS = {"Staircase CV": "CV", "Staircase LSV": "LSV"}
CHRONOCOULOMETRY = "Chronocoulometry"
# The pulse family: labels of params.Pulse's techniques; cyclic SWV is an SWV with
# `cyclic` set (CSWV), not a technique of its own.
PULSE_LABELS = {"NPV": "NPV", "DPV": "DPV", "SWV": "SWV", "Cyclic SWV": "SWV"}
SOLUTION_TECHNIQUES = ["CV", "LSV", "CA", *STAIRCASE_LABELS, CHRONOCOULOMETRY, *PULSE_LABELS]
LAYER_TECHNIQUES = list(SOLUTION_TECHNIQUES)  # the same ten
LAYER_TECHNIQUE_HELP = (
    "A staircase runs on the native core with the layer as its boundary block. "
    "A CPE runs there too, except under a pulse (NPV, DPV, SWV: refused by name); "
    "so does a finite film, but for the classes refused by name (film routing off, outside "
    "its blocks' range). A Frumkin layer past "
    "g = 2 runs, "
    "flagged: its phase switch on a constant leg is not validated. A "
    "Nernstian layer without R_u is exact in closed form (sampled at a step's end it reads "
    "no current). CA and chronocoulometry step from E_rest to E_step on the same "
    "core; a Nernstian layer without R_u has no CA of currents (a Dirac at the step: use "
    "chronocoulometry, a finite k_s or R_u > 0)."
)
LAYER_E_REST_HELP = (
    "The potential the layer rests at before the step, at equilibrium with it: the step's "
    "charge is the layer's conversion from E_rest to E_step."
)
SAMPLING_LABELS = {"end of each step": ("sampled", 1.0), "at γ of each step": ("sampled", None),
                   "averaged over the step": ("averaged", 1.0)}  # fmt: skip
STAIRCASE_HELP = (
    "How the instrument made each datum: PalmSens samples at the end of each step; an "
    "integrating instrument averages over it. Sampled at γ ≈ 0.3 of each step, a staircase "
    "matches the CV of a reversible solution couple under semi-infinite planar or disc "
    "diffusion with steps ≤ 12.8/n mV at 25 °C (Montella 2018, Part IV, J. Electroanal. "
    "Chem. 817, 73); not for slow kinetics, R_u, C_dl or a thin layer, where averaging is "
    "closer. Each step is one leg of the native core: ~12 ms per step per simulation "
    "(1 mV over 1.2 V: ~14 s)."
)


def staircase_gamma_key(prefix: str) -> str:
    """Session key of a staircase's γ: "sol_gamma" for a solution model; "<prefix>stairgamma"
    for surface and mixed models, whose "<prefix>gamma" is the layer's Γ."""
    return "sol_gamma" if prefix == "sol_" else f"{prefix}stairgamma"


def staircase_acquisition(box, technique_label: str, prefix: str = "sol_") -> Acquisition:
    """ΔE and the sampling of a staircase CV/LSV, as the acquisition block; `prefix` is
    the model kind's ("sol_", "s_", "m_")."""
    c1, c2 = box.columns(2)
    step_mV = held(c1.number_input, "ΔE (mV)", f"{prefix}stepmV", 5.0, min_value=0.01,
                   format=FMT_G, help=STAIRCASE_HELP)  # fmt: skip
    how = held(c2.selectbox, "Sampling", f"{prefix}sampling", "end of each step",
               options=list(SAMPLING_LABELS), help=STAIRCASE_HELP)  # fmt: skip
    sampling, gamma = SAMPLING_LABELS[how]
    if gamma is None:
        gamma = held(box.number_input, "γ", staircase_gamma_key(prefix), 0.3, min_value=0.01,
                     max_value=1.0, format=FMT_G)  # fmt: skip
    return Acquisition("staircase", sampling, step_V=step_mV * 1e-3, gamma=float(gamma))


PULSE_SAMPLING = {"point at the end of each pulse": "sampled",
                  "averaged over the last w": "averaged"}  # fmt: skip
SWV_RESIDUALS = {"Δi (net)": "net", "i_f and i_r (stacked)": "stacked"}
PULSE_HELP = (
    "Pulse techniques (Bard, Faulkner & White 2022, ch. 8) on the native core, one leg per "
    "base, pulse or half-cycle: NPV samples each pulse from a common base E_base; DPV "
    "δi = i(pulse) − i(base), plotted against the base potential; SWV Δi = i_f − i_r "
    "against the tread. Cyclic SWV returns down the treads to E_start. Each current is a "
    "point at the leg's end or a mean over its last w seconds (the same w for every leg). "
    "Currents keep the IUPAC sign (a reduction reads a negative peak); 'cathodic positive' "
    "in Display flips the plots only. At most 2,500 legs per run."
)
SWV_AMPLITUDE_HELP = (
    "Bard's ΔE_p: each half-cycle's height above (forward) or below (reverse) the tread, "
    "half the peak-to-peak. Instruments name and define their SWV 'amplitude' differently "
    "(some peak-to-peak): check your method before copying the number."
)


def pulse_form(box, label: str, prefix: str, E_start_default: float = 0.5,
               E_end_default: float = -0.5) -> Waveform:  # fmt: skip
    """An NPV, DPV, SWV or cyclic SWV as a Waveform with its params.Pulse block, in
    `box`. E_start and E_end share the sweep's keys, so a switch keeps the window."""
    technique = PULSE_LABELS[label]
    c1, c2 = box.columns(2)
    E_start = held(c1.number_input, "E_start (V)", f"{prefix}Estart", E_start_default,
                   step=0.05, format=FMT_E, help=PULSE_HELP)  # fmt: skip
    E_end = held(c2.number_input, "E_end (V)", f"{prefix}Evert", E_end_default, step=0.05,
                 format=FMT_E)  # fmt: skip
    step_name = "ΔE_s, tread step (mV)" if technique == "SWV" else "ΔE_step (mV)"
    step_mV = held(c1.number_input, step_name, f"{prefix}pstepmV", 5.0, min_value=0.01,
                   format=FMT_G)  # fmt: skip
    t_name = "t_p, half-cycle (ms)" if technique == "SWV" else "t_pulse (ms)"
    t_pulse_ms = held(c2.number_input, t_name, f"{prefix}tpulsems", 50.0, min_value=0.01,
                      format=FMT_G)  # fmt: skip
    t_pulse = float(t_pulse_ms) * 1e-3
    s = math.copysign(1.0, float(E_end) - float(E_start))
    extra: dict = {}
    if technique in ("NPV", "DPV"):
        # 0.5 s base: a common DPV/NPV period at a 50 ms pulse (Bard §8.4, t_pulse ≪ t_base)
        t_base_ms = held(c1.number_input, "t_base (ms)", f"{prefix}tbasems", 500.0,
                         min_value=0.01, format=FMT_G)  # fmt: skip
        extra["t_base_s"] = float(t_base_ms) * 1e-3
    if technique == "NPV":
        extra["E_base"] = float(held(c2.number_input, "E_base (V)", f"{prefix}Ebase",
                                     float(E_start), step=0.05, format=FMT_E,
                                     help="The base the cell returns to between pulses "
                                     "(Bard §8.3); in the limiting region it is a "
                                     "reverse pulse voltammogram."))  # fmt: skip
    elif technique == "DPV":
        mag = held(c2.number_input, "ΔE_pulse (mV)", f"{prefix}dpvmV", 50.0, min_value=0.01,
                   format=FMT_G, help="The pulse height; it follows the scan direction "
                   "unless the box below is ticked.")  # fmt: skip
        against = held(box.checkbox, "Pulse against the scan", f"{prefix}pagainst", False,
                       help="Rare but legal: the pulse opposite to E_start → E_end. "
                       "Recorded in the manifest (pulse_against_scan).")  # fmt: skip
        extra["pulse_V"] = (-s if against else s) * float(mag) * 1e-3
        extra["pulse_against_scan"] = bool(against)
    else:
        amp = held(c1.number_input, "ΔE_sw, pulse height (mV)", f"{prefix}swvmV", 25.0,
                   min_value=0.01, format=FMT_G, help=SWV_AMPLITUDE_HELP)  # fmt: skip
        extra["amplitude_V"] = float(amp) * 1e-3
        extra["cyclic"] = label == "Cyclic SWV"
        how = held(c2.selectbox, "Fit residual", f"{prefix}swvresid", "Δi (net)",
                   options=list(SWV_RESIDUALS), help="What a fit compares: the net Δi "
                   "(default), or i_f and i_r stacked (a file alternating them in time "
                   "order). The plot shows all three.")  # fmt: skip
        extra["residual"] = SWV_RESIDUALS[how]
        box.caption(f"f = 1/(2t_p) = {1 / (2 * t_pulse):.4g} Hz")
    how = held(box.selectbox, "Sampling", f"{prefix}psampling",
               "point at the end of each pulse", options=list(PULSE_SAMPLING),
               help=PULSE_HELP)  # fmt: skip
    window = 0.0
    if PULSE_SAMPLING[how] == "averaged":
        # w in absolute seconds for every leg; 10 ms fits a 50 ms pulse
        window = float(held(box.number_input, "w, averaging window (ms)", f"{prefix}pwinms",
                            10.0, min_value=0.001, format=FMT_G)) * 1e-3  # fmt: skip
    quiet = held(box.number_input, "Quiet time (s)", f"{prefix}tquiet", 0.0, min_value=0.0,
                 format=FMT_G, help="A first leg at rest (E_base for NPV, E_start otherwise) "
                 "before the scan.")  # fmt: skip
    pulse = Pulse(E_end=float(E_end), step_V=float(step_mV) * 1e-3, t_pulse_s=t_pulse,
                  t_quiet_s=float(quiet), sampling=PULSE_SAMPLING[how], window_s=window,
                  **extra)  # fmt: skip
    # E_vertex stays at its default: a pulse reads E_end from its block, and a saved file
    # then equals the one the app writes back (PT18)
    return Waveform(technique=technique, E_start=float(E_start), pulse=pulse)


def solution_technique(box) -> Waveform:
    """The Technique group of a solution model: CV, LSV, a potential step (CA), a staircase
    CV/LSV or chronocoulometry."""
    label = held(box.selectbox, "Technique", "sol_technique", "CV",
                 options=SOLUTION_TECHNIQUES)  # fmt: skip
    if label in PULSE_LABELS:
        return pulse_form(box, label, "sol_")
    technique = STAIRCASE_LABELS.get(label, "CA" if label == CHRONOCOULOMETRY else label)
    c1, c2 = box.columns(2)
    if technique == "CA":
        E_start = held(c1.number_input, "E_rest (V)", "sol_Erest", 0.5, step=0.05,
                       format=FMT_E, help=E_REST_HELP)  # fmt: skip
        E_step = held(c2.number_input, "E_step (V)", "sol_Estep", -0.5, step=0.05,
                      format=FMT_E)  # fmt: skip
        duration = held(box.number_input, "Duration (s)", "sol_duration", 2.0,
                        min_value=1e-4, format=FMT_G)  # fmt: skip
        observation = "charge" if label == CHRONOCOULOMETRY else "current"
        return Waveform(technique="CA", E_start=E_start, E_step=E_step, duration_s=duration,
                        observation=observation)  # fmt: skip
    E_start = held(c1.number_input, "E_start (V)", "sol_Estart", 0.5, step=0.05, format=FMT_E)
    E_vertex = held(c2.number_input, "E_vertex / E_end (V)", "sol_Evert", -0.5, step=0.05,
                    format=FMT_E)  # fmt: skip
    scan_rate = held(c1.number_input, "Scan rate (V/s)", "sol_rate", 0.1, min_value=1e-5,
                     format=FMT_G)  # fmt: skip
    cycles = (
        held(c2.number_input, "Cycles", "sol_cycles", 1, min_value=1, max_value=10)
        if technique == "CV"
        else 1
    )
    E_vertex2 = second_vertex(box, technique, E_start, E_vertex)
    acq = staircase_acquisition(box, label) if label in STAIRCASE_LABELS else Acquisition()
    return Waveform(
        technique=technique,
        E_start=E_start,
        E_vertex=E_vertex,
        scan_rate_V_s=scan_rate,
        n_cycles=int(cycles),
        E_vertex2=E_vertex2,
        acquisition=acq,
    )


def sidebar(kind: str, text: bool = False) -> tuple[
    Chemistry | MechanismSpec | SurfaceModel | None, Electrode, Waveform, object
]:  # fmt: skip
    """Collect all simulation inputs of model kind `kind` in lab units, in collapsible
    groups; the model is None in builder and mixed mode (both are built above the
    tabs). The last item is the Numerics group (None for a surface model), where
    engine_form draws the engine once the model is known.

    text: the mechanism is defined as text above the tabs: the Chemistry or Surface
    layer group only says so, and the model is None.
    """
    sb = st.sidebar
    if kind == MIXED:
        electrode, wave, box = mixed_sidebar(sb)
        return None, electrode, wave, box
    if kind == SURFACE:
        if text:
            sb.expander("Surface layer", expanded=True).caption(TEXT_SIDEBAR)
            chem = None
        else:
            chem = surface_form(sb.expander("Surface layer", expanded=True))
        if isinstance(chem, SurfaceModel):  # its E0' are in the working reference
            chem = replace(chem, reference=dsp.model_reference())
        ebox = sb.expander("Electrode", expanded=True)
        electrode = planar_electrode(ebox, prefix="s_")
        wave = sweep_form(sb.expander("Technique", expanded=True), prefix="s_")
        capacitance_form(ebox, wave)  # after the technique, which it reads
        return chem, electrode, wave, None

    if text:
        sb.expander("Chemistry", expanded=True).caption(TEXT_SIDEBAR)
        chem = None
    else:
        chem = solution_chemistry(sb.expander("Chemistry", expanded=True))
    ebox = sb.expander("Electrode", expanded=True)
    electrode = electrode_form(ebox, "sol_")
    if RU_PENDING in st.session_state:  # a mechanism file loaded in the builder named it
        st.session_state[RU_KEY] = st.session_state.pop(RU_PENDING)
    elif RU_KEY not in st.session_state and RU_KEPT in st.session_state:
        st.session_state[RU_KEY] = st.session_state[RU_KEPT]  # back from Surface or Mixed
    # Drawn in builder mode too: the builder reads it from RU_KEY. No
    # value=: it starts at min_value, 0, and a value set from a file through session state
    # would otherwise draw Streamlit's "default value also set" warning. Part of the cell,
    # so it follows the electrode (the capacitance closes the group).
    ru = ebox.number_input(
        "R_u, uncompensated resistance (Ω)", min_value=0.0, format=FMT_G, key=RU_KEY,
        help="Measured (EIS, positive feedback); 0 = none. CV, LSV, staircases, CA, "
        "chronocoulometry and pulses. Simulate charges a double layer only when the "
        "Capacitance below adds one; Fit data "
        "couples each file's C_dl through R_u and offers R_u itself as a fit parameter. "
        "The native solver puts R_u in its boundary condition (one run). A mechanism "
        "file loaded in the "
        "builder sets it to the file's R_u (0 if the file names none).",
    )  # fmt: skip
    st.session_state[RU_KEPT] = float(ru)
    if T_PENDING in st.session_state:  # a mechanism file loaded in the builder named it
        st.session_state[T_KEY] = st.session_state.pop(T_PENDING)
    elif T_KEY not in st.session_state:
        st.session_state[T_KEY] = st.session_state.get(T_KEPT, 298.15)
    T = ebox.number_input("T, temperature (K)", *T_RANGE_K, key=T_KEY, help=T_HELP)
    st.session_state[T_KEPT] = float(T)
    if chem is not None:
        chem = replace(chem, Ru_ohm=float(ru), T_K=float(T))
    wave = solution_technique(sb.expander("Technique", expanded=True))
    capacitance_form(ebox, wave)  # closes the Electrode group, after R_u
    box = sb.expander("Numerics")
    numerics_form(box)
    return chem, electrode, wave, box


def _electrode_text(electrode: Electrode) -> str:
    """The electrode in a few words: 'planar disc r = 1.5 mm', 'sphere r = 5 µm'."""
    if electrode.geometry == "planar":
        if electrode.disc_radius_mm is not None:
            return f"planar disc r = {electrode.disc_radius_mm:g} mm"
        return f"planar {electrode.area_mm2:.4g} mm²"
    text = f"{electrode.geometry} r = {electrode.radius_um:g} µm"
    if electrode.geometry == "cylinder":
        text += f", {electrode.length_mm:g} mm long"
    return text


def _wave_text(wave: Waveform) -> str:
    """The potential programme in a few words: 'CV 0.5 → -0.5 V at 0.1 V/s'."""
    if wave.technique == "CA":
        name = CHRONOCOULOMETRY if wave.observation == "charge" else "CA"
        return f"{name} {wave.E_start:g} → {wave.E_step:g} V for {wave.duration_s:g} s"
    if wave.is_pulse:  # E_end and the step from the pulse block (no scan rate)
        p = wave.pulse
        name = "Cyclic SWV" if wave.technique == "SWV" and p.cyclic else wave.technique
        return (f"{name} {wave.E_start:g} → {p.E_end:g} V in {p.step_V * 1e3:g} mV steps, "
                f"t_pulse {p.t_pulse_s * 1e3:g} ms")  # fmt: skip
    path = f"{wave.E_start:g} → {wave.E_vertex:g}"
    if wave.three_segment:
        path += f" → {wave.E_vertex2:g}"
    if wave.technique == "CV" and (wave.three_segment or wave.n_cycles > 1):
        path += f" → {wave.E_start:g}"
    text = f"{wave.technique} {path} V at {wave.scan_rate_V_s:g} V/s"
    if wave.technique == "CV" and wave.n_cycles > 1:
        text += f", {wave.n_cycles} cycles"
    return text


def model_text(kind: str, model) -> str:
    """The model in a few words, for the state summary: 'EC · Butler–Volmer', the builder
    mechanism's name, or the surface regime, couples and kinetics (read from the form)."""
    if st.session_state.get(MODE_LAST) == TEXT:  # the text holds the mechanism
        name = {MIXED: "Mixed surface–solution", SURFACE: "Surface"}.get(kind, "Solution")
        return f"{name} (text)" + ("" if model is not None else ", incomplete")
    if kind == MIXED:
        return "Mixed surface–solution"
    if kind == SURFACE:
        regime = st.session_state.get("s_regime", next(iter(SURFACE_REGIMES)))
        parts = ["Surface", regime]
        if isinstance(model, SurfaceModel) and len(model.couples) > 1:
            parts.append(f"{len(model.couples)} couples")
        parts.append(SURFACE_KINETICS.get(st.session_state.get("s_kinetics"), ""))
        return " · ".join(p for p in parts if p)
    if isinstance(model, Chemistry):
        return f"{model.mechanism} · {SOLUTION_KINETICS[model.kinetics]}"
    if isinstance(model, MechanismSpec):
        text = f"{model.name} (builder)"
        return text + (f" · pH {model.pH:g}" if model.pH is not None else "")
    draft = st.session_state.get("tpl")  # the builder's mechanism, still being filled in
    return f"{draft.name} (builder, incomplete)" if draft is not None else "Builder (incomplete)"


def state_summary(kind: str, model, electrode: Electrode, wave: Waveform) -> str:
    """One line with the inputs that matter, shown in the main area: a collapsed
    sidebar shows nothing of them. E.g. 'E · Nernstian · planar disc r = 1.5 mm · CV 0.5 →
    -0.5 V at 0.1 V/s · echem-lab native', naming the engine that runs (engine_ran)."""
    parts = [model_text(kind, model), _electrode_text(electrode), _wave_text(wave)]
    ru = getattr(model, "Ru_ohm", 0.0) or 0.0
    if ru:
        parts.append(f"R_u {ru:g} Ω")
    if kind == SOLUTION:
        text = RAN_LABELS[engine_ran(model, wave)]
        if cell_refused(model, wave):  # those runs do not run (engine_form's caption)
            text += f" ({CELL_SCOPE}: not run)"
        parts.append(text)
    elif kind == MIXED:
        parts.append("echem-lab native")
    return " · ".join(parts)


def current_numerics(model=None) -> Numerics:
    """The accuracy preset chosen in the sidebar (Normal before it is drawn).

    A surface model gets the fixed default: it ignores numerics, and the hidden radio may
    still hold a solution-mode preset for one rerun, which would mark its results stale.
    A mixed model gets the preset on the native engine, the only one mixed.py runs on, so
    fit.yaml and the manifests name the engine that was used. A solution model gets the
    engine held (engine_choice: "auto", the only one), resolved to the one that
    runs (engine.rows_numerics: native), so the app's fit.yaml pins it, and the form of its
    fast steps (equilibrium_choice).
    """
    if isinstance(model, SurfaceModel):
        return Numerics()
    preset = NUMERICS_PRESETS[st.session_state.get("numerics_preset", "Normal")]
    if isinstance(model, MixedModel):
        return replace(preset, engine="native")
    chosen = replace(preset, engine=engine_choice(), equilibrium=equilibrium_choice())
    return engine.rows_numerics(model, chosen)
