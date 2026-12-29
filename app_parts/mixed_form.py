"""Mixed surface–solution model (mixed.py): its form and its Simulate tab.

The form sits above the tabs, like the mechanism builder it reuses for the solution side:
the builder's three tables, then the surface side (a Langmuir layer, or a finite film of
time constant τ losing material through its outer face; a chain of Butler–Volmer or
reversible couples, Γ_T at the start), the exchanges between surface states and dissolved
species, the dissolutions of solid states limited by their solubility, Γ_max (a
layer only) and the cell's R_u. A mixed-model YAML (or a fit.yaml exported in mixed
mode) loads every part at once. The sidebar holds only the electrode, the sweep and the
numerics (sidebar.mixed_sidebar).

Simulate shows the total current and its two partial currents (the layer's electron
transfers and the solution's), Γ_j(t), the concentrations at the electrode, the model
card, and the curve and manifest as downloads; a film adds the amount each exchange has
released and, on request, the film's profiles.
"""

from __future__ import annotations

import itertools
import json
import math
from dataclasses import replace

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import yaml

from app_parts import cell_panel as cp
from app_parts import display as dsp
from app_parts.common import MODEL_PROBLEM, SURFACE_REGIMES, note_problem
from app_parts.display import curve_chart
from app_parts.sidebar import (
    MIXED_ELECTRODE_PENDING,
    SIM_CAP_LABELS,
    SQUARE_PH_FIELD,
    SQUARE_PH_LABEL,
    T_HELP,
    T_RANGE_K,
    current_numerics,
    frumkin_caption,
    law_placeholders,
    mechanism_builder,
    square_caption,
    square_warnings,
    surface_law_fields,
)
from app_parts.simulate_tab import (
    accuracy_note,
    add_cpe,
    add_sim_noise,
    capacitance_now,
    convergence_panel,
    cpe_record,
    curve_csv,
    curve_parameters,
    library_cpe,
    model_card,
    noise_controls,
    noise_record,
    pulse_run_wave,
    run_on_request,
    show_pulse,
)
from echemlab import io, mixed, provenance, surface
from echemlab import reference as refel
from echemlab.config import _electrode, load_yaml, mixed_from_yaml, mixed_to_yaml
from echemlab.mixed import DISSOLUTION_KINDS, Dissolution, Exchange, MixedModel
from echemlab.params import Electrode, Numerics, Waveform
from echemlab.surface import SurfaceCouple, SurfaceModel
from echemlab.tables import SCI_HELP, from_editor, parse_number, to_editor

# Placeholders of a new form, not literature values: one reversible couple at E0′ = 0.1 V
# (inside the sidebar's default window), Γ_T = 1e-10 mol/cm² (about a monolayer), no
# exchange (parallel channels) and no site blocking. The solution side is the builder's.
DEFAULT_LAYER = SurfaceModel(couples=(SurfaceCouple(E0=0.1),), Gamma_mol_cm2=1e-10)
# τ = d²/D_ct offered when the surface side is switched to a finite film: 1 s, the surface
# sidebar's film placeholder (w = nfvτ ≈ 4 at 0.1 V/s: neither thin nor semi-infinite).
DEFAULT_TAU_S = 1.0
SIDES = ("Langmuir layer", "Finite film (Aoki)")
# Γ_max offered when site blocking is switched on: twice the default Γ_T.
DEFAULT_GAMMA_MAX = 2e-10
# λ (eV): a couple's reorganisation energy; a number selects Marcus–Hush–Chidsey,
# empty keeps Butler–Volmer (SurfaceCouple.lambda_eV). Per couple, like k_s and α.
COUPLE_COLS = ["E⁰′ (V)", "n", "k_s (s⁻¹)", "α", "λ (eV)"]
EXCHANGE_COLS = ["state", "species", "k_ads (M⁻¹ s⁻¹)", "k_des (s⁻¹)"]
# Columns read as text with scientific notation (tables.parse_number): rates span decades
# and NumberColumn's editor drops the "e" (1e-9 became -19).
SCI_COUPLES = ("k_s (s⁻¹)",)
SCI_EXCHANGES = ("k_ads (M⁻¹ s⁻¹)", "k_des (s⁻¹)")
# Dissolution of a solid state (mixed.Dissolution): S₀ for kind 'solubility'; Ksp, the
# counter-ion and ν for kind 'ksp' (S₀ = Ksp/c_Xν).
DISSOLUTION_COLS = ["state", "species", "law", "k_dis (cm/s)", "S₀ (mM)", "Ksp (M^(1+ν))",
                    "counter-ion (mM)", "ν", "reprecipitate"]  # fmt: skip
SCI_DISSOLUTIONS = ("k_dis (cm/s)", "S₀ (mM)", "Ksp (M^(1+ν))", "counter-ion (mM)")
MOL_M2_TO_MOL_CM2 = 1e-4
# Session-state and widget prefix of the mixed form's own mechanism builder.
SOL_PREFIX = "mx_"
# What the form last showed (couples, Γ_T, site blocking, Γ_max, R_u, exchanges, under its
# widget version "v"), and the values a new version of its widgets starts from: back from
# another model kind (Streamlit dropped the widgets' state), or from a loaded session.
MIXED_HELD = "mixed_held"
MIXED_BASE = "mixed_base"
MIXED_DRAFT = "mixed_draft"  # the model the form holds, a draft too
# The layer's law: the surface sidebar's regimes (every surface law runs in mixed models)
# but the film, which is the form's other surface side.
MIXED_LAWS = {name: regime for name, regime in SURFACE_REGIMES.items() if regime != "film"}
LAYER = "layer"  # the Langmuir layer: no coefficients
# The fields of each law, as surface.SurfaceModel.param_keys() names them; a square adds its
# kinetic keys when couple 1 is kinetic (a square is all reversible or all kinetic).
LAW_KEYS = {
    LAYER: (),
    "frumkin": ("S.beta", "S.gamma", "S.lambda", "S.mu"),
    "dispersion": ("S.sigma_E0",),
    "square": ("SQ.pKa_ox", "SQ.pKa_red"),
}
SQUARE_KINETIC_KEYS = ("SQ.ks", "SQ.alpha", "SQ.kH_ox", "SQ.kH_red")
DEFAULT_PH = 7.0  # the surface sidebar's pH placeholder (neutral)


def couples_table(layer: SurfaceModel) -> pd.DataFrame:
    """The layer's couples as the form's table; an empty k_s is a reversible couple."""
    rows = [[c.E0, c.n, None if c.reversible else c.ks_s, c.alpha, c.lambda_eV]
            for c in layer.couples]  # fmt: skip
    return pd.DataFrame(rows, columns=COUPLE_COLS).astype(
        {"E⁰′ (V)": float, "n": "Int64", "k_s (s⁻¹)": float, "α": float, "λ (eV)": float}
    )


def full_couples(df: pd.DataFrame) -> pd.DataFrame:
    """The couples table with every column of COUPLE_COLS: a session saved before the λ column
    existed has none, read as empty (Butler–Volmer, as it ran then)."""
    if "λ (eV)" in df.columns:
        return df
    return df.assign(**{"λ (eV)": np.nan}).astype({"λ (eV)": float})[COUPLE_COLS]


def layer_law(layer: SurfaceModel) -> str:
    """The MIXED_LAWS regime a layer holds: the square, Frumkin, dispersion or LAYER (a
    combination validate() refuses reads as the first of these it has)."""
    if layer.square is not None:
        return "square"
    if layer.has_interactions:
        return "frumkin"
    return "dispersion" if layer.sigma_E0_V > 0 else LAYER


def law_keys(layer: SurfaceModel, law: str) -> tuple[str, ...]:
    """The fields `law` asks for on this layer (its couple 1 decides a square's kinetics)."""
    keys = LAW_KEYS[law]
    if law == "square" and not layer.couples[0].reversible:
        keys += SQUARE_KINETIC_KEYS
    return keys


def law_values(layer: SurfaceModel) -> dict[str, float]:
    """{key: value} of the law the layer holds (its fields, to start the form from)."""
    law = layer_law(layer)
    return {k: float(layer.get(k)) for k in law_keys(layer, law)}


def apply_law(layer: SurfaceModel, law: str, values: dict, pH: float) -> SurfaceModel:
    """`layer` (couples, Γ_T, τ) under `law`: its placeholders, then each of its fields
    found in `values`; a square at surface pH `pH`."""
    model = law_placeholders(layer, law)
    for key in law_keys(layer, law):
        if key in values:
            model = model.with_value(key, values[key])
    if law == "square":
        # set, not at_pH: the reference (and an RHE shift) is applied by the caller
        model = replace(model, square=replace(model.square, pH=float(pH)))
    return model


def exchanges_table(exchanges: tuple[Exchange | Dissolution, ...]) -> pd.DataFrame:
    """The Langmuir exchanges as the form's table (state as 'S<j>'); dissolutions have
    their own (dissolutions_table)."""
    rows = [[f"S{x.state}", x.species, x.k_ads_M_s, x.k_des_s] for x in exchanges
            if isinstance(x, Exchange)]  # fmt: skip
    return pd.DataFrame(rows, columns=EXCHANGE_COLS).astype(
        {"state": object, "species": object, "k_ads (M⁻¹ s⁻¹)": float, "k_des (s⁻¹)": float}
    )


def dissolutions_table(exchanges: tuple[Exchange | Dissolution, ...]) -> pd.DataFrame:
    """The dissolutions as the form's table (state as 'S<j>'; the other law's cells empty)."""
    rows = [
        [f"S{x.state}", x.species, x.kind, x.k_dis_cm_s, x.S0_mM, x.Ksp, x.counter_mM,
         x.nu if x.kind == "ksp" else None, bool(x.reprecipitate)]
        for x in exchanges if isinstance(x, Dissolution)
    ]  # fmt: skip
    return pd.DataFrame(rows, columns=DISSOLUTION_COLS).astype(
        {"state": object, "species": object, "law": object, "k_dis (cm/s)": float,
         "S₀ (mM)": float, "Ksp (M^(1+ν))": float, "counter-ion (mM)": float, "ν": "Int64",
         "reprecipitate": bool}
    )  # fmt: skip


def layer_from_table(
    df: pd.DataFrame, gamma: float, tau: float | None = None
) -> tuple[SurfaceModel | None, list[str]]:
    """SurfaceModel from the couples table, and what is missing in it (tau: a finite
    film's τ = d²/D_ct in s; None, a Langmuir layer)."""
    couples, problems = [], []
    for k, row in enumerate(full_couples(df).itertuples(index=False), 1):
        E0, n, ks, alpha, lam = row
        try:
            ks = parse_number(ks)
        except ValueError:
            problems.append(f"couple {k}: k_s (s⁻¹) must be a number, not {str(ks).strip()!r}")
            continue
        if pd.isna(E0) or pd.isna(n) or pd.isna(alpha):
            problems.append(f"couple {k}: fill in E⁰′, n and α")
            continue
        # empty k_s: reversible, which mixed.py runs as Butler–Volmer at REVERSIBLE_KS_S
        ks = math.inf if math.isnan(ks) else ks
        lam = None if pd.isna(lam) else float(lam)  # empty: Butler–Volmer
        couples.append(SurfaceCouple(E0=float(E0), n=int(n), ks_s=ks, alpha=float(alpha),
                                     lambda_eV=lam))  # fmt: skip
    if not couples and not problems:
        problems.append("the layer needs at least one couple")
    if problems:
        return None, problems
    tau = None if tau is None else float(tau)
    return SurfaceModel(couples=tuple(couples), Gamma_mol_cm2=float(gamma), tau_film_s=tau), []


def exchanges_from_table(df: pd.DataFrame) -> tuple[tuple[Exchange, ...], list[str]]:
    """Exchanges from their table, and what is missing in it (validate() checks the rest)."""
    out, problems = [], []
    for j, row in enumerate(df.itertuples(index=False), 1):
        state, species, k_ads, k_des = row
        bad = []
        for col, cell in zip(EXCHANGE_COLS[2:], (k_ads, k_des), strict=True):
            try:
                parse_number(cell)
            except ValueError:
                bad.append(f"X{j}: {col} must be a number, not {str(cell).strip()!r}")
        if bad:
            problems += bad
            continue
        k_ads, k_des = parse_number(k_ads), parse_number(k_des)
        if pd.isna(state) or pd.isna(species) or pd.isna(k_des):
            problems.append(f"X{j}: choose the state and the species and give k_des")
            continue
        k_ads = 0.0 if pd.isna(k_ads) else float(k_ads)  # empty: pure release
        out.append(Exchange(int(str(state).lstrip("S")), str(species), k_ads, float(k_des)))
    return tuple(out), problems


def _whole_cell(cell) -> int | None:
    """ν from its cell: None when empty; ValueError unless a whole number ≥ 1 (1.5, True,
    'junk' and inf are refused, never rounded)."""
    if cell is None or (not isinstance(cell, str) and pd.isna(cell)):
        return None
    if isinstance(cell, (bool, np.bool_)):
        raise ValueError
    if isinstance(cell, (int, np.integer)):
        v = int(cell)
    else:
        f = parse_number(cell)  # ValueError for junk
        if math.isnan(f):
            return None
        if not math.isfinite(f) or f != int(f):
            raise ValueError
        v = int(f)
    if v < 1:
        raise ValueError
    return v


def _bool_cell(cell) -> bool:
    """A checkbox cell: True/False (Python or numpy), empty as False; anything else, such as
    the text "False" of a hand-edited session, is refused."""
    if isinstance(cell, (bool, np.bool_)):
        return bool(cell)
    if cell is None or (not isinstance(cell, str) and pd.isna(cell)):
        return False
    raise ValueError


def dissolutions_from_table(
    df: pd.DataFrame, draft: bool = False
) -> tuple[tuple[Dissolution, ...], list[str]]:
    """Dissolutions from their table, and what is missing in it (validate() checks the
    domain: S₀, Ksp and the counter-ion positive, one law per solid state).

    draft: also keep a row that only misses numbers, with NaN there, as the other tables'
    drafts do, so a switch to Text does not lose it."""
    out, problems = [], []
    for j, row in enumerate(df.itertuples(index=False), 1):
        state, species, law, *numbers, nu, rep = row
        label = f"dissolution {j}"
        try:
            nu = _whole_cell(nu)
        except ValueError:
            problems.append(f"{label}: ν must be a whole number ≥ 1, not {str(nu).strip()!r}")
            continue
        try:
            rep = _bool_cell(rep)
        except ValueError:
            problems.append(f"{label}: reprecipitate must be ticked or not, not {rep!r}")
            continue
        values, bad = [], []
        for col, cell in zip(SCI_DISSOLUTIONS, numbers, strict=True):
            try:
                values.append(parse_number(cell))
            except ValueError:
                bad.append(f"{label}: {col} must be a number, not {str(cell).strip()!r}")
        if bad:
            problems += bad
            continue
        k_dis, s0, ksp, counter = values
        law = "solubility" if pd.isna(law) else str(law)  # an empty law: a plain solid
        if law not in DISSOLUTION_KINDS:
            problems.append(f"{label}: the law is one of {list(DISSOLUTION_KINDS)}")
            continue
        if pd.isna(state) or pd.isna(species):
            problems.append(f"{label}: choose the state and the species and give k_dis")
            continue
        need = ("S₀",) if law == "solubility" else ("Ksp", "the counter-ion")
        given = (s0,) if law == "solubility" else (ksp, counter)
        if pd.isna(k_dis) or any(pd.isna(x) for x in given):
            missing = (("k_dis",) if pd.isna(k_dis) else ()) + (
                need if any(pd.isna(x) for x in given) else ()
            )
            problems.append(f"{label}: give {' and '.join(missing)} (law {law})")
            if not draft:
                continue
        state = int(str(state).lstrip("S"))
        if law == "solubility":
            # the salt's cells are ignored, not refused: a law switched back keeps them
            out.append(Dissolution(state, str(species), float(k_dis), float(s0),
                                   reprecipitate=rep))  # fmt: skip
        else:
            nu = 1 if nu is None else nu
            out.append(Dissolution(state, str(species), float(k_dis), None, "ksp", float(ksp),
                                   float(counter), nu, rep))  # fmt: skip
    return tuple(out), problems


def exchange_order(exchanges: tuple[Exchange | Dissolution, ...]) -> str:
    """The laws in model order, 'L' (Langmuir) or 'D' (dissolution): the form's two tables
    put them back in this order, so the fit keys X<j> of a loaded file keep their numbers."""
    return "".join("D" if isinstance(x, Dissolution) else "L" for x in exchanges)


def merge_exchanges(langmuir: tuple, dissolutions: tuple, order: str | None) -> tuple:
    """The two tables as one exchanges tuple: in `order` while the counts still match it,
    else the exchanges table first, then the dissolutions."""
    if order is None or (order.count("L"), order.count("D")) != (len(langmuir), len(dissolutions)):
        return (*langmuir, *dissolutions)
    lang, dis = iter(langmuir), iter(dissolutions)
    return tuple(next(dis) if law == "D" else next(lang) for law in order)


def upload_electrode(text: str) -> Electrode | None:
    """The electrode a fit.yaml loaded in this form names (None: a mixed-model file, which
    has none). The sidebar takes it, every geometry: loading only the model
    would drop it silently."""
    data = load_yaml(text)  # bounded, duplicate keys refused
    block = data.get("electrode") if isinstance(data, dict) else None
    return _electrode(block) if isinstance(block, dict) else None


def _load_upload() -> None:
    """Load an uploaded mixed-model YAML into the form (and its solution into the builder)."""
    up = st.file_uploader(
        "Load a mixed model (.yaml; from a fit.yaml, its model and electrode)",
        type=["yaml", "yml"],
        key="mixed_upload",
        help="A fit.yaml exported in mixed mode gives its model and electrode here. Its "
        "waveform, capacitance and fit choices load with the sidebar's *Session: save or "
        "load every input*, which reads the whole file.",
    )
    if up is None or st.session_state.get("mixed_loaded") == up.file_id:
        return
    try:
        text = io.decode_text(up.getvalue())
        model = mixed_from_yaml(text)
        electrode = upload_electrode(text)
    except (ValueError, TypeError, yaml.YAMLError) as exc:
        st.error(f"{up.name}: {exc}")
        return
    # potentials declaring another reference are converted once, here, with a note
    model, ref_notes = refel.rebase_mixed(model, dsp.working_reference())
    for note in ref_notes:
        (st.warning if "Not converted" in note else st.info)(note)
    st.session_state["mixed_tpl"] = model
    st.session_state["mixed_version"] = st.session_state.get("mixed_version", 0) + 1
    # The solution side goes to the mixed form's own builder (keys "mx_"), never to the
    # solution mode's builder: neither may overwrite the other.
    st.session_state[f"{SOL_PREFIX}tpl"] = model.solution
    st.session_state[f"{SOL_PREFIX}tpl_version"] = (
        st.session_state.get(f"{SOL_PREFIX}tpl_version", 0) + 1
    )
    st.session_state["mixed_loaded"] = up.file_id
    if electrode is not None:  # the sidebar, drawn already, takes it on the next run
        st.session_state[MIXED_ELECTRODE_PENDING] = electrode
        st.rerun()


def _table_start(held: dict, last: dict | None, base: dict, name: str, n_states: int):
    """The table the exchanges or dissolutions editor starts from, under a key that carries
    the number of states its selectbox offers. A change of that number (a square's four
    states, a couple added) is a new editor, which Streamlit starts from its data: it
    starts from the table as last edited (switching to the square lost
    the edits). Under an unchanged key it keeps the start it had, since the editor's state
    holds edits relative to it."""
    now = last is not None and last["v"] == held["v"]
    if now and last.get(f"{name}_states") == n_states:
        start = last[f"{name}_start"]
    elif now:
        start = last[name]  # a new editor: from the table as last edited
    else:
        start = base[name]
    held[f"{name}_states"], held[f"{name}_start"] = n_states, start
    return start


def _held_law(base: dict, last: dict | None, v: int) -> str:
    """The law the form last held (kept while the film side hides its selector)."""
    if last is not None and last["v"] == v and "law" in last:
        return last["law"]
    return base.get("law", LAYER)


def _law_form(layer: SurfaceModel, film: bool, base: dict, last: dict | None, v: int):
    """Draw the layer's law and its fields (the surface sidebar's labels and formats,
    sidebar.surface_law_fields); (law, {key: value}, pH). A film takes no law (surface
    .validate: no interactions, dispersion or square in a film): nothing is drawn, LAYER
    is returned and the values typed are kept for the layer side."""
    now = last is not None and last["v"] == v
    values = dict((last if now else base).get("law_values") or {})
    pH = float((last if now else base).get("pH", DEFAULT_PH))
    if film:
        return LAYER, values, pH
    names = list(MIXED_LAWS)
    regimes = list(MIXED_LAWS.values())
    start = _held_law(base, last, v)
    name = st.radio(
        "Layer law", names, index=regimes.index(start) if start in regimes else 0,
        key=f"m_law{v}", horizontal=True,
        help="Langmuir: ideal, independent sites. Frumkin: lateral interactions "
        "(Laviron 1974; one couple; past νGθ_T = 2 with finite k_s a phase transition). "
        "Dispersion: a Gaussian spread of E⁰′ (Clark & Bowden 1997). Square scheme: "
        "1e⁻/1H⁺ on couple 1 (Laviron 1980), all reversible or all kinetic as couple 1 is. "
        "Exchanges and dissolutions act on the layer under any of them.",
    )  # fmt: skip
    law = MIXED_LAWS[name]
    if law == LAYER:
        return law, values, pH
    if law == "square":
        pH = st.number_input(SQUARE_PH_LABEL, value=pH, key=f"m_pH{v}", **SQUARE_PH_FIELD)
    start_model = apply_law(layer, law, values, pH)
    cols = itertools.cycle(st.columns(4))  # four fields to a row (Frumkin's four)

    def draw(label: str, key: str, value: float, fmt: str) -> float:
        return next(cols).number_input(label, value=value, format=fmt, key=f"m_law_{key}{v}")

    model = surface_law_fields(draw, start_model, law_keys(layer, law))
    values.update({k: float(model.get(k)) for k in law_keys(layer, law)})
    if law == "frumkin":
        st.caption(frumkin_caption(model))
    elif law == "square":
        text = square_caption(model)
        if text:
            st.caption(text)
        square_warnings(st, model)
    return law, values, pH


def mixed_builder() -> MixedModel | None:
    """Edit a mixed model: solution (builder), layer or film, exchanges, Γ_max, R_u; None
    if invalid."""
    with st.expander("Mixed model: layer and exchanges", expanded=True):
        st.caption(
            "A layer (states S0 ⇌ S1 ⇌ …, couple j oxidises S(j-1) to Sj) and species in "
            "solution (the mechanism builder below) on one electrode of the sidebar's "
            "geometry, behind one R_u. The layer is Langmuir, or follows the surface "
            "models' laws: Frumkin interactions, a Gaussian E⁰′ dispersion, the 1e⁻/1H⁺ "
            "square scheme; a couple with λ runs Marcus–Hush–Chidsey kinetics. An exchange "
            "joins a surface state to a dissolved species with finite "
            "Langmuir rates, dΓ/dt = k_ads·c(0)·(Γ_max − ΣΓ) − k_des·Γ; k_ads = 0 is pure "
            "release (e.g. Med⁰(s) → Med⁺(aq) + e⁻ is couple 1 plus a release of S1). No "
            "exchange: parallel couples. A finite film in place of the layer (Aoki 1983, "
            "τ = d²/D_ct) loses material only through its outer face: a release at k_des "
            "on the state's amount there, or a dissolution at k_dis·(S₀·x − c(0)), x the "
            "state's fraction at the face. Simulated by echem-lab's native solver."
        )
        _load_upload()
        tpl: MixedModel | None = st.session_state.get("mixed_tpl")
        v = st.session_state.get("mixed_version", 0)  # new widget keys when a file loads
        layer0 = tpl.surface if tpl is not None else DEFAULT_LAYER
        last = st.session_state.get(MIXED_HELD)
        if last is not None and last["v"] == v and f"m_couples{v}" not in st.session_state:
            # back from another kind: the form restarts, under new keys, from what it showed
            v += 1
            st.session_state["mixed_version"] = v
            st.session_state[MIXED_BASE] = {**last, "v": v}
        base = st.session_state.get(MIXED_BASE)
        if base is None or base["v"] != v:
            gm0 = tpl.Gamma_max_mol_cm2 if tpl is not None else None
            tau0 = layer0.tau_film_s
            base = {
                "film": tau0 is not None,
                "tau": float(tau0 if tau0 is not None else DEFAULT_TAU_S),
                "couples": couples_table(layer0),
                "gamma": float(layer0.Gamma_mol_cm2),
                "gmax_on": gm0 is not None,
                "gmax": float(gm0 if gm0 is not None else DEFAULT_GAMMA_MAX),
                "Ru": float(tpl.Ru_ohm if tpl is not None else 0.0),
                "T_K": float(layer0.T_K),
                "exchanges": exchanges_table(tpl.exchanges if tpl is not None else ()),
                "dissolutions": dissolutions_table(tpl.exchanges if tpl is not None else ()),
                "order": exchange_order(tpl.exchanges) if tpl is not None else None,
                "law": layer_law(layer0),
                "law_values": law_values(layer0),
                "pH": float(layer0.square.pH if layer0.square is not None else DEFAULT_PH),
            }
        if "dissolutions" not in base:  # a session saved before dissolutions existed
            base["dissolutions"] = dissolutions_table(())
        base["couples"] = full_couples(base["couples"])  # a session saved before the λ column
        side = st.radio(
            "Surface side", SIDES, index=int(bool(base.get("film", False))),
            key=f"m_side{v}", horizontal=True,
            help="Langmuir layer: every molecule at the electrode. Finite film: charge "
            "diffuses through it with τ = d²/D_ct, and material leaves through its outer "
            "face (no uptake, Γ_max or reprecipitation on a film).",
        )  # fmt: skip
        film = side == SIDES[1]
        if film:
            st.markdown(
                "**Film couples** — Sj-1 ⇌ Sj + n e⁻ at the electrode/film boundary. k_s "
                "empty: reversible (the Nernstian film, exact); otherwise k_s = k⁰/d "
                "(Butler–Volmer, s⁻¹)."
            )
        else:
            st.markdown(
                "**Layer couples** — Sj-1 ⇌ Sj + n e⁻. k_s empty: reversible (run as "
                f"Butler–Volmer at {mixed.REVERSIBLE_KS_S:g} s⁻¹)."
            )
        couples_df = st.data_editor(
            to_editor(base["couples"], SCI_COUPLES),
            num_rows="dynamic",
            key=f"m_couples{v}",
            hide_index=True,
            column_config={
                "E⁰′ (V)": st.column_config.NumberColumn(format="%.3f"),
                "n": st.column_config.NumberColumn(min_value=1, max_value=4, step=1),
                "k_s (s⁻¹)": st.column_config.TextColumn(
                    help=f"Standard rate constant, s⁻¹; empty: reversible. {SCI_HELP}"
                ),
                "α": st.column_config.NumberColumn(min_value=0.05, max_value=0.95),
                "λ (eV)": st.column_config.NumberColumn(
                    min_value=0.01,
                    format="%.3g",
                    help="Reorganisation energy, eV: Marcus–Hush–Chidsey kinetics (Weber & "
                    "Creager 1994; one-electron couple, finite k_s, α unused). Empty: "
                    "Butler–Volmer.",
                ),
            },
        )
        couples_df = from_editor(couples_df, SCI_COUPLES)
        c1, c2, c3 = st.columns(3)
        gamma = c1.number_input(
            "Γ_T at the start (mol/cm²)", min_value=0.0, value=float(base["gamma"]),
            format="%.3e", key=f"m_gamma{v}",
            help="The layer's initial amount, split by Nernst at E_start; exchanges then "
            "change it (a state exchanging with a species absent from the bulk starts empty).",
        )  # fmt: skip
        tau_last = last.get("tau") if last is not None and last["v"] == v else None
        tau_last = float(base.get("tau", DEFAULT_TAU_S) if tau_last is None else tau_last)
        tau = None
        if film:  # a film has no sites to block: τ takes Γ_max's place
            blocking = bool(last["gmax_on"] if last is not None and last["v"] == v
                            else base["gmax_on"])  # fmt: skip
            tau = c2.number_input(
                "τ = d²/D_ct (s)", min_value=0.0, value=tau_last, format="%.3e",
                key=f"m_tau{v}",
                help="The film's charge-transport time; w = nfvτ ≪ 1 behaves as the layer, "
                "≫ 1 as a semi-infinite film. Must be positive.",
            )  # fmt: skip
        else:
            blocking = c2.checkbox(
                "Site blocking (Γ_max)", value=bool(base["gmax_on"]), key=f"m_gmax_on{v}",
                help="Langmuir: uptake needs free sites, Γ_max − ΣΓ. Off: no site blocking "
                "(Henry), which mixed.py accepts for pure release only (k_ads = 0).",
            )  # fmt: skip
        # the last Γ_max typed, kept while blocking is off
        gmax_last = last["gmax"] if last is not None and last["v"] == v else base["gmax"]
        gamma_max = None
        if blocking and not film:
            gamma_max = c2.number_input(
                "Γ_max (mol/cm²)", min_value=0.0, value=float(gmax_last),
                format="%.3e", key=f"m_gmax{v}",
            )  # fmt: skip
        ru = c3.number_input(
            "R_u, uncompensated resistance (Ω)", min_value=0.0,
            value=float(base["Ru"]), format="%.4g", key=f"m_Ru{v}",
            help="One R_u for the cell: the layer, the solution and C_dl all see E − i·R_u "
            "(solved with the rest, no iteration). Simulate charges a double layer only when "
            "the sidebar's Electrode group adds a capacitance.",
        )  # fmt: skip
        T = c3.number_input(
            "T, temperature (K)", *T_RANGE_K, value=float(base.get("T_K", 298.15)),
            key=f"m_T{v}", help="One T for the cell: the layer and the solution. " + T_HELP,
        )  # fmt: skip
        layer, problems = layer_from_table(couples_df, gamma, tau)
        law, values, pH = _law_form(layer if layer is not None else layer0, film, base, last, v)
        if layer is not None:
            layer = replace(apply_law(layer, law, values, pH), T_K=float(T))
        held = {"v": v, "film": film, "tau": float(tau_last if tau is None else tau),
                "couples": couples_df, "gamma": float(gamma), "gmax_on": bool(blocking),
                "gmax": float(gmax_last if gamma_max is None else gamma_max),
                "Ru": float(ru), "T_K": float(T), "exchanges": base["exchanges"],
                "dissolutions": base["dissolutions"], "order": base.get("order"),
                "law": law if not film else _held_law(base, last, v), "law_values": values,
                "pH": float(pH)}  # fmt: skip
        st.session_state[MIXED_HELD] = held

    sol = mechanism_builder("Mixed model: solution side (mechanism builder)",
                            empty_bulk_ok=True, prefix=SOL_PREFIX)  # fmt: skip

    with st.expander("Mixed model: exchanges", expanded=True):
        shown = layer if layer is not None else layer0
        # a square's states are Red, Ox, HRed, HOx (layers.SQUARE_NAMES), as mixed.validate
        square = law == "square" and not film
        n_states = 4 if square else len(shown.couples) + 1
        names = [s.name for s in sol.species] if sol is not None else []
        st.markdown(
            "**Exchanges** — surface state ⇌ dissolved species. k_ads empty or 0: pure "
            "release. Rates are finite (no isotherm at equilibrium in this step)."
            + (" Square scheme states: S0 Red, S1 Ox, S2 HRed, S3 HOx." if square else "")
            + (" A film only releases, at k_des·Γ_T0·x_j(1) from its outer face: leave "
               "k_ads empty." if film else "")
        )  # fmt: skip
        ex_df = st.data_editor(
            to_editor(_table_start(held, last, base, "exchanges", n_states), SCI_EXCHANGES),
            num_rows="dynamic",
            key=f"m_exchanges{v}_{n_states}",
            hide_index=True,
            column_config={
                "state": st.column_config.SelectboxColumn(
                    options=[f"S{j}" for j in range(n_states)]),
                "species": st.column_config.SelectboxColumn(options=names),
                "k_ads (M⁻¹ s⁻¹)": st.column_config.TextColumn(
                    help=f"Uptake rate constant, M⁻¹ s⁻¹; empty or 0: pure release. {SCI_HELP}"),
                "k_des (s⁻¹)": st.column_config.TextColumn(
                    help=f"Release rate constant, s⁻¹. Required. {SCI_HELP}"),
            },
        )  # fmt: skip
        ex_df = from_editor(ex_df, SCI_EXCHANGES)
        held["exchanges"] = ex_df
        exchanges, ex_problems = exchanges_from_table(ex_df)
        problems += ex_problems
        st.markdown(
            "**Dissolution of solid states** — a solid state dissolves into a dissolved "
            "species at r = k_dis·(S₀ − c(0)) (Noyes–Whitney), not in proportion to Γ: a "
            "solid has unit activity. It stops smoothly once the solid is gone; with "
            "*reprecipitate*, c(0) > S₀ grows it back (needs Γ_max off). Law *ksp*: a salt "
            "M Xν with the counter-ion fixed (buffer anion in excess), S₀ = Ksp/c_Xν. "
            "Numbered after the exchanges in the fit keys (X1, X2, …)."
            + (" In a film the state is one component of a mixed phase: it dissolves at "
               "k_dis·(S₀·x_j(1) − c(0)), x_j(1) its fraction at the outer face, and never "
               "reprecipitates." if film else "")
        )  # fmt: skip
        dis_df = st.data_editor(
            to_editor(_table_start(held, last, base, "dissolutions", n_states),
                      SCI_DISSOLUTIONS),
            num_rows="dynamic",
            key=f"m_dissolutions{v}_{n_states}",
            hide_index=True,
            column_config={
                "state": st.column_config.SelectboxColumn(
                    options=[f"S{j}" for j in range(n_states)]),
                "species": st.column_config.SelectboxColumn(options=names),
                "law": st.column_config.SelectboxColumn(
                    options=list(DISSOLUTION_KINDS), default="solubility",
                    help="solubility: give S₀; ksp: a salt, give Ksp, the counter-ion and ν"),
                "k_dis (cm/s)": st.column_config.TextColumn(
                    help=f"Dissolution rate constant (mass-transfer-like), cm/s. {SCI_HELP}"),
                "S₀ (mM)": st.column_config.TextColumn(
                    help=f"Solubility of the solid, mM (law solubility). {SCI_HELP}"),
                "Ksp (M^(1+ν))": st.column_config.TextColumn(
                    help=f"Solubility product of M Xν, M^(1+ν) (law ksp). {SCI_HELP}"),
                "counter-ion (mM)": st.column_config.TextColumn(
                    help=f"Concentration of the counter-ion X, held fixed, mM (law ksp). "
                    f"{SCI_HELP}"),
                "ν": st.column_config.NumberColumn(
                    min_value=1, max_value=6, step=1, help="X per M in the salt (law ksp); "
                    "empty: 1"),
                "reprecipitate": st.column_config.CheckboxColumn(
                    default=False, help="c(0) > S₀ grows the solid back (Γ_max off)"),
            },
        )  # fmt: skip
        dis_df = from_editor(dis_df, SCI_DISSOLUTIONS)
        held["dissolutions"] = dis_df
        dissolutions, dis_problems = dissolutions_from_table(dis_df)
        problems += dis_problems
        draft_dis, _ = dissolutions_from_table(dis_df, draft=True)
        order = base.get("order")
        draft_exchanges = merge_exchanges(exchanges, draft_dis, order)
        exchanges = merge_exchanges(exchanges, dissolutions, order)
        # the draft, complete or not, is what a switch to Text renders
        sol_draft = st.session_state.get(f"{SOL_PREFIX}builder_draft")
        if sol_draft is not None:
            sol_draft = replace(sol_draft, T_K=float(T))
        st.session_state[MIXED_DRAFT] = (
            MixedModel(sol_draft, layer, draft_exchanges, gamma_max, float(ru))
            if sol_draft is not None and layer is not None
            else None
        )
        if sol is None:
            st.info("Complete the solution side (mechanism builder above) first.")
            if MODEL_PROBLEM not in st.session_state:  # the builder names what it misses
                note_problem(["the solution side is incomplete"])
            return None
        if problems or layer is None:
            st.warning("; ".join(problems))
            note_problem(problems or ["the layer is incomplete"])
            return None
        layer = replace(layer, reference=dsp.model_reference())  # working reference
        model = MixedModel(replace(sol, T_K=float(T)), layer, exchanges, gamma_max, float(ru))
        try:
            model.validate()
        except ValueError as exc:
            st.warning(f"Mixed model not supported: {exc}")
            note_problem([f"mixed model not supported: {exc}"])
            return None
        st.success(f"Mixed model complete: {mixed.describe(model)['regime']}.")
        st.download_button(
            "Save mixed model (.yaml)",
            mixed_to_yaml(model),
            "mixed_model.yaml",
            "application/x-yaml",
        )
        return model


@st.cache_data(show_spinner="Simulating…", max_entries=16)
def simulate_mixed(
    model: MixedModel,
    electrode: Electrode,
    wave: Waveform,
    numerics: Numerics,
    cpe: tuple[float, float] | None = None,
    cell=None,
) -> mixed.MixedResult:
    """Cached mixed run (no C_dl): same inputs, same curves. `cpe` behind R_u and `cell`
    (an R_u law, R_p) go to the library."""
    return mixed.simulate(model, electrode, wave, numerics=numerics, cpe=cpe,
                          **cp.sim_kwargs(cell))  # fmt: skip


def result_frames(model: MixedModel, sim: mixed.MixedResult) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(curve, coverages): the currents with their two parts, and Γ_j(t) in mol/cm² (a
    film: its content per state, and the amount each exchange has released, X<j>).

    Behind R_u the solution's part is the total minus the layer's (mixed.simulate leaves it
    None there because, with a C_dl, the charging current through R_u cannot be told
    apart): with Simulate's capacitance in the library that part holds it too.
    """
    i_sol = sim.current_solution
    if i_sol is None:
        i_sol = sim.current - sim.current_surface
    curve = pd.DataFrame(
        {
            "time_s": sim.time,
            "potential_V": sim.potential,
            "current_A": sim.current,
            "current_layer_A": sim.current_surface,
            "current_solution_A": i_sol,
        }
    )
    if sim.potential_eff is not None:
        curve["potential_eff_V"] = sim.potential_eff
    for j in range(sim.gamma.shape[1]):
        curve[f"Gamma_S{j}_mol_cm2"] = sim.gamma[:, j] * MOL_M2_TO_MOL_CM2
    if sim.released is not None:  # a film: what each exchange has taken out
        for j in range(sim.released.shape[1]):
            curve[f"released_X{j + 1}_mol_cm2"] = sim.released[:, j] * MOL_M2_TO_MOL_CM2
    for name, c0 in sim.c_surface.items():
        curve[f"c0_{name}_mM"] = c0  # mol/m³ = mM
    cov = pd.DataFrame({"time_s": sim.time})
    for j in range(sim.gamma.shape[1]):
        cov[f"S{j}"] = sim.gamma[:, j] * MOL_M2_TO_MOL_CM2
    cov["ΣΓ"] = sim.gamma.sum(axis=1) * MOL_M2_TO_MOL_CM2
    return curve, cov


def coverage_chart(gam: pd.DataFrame) -> alt.Chart:
    """Surface coverages against time, one line per state; Γ in mol/cm² is where
    scientific ticks matter most (~1e-10)."""
    return (
        alt.Chart(gam)
        .mark_line()
        .encode(
            x=alt.X("time_s", title="t / s", **dsp.axis_kw(gam["time_s"])),
            y=alt.Y("Γ (mol/cm²)", **dsp.axis_kw(gam["Γ (mol/cm²)"])),
            color="state",
        )
        .properties(height=220)
        .interactive()
    )


def released_frame(sim: mixed.MixedResult) -> pd.DataFrame:
    """Released amount per exchange against time, long form (mol/cm²; a film only)."""
    rel = pd.DataFrame({"time_s": sim.time})
    for j in range(sim.released.shape[1]):
        rel[f"X{j + 1}"] = sim.released[:, j] * MOL_M2_TO_MOL_CM2
    return rel.melt("time_s", var_name="exchange", value_name="released (mol/cm²)")


def film_profile_frame(model: MixedModel, sim: mixed.MixedResult, k: int) -> pd.DataFrame:
    """The film's fractions x_j = Γ/Γ_T0 per state against ξ = x/d at output k, long form
    (Σ_j x_j < 1 near the outer face once material has left)."""
    g0 = model.surface.Gamma_mol_cm2 / MOL_M2_TO_MOL_CM2  # mol/m², the profiles' unit
    prof = pd.DataFrame({"ξ = x/d": sim.film_cells})
    for j in range(sim.film_profiles.shape[2]):
        prof[f"S{j}"] = sim.film_profiles[k, :, j] / g0
    return prof.melt("ξ = x/d", var_name="state", value_name="fraction")


def _line_chart(df: pd.DataFrame, x: str, y: str, color: str, height: int = 200) -> alt.Chart:
    """A plain line chart with the app's axis notation."""
    return (
        alt.Chart(df).mark_line()
        .encode(x=alt.X(x, **dsp.axis_kw(df[x])), y=alt.Y(y, **dsp.axis_kw(df[y])), color=color)
        .properties(height=height).interactive()
    )  # fmt: skip


def layer_charge_C(model: MixedModel, electrode: Electrode) -> float:
    """F·A₀·Γ_T, C: one electron per molecule of the starting layer, on the electrode's own
    area A₀ (a sphere's 4πr², not the planar default area_mm2)."""
    return surface.FARADAY * electrode.area_m2 * model.surface.Gamma_mol_cm2 * 1e4


def tab_simulate_mixed(model: MixedModel, electrode: Electrode, wave: Waveform) -> None:
    """Simulate a mixed model: total and partial currents, Γ(t), c(0, t), card, exports."""
    numerics = current_numerics(model)
    cell = cp.current()
    behind = cp.behind(model, cell)
    lib = cp.in_library(model, cell)  # the capacitance goes to the library (not added after)
    cap = capacitance_now(wave, behind)
    noise = noise_controls(curve_parameters(model, electrode, wave, cap, cell))
    if cp.error():  # the sidebar's cell group says why
        st.error(f"Nothing simulated: the cell resistance is refused ({cp.error()}).")
        return
    accuracy_note(model, numerics)  # interim: R_u = 0 only
    if not run_on_request("mixed", model, electrode, wave, numerics, cell, cap):
        return
    if wave.is_pulse:  # the datum against x (no Γ(t) between data)
        # the cell's law and R_p reach the pulse run too
        run = pulse_run_wave(wave)
        show_pulse(model, electrode, wave,
                   lambda w: simulate_mixed(model, electrode, w, numerics, None, cell),
                   numerics, noise, cell,
                   lambda n: simulate_mixed(model, electrode, run, n, None, cell))  # fmt: skip
        return
    try:
        wave.validate()
        sim = simulate_mixed(model, electrode, wave, numerics, library_cpe(cap, lib), cell)
    except (ValueError, RuntimeError) as exc:
        st.error(str(exc))
        return
    curve, cov = result_frames(model, sim)
    # the CPE (or C_dl) is one more part of the total; with the cell it is in
    # the library's
    curve = add_cpe(curve, wave, None if lib else cap)
    curve = add_sim_noise(curve, noise)  # on the total only; the parts stay clean
    names = {"current_A": "total", "current_layer_A": "layer",
             "current_solution_A": "solution", "cdl_A": "C_dl", "cpe_A": "CPE"}  # fmt: skip
    x = "time_s" if wave.technique == "CA" else "potential_V"  # a step: against t
    parts = curve.melt(
        id_vars=[x],
        value_vars=[k for k in names if k in curve],
        var_name="part",
        value_name="I_A",
    )
    parts["part"] = parts["part"].map(names)
    left, right = st.columns([3, 2])
    if sim.charge is not None:  # chronocoulometry: q(t) − q(0⁻) of the total
        curve["charge_C"] = sim.charge
        left.line_chart(curve, x="time_s", y="charge_C", x_label="t (s)", y_label="q (C)")
        left.caption(
            "Chronocoulometry: q(t) − q(0⁻) of the total current since the rest before the "
            "step; the currents below are sampled at the same times."
        )
    left.altair_chart(curve_chart(parts, x, "I_A", color="part"),
                      width="stretch")  # fmt: skip
    left.caption(
        "Total current and its two Faradaic parts: the layer's electron transfers and the "
        "solution's (a C_dl or CPE current, when the Electrode group adds one, is its own "
        "part). Exchanges carry no charge."
        + (" Behind R_u every part is driven by the same E − i·R_u." if behind else "")
        + (
            f" The {SIM_CAP_LABELS[cap.kind]} current is inside the total"
            # in_library is also R_p at R_u = 0, with no R_u to charge through
            + (", charged through R_u" if behind else ", beside R_p")
            + (
                ", and inside the solution part (the total minus the layer's)."
                if behind and sim.current_solution is None
                else "."
            )
            if lib and cap is not None
            else ""
        )
        + (
            " R_p's current E_eff/R_p is in the total, not in the parts."
            if cell is not None and math.isfinite(cell.R_p_ohm)
            else ""
        )
    )
    if "g_eff" in sim.metadata:  # the run's reached interaction
        left.caption("Reached by uptake: " + sim.metadata["g_eff"] + ".")
    gam = cov.melt("time_s", var_name="state", value_name="Γ (mol/cm²)")
    left.altair_chart(coverage_chart(gam), width="stretch")
    film = sim.released is not None
    if film:
        left.caption("Film content per state, Γ_T0·∫x_j dξ (ΣΓ falls as the film loses material).")
    if film and model.exchanges:  # a film beside a solution, without exchange, has none
        left.altair_chart(
            _line_chart(released_frame(sim), "time_s", "released (mol/cm²)", "exchange"),
            width="stretch",
        )
        left.caption(
            "Amount each exchange has taken out through the film's outer face (X1, X2, … as "
            "in the fit keys). Film content + released = Γ_T at the start."
        )
    with right:
        st.subheader("Film and solution" if film else "Layer and solution")
        g0, g1 = cov["ΣΓ"].iloc[0], cov["ΣΓ"].iloc[-1]
        st.metric("ΣΓ at the start (mol/cm²)", f"{g0:.4g}", f"end {g1:.4g}", delta_color="off")
        if wave.technique != "CA":
            q_layer = float(np.trapezoid(sim.current_surface, sim.time))
            st.metric("Net charge through the layer", dsp.fmt_si(q_layer, "C"))
        elif sim.charge is not None:
            st.metric("Charge at the step's end (total)", dsp.fmt_si(float(sim.charge[-1]), "C"))
        else:  # sampled currents miss what converts before t₁
            st.caption(
                "A step's currents are sampled at its output times: what the layer converts "
                "before the first one is not in them. Chronocoulometry gives the charge."
            )
        st.caption(
            f"For scale: one electron per molecule of the starting layer is "
            f"F·A·Γ_T = {dsp.fmt_si(layer_charge_C(model, electrode), 'C')}. A loss of "
            "ΣΓ from start to end is material released to the solution (or taken up from it)."
        )
        if model.Ru_ohm > 0 and sim.potential_eff is not None:
            drop = float(np.max(np.abs(sim.potential - sim.potential_eff)))
            st.caption(f"Largest ohmic drop |i·R_u| = {drop * 1e3:.3g} mV.")
        k = st.slider("Time index", 0, len(sim.time) - 1, len(sim.time) // 2, key="m_tidx")
        prof = pd.DataFrame({"x_um": sim.x * 1e6} | {s: c[k] for s, c in sim.profiles.items()})
        prof = prof.melt("x_um", var_name="species", value_name="c_mM")
        st.altair_chart(dsp.profile_chart(prof, height=200), width="stretch")
        if film and st.checkbox("Show the film's profiles", key="m_film_prof"):
            st.altair_chart(
                _line_chart(film_profile_frame(model, sim, k), "ξ = x/d", "fraction", "state"),
                width="stretch",
            )
            st.caption(
                "Fraction of each state across the film at the same time (ξ = 0 the "
                "electrode, 1 the outer face); their sum falls below 1 where material left."
            )
        st.caption(
            f"Concentration profiles at t = {sim.time[k]:.4g} s, E = {sim.potential[k]:.4g} V; "
            "Γ_j at that time: "
            + ", ".join(
                f"S{j} {sim.gamma[k, j] * MOL_M2_TO_MOL_CM2:.3g}" for j in range(sim.gamma.shape[1])
            )  # fmt: skip
            + " mol/cm²."
        )
        model_card(sim.metadata)  # a film: also its Damköhler number per exchange
    # the mixed tab's check, partial (the solution side refined; coverage says so)
    cpe_lib = library_cpe(cap, lib)
    checked = convergence_panel(
        model, electrode, wave, numerics, cpe_lib, cell,
        lambda n: simulate_mixed(model, electrode, wave, n, cpe_lib, cell),
    )  # fmt: skip
    man = provenance.manifest(
        model, electrode, wave, kind="simulation", numerics=numerics,
        display=dsp.display_record(current=dsp.si_scale(parts["I_A"])[0]),
        check=checked,
    )  # fmt: skip
    man |= cpe_record(cap, lib) | cp.record(cell) | noise_record(noise, curve)
    # a film's groups, the interaction reached by uptake (g_eff) and the
    # native core's note for a law or R_p (engine_note)
    for key in ("film_groups", "film_damkohler", "g_eff", "engine_note"):
        if key in sim.metadata:
            man[key] = provenance._finite_json(sim.metadata[key])
    c1, c2 = st.columns(2)
    c1.download_button("Curve (CSV)", curve_csv(curve, noise), "simulation.csv", "text/csv",
                       key="m_curve_csv")  # fmt: skip
    c2.download_button(
        "Manifest (JSON)",
        json.dumps(man, indent=2, ensure_ascii=False),
        "simulation_manifest.json",
        "application/json",
        key="m_manifest",
    )


__all__ = ["mixed_builder", "result_frames", "tab_simulate_mixed"]
