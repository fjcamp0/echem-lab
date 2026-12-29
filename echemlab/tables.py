"""
tables.py — a MechanismSpec as three editable tables, and back.

The app's mechanism builder shows species, electron transfers and chemical steps as
spreadsheet-like tables (st.data_editor). This module is the only place that knows
their column layout, so the round trip spec -> tables -> spec can be tested without
the interface.

Inputs:  MechanismSpec, or three DataFrames edited by the user.
Outputs: three DataFrames, or a MechanismSpec (not yet validated) plus a list of
         row-level problems found while reading the tables.

The tables are a draft the user is editing: any cell can be empty (None or NaN) or hold
something unusable at any moment. tables_to_spec() and describe() must never raise on such
a draft; they report it as a problem, and MechanismSpec.validate() decides what is missing.
"""

from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd

from .mechanism import (
    CHEMICAL_KINDS,
    SECOND_ORDER_KINDS,
    ChemicalStep,
    ElectronTransfer,
    MechanismSpec,
    SpeciesSpec,
)

SPECIES_COLS = ["name", "D (cm²/s)", "c bulk (mM)"]
# Electrode kinetics of each transfer, chosen explicitly; 1.0 had a
# 'reversible' checkbox and read an empty λ as Butler–Volmer, a value as Marcus.
NERNST, BV, MHC = "Nernstian", "Butler–Volmer", "Marcus–Hush–Chidsey"
ET_KINETICS = [NERNST, BV, MHC]
TRANSFER_COLS = ["ox", "red", "n", "H⁺", "pKa Ox", "pKa Red", "E⁰ (V)", "kinetics", "k⁰ (cm/s)",
                 "α", "λ (eV)"]  # fmt: skip
# Optional validity range of a transfer's linear pH dependence: warnings only.
PKA_COLS = ("pKa Ox", "pKa Red")
CHEM_COLS = ["kind", "reactants", "products", "k", "k_b (s⁻¹)", "pKa", "reacting form", "fast"]
KINDS = list(CHEMICAL_KINDS)
FORMS = ["any", "base", "acid", "cycle"]  # cycle: pKa derived from the square
FAST_NOTE = "   [fast: lumped as an equilibrium]"
# Units of a step's forward rate constant, by kind: first-order steps in s⁻¹; a step whose
# rate is a product of two concentrations (two reactants, 2 X, X + H⁺) in M⁻¹ s⁻¹. The
# backward constant of a reversible step is first order (B → A), s⁻¹.
K_UNITS = {
    "first_order": "s⁻¹",
    "reversible": "s⁻¹",
    "second_order": "M⁻¹ s⁻¹",
    "dimerization": "M⁻¹ s⁻¹",
    "disproportionation": "M⁻¹ s⁻¹",
    "protonation": "M⁻¹ s⁻¹",
}
KB_UNITS = "s⁻¹"
# k_b of a reversible second-order step: M^(1−p) s⁻¹, p its number of products
# counted with repetition (mechanism.ChemicalStep.kb): one product s⁻¹, two M⁻¹ s⁻¹
KB_UNITS_BY_PRODUCTS = {1: "s⁻¹", 2: "M⁻¹ s⁻¹"}
# The k_b cell of a second-order row that is reversible with k_b still to fill in: an empty
# cell there means one-way, so "missing" needs its own mark
KB_TO_FILL = "?"
MISSING, UNUSED, DERIVED = "required", "not used", "derived"
TABLE_SPECIES, TABLE_TRANSFERS, TABLE_CHEMISTRY = "Species", "Electron transfers", "Chemical steps"


# Rate constants and diffusion coefficients span decades: their cells are text columns that
# read scientific notation, because st.column_config.NumberColumn's editor drops the "e"
# (typing 1e-9 gave -19, a different number, silently). Small-range cells (n, α, E⁰, c, λ,
# pKa) stay number columns.
SCI_SPECIES = ("D (cm²/s)",)
SCI_TRANSFERS = ("k⁰ (cm/s)",)
SCI_CHEMISTRY = ("k", "k_b (s⁻¹)")
SCI_HELP = "Scientific notation is fine: 1e-9, 1.5E-9, 1,5e-9."
# One number as typed in a cell: digits with an optional decimal point or comma (the
# group's locale writes 1,5), then an optional exponent. Python's float() would also take
# "inf", "nan" and "1_000"; a cell holding those is junk to report, not a number.
# re.ASCII: \d would also take fullwidth and other Unicode digits.
_NUMBER = re.compile(r"[+-]?(?:\d+(?:[.,]\d*)?|[.,]\d+)(?:[eE][+-]?\d+)?", re.ASCII)


def parse_number(cell) -> float:
    """Float from a table cell as typed: '1e-9', '1E-9', '1.5e-9', '1,5e-9', ' 7 ', a
    number; NaN for an empty cell (None, NaN, pd.NA, blank text). Raises ValueError for text
    that is not one number (a thousands separator, '1e', 'inf', two signs...)."""
    if cell is None or isinstance(cell, bool) or isinstance(cell, np.bool_):
        if cell is None:
            return math.nan
        raise ValueError(f"not a number: {cell!r}")
    if isinstance(cell, str):
        text = cell.strip().replace("\u2212", "-")  # U+2212, the minus sign the app prints
        if not text:
            return math.nan
        if not _NUMBER.fullmatch(text):
            raise ValueError(f"not a number: {cell!r}")
        x = float(text.replace(",", "."))
        # 1e309 overflows to inf (k_s: reversible) and 1e-999 underflows to 0 (k_ads: pure
        # release): different numbers, so junk
        mantissa = re.split("[eE]", text)[0]
        if not math.isfinite(x) or (x == 0 and any(d in "123456789" for d in mantissa)):
            raise ValueError(f"out of range: {cell!r}")
        return x
    if pd.isna(cell):
        return math.nan
    try:
        return float(cell)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"not a number: {cell!r}") from exc


def _num(x) -> float:
    """Float from a table cell; empty cells become NaN ("to be filled in"), and so does junk,
    which _malformed() reports."""
    try:
        return parse_number(x)
    except ValueError:
        return math.nan


def sci_text(cell) -> str | None:
    """A number cell as the text a scientific-notation column shows: the shortest form that
    reads back as the same float ('1e-9', '7.6e-6', '0.01', '250'); None when empty; text
    that is not a number (a draft's junk) as it is, so it stays visible and reported."""
    if isinstance(cell, str):
        return cell
    try:
        x = parse_number(cell)
    except ValueError:
        return str(cell)
    if math.isnan(x):
        return None
    if not math.isfinite(x):
        return str(x)
    if x != 0 and not 1e-3 <= abs(x) < 1e4:
        return np.format_float_scientific(x, trim="-", exp_digits=1).replace("+", "")
    return np.format_float_positional(x, trim="-")


def to_editor(df: pd.DataFrame, cols: tuple[str, ...]) -> pd.DataFrame:
    """A copy of `df` whose columns `cols` hold text (sci_text), for text columns of an
    st.data_editor; the other columns are untouched."""
    out = df.copy()
    for col in cols:
        if col in out:
            out[col] = pd.Series([sci_text(v) for v in out[col]], index=out.index, dtype=object)
    return out


def from_editor(df: pd.DataFrame, cols: tuple[str, ...]) -> pd.DataFrame:
    """The edited table with columns `cols` back as numbers (NaN for empty): what sessions
    and the rest of the app keep. A cell that does not parse keeps its text, so the draft is
    not lost and the table's checks name it; such a column is then of dtype object."""
    out = df.copy()
    for col in cols:
        if col not in out:
            continue
        values = []
        for v in out[col]:
            try:
                values.append(parse_number(v))
            except ValueError:
                values.append(_text(v))
        clean = all(isinstance(v, float) for v in values)
        out[col] = pd.Series(values, index=out.index, dtype=float if clean else object)
    return out


def _canon(cell):
    """A cell for comparing two tables: empty is None, a number a float, text stripped."""
    if isinstance(cell, (bool, np.bool_)):
        return bool(cell)
    if isinstance(cell, str):
        return cell.strip() or None
    try:
        x = parse_number(cell)
    except ValueError:
        return str(cell)
    return None if math.isnan(x) else x


def same_tables(a: tuple[pd.DataFrame, ...], b: tuple[pd.DataFrame, ...]) -> bool:
    """True when two sets of builder tables hold the same cells (empty = empty, 1 = 1.0,
    '1e-9' = 1e-9), whatever their dtypes."""
    if len(a) != len(b):
        return False
    for x, y in zip(a, b, strict=True):
        if list(x.columns) != list(y.columns) or len(x) != len(y):
            return False
        rows_x = [[_canon(v) for v in row] for row in x.itertuples(index=False)]
        rows_y = [[_canon(v) for v in row] for row in y.itertuples(index=False)]
        if rows_x != rows_y:
            return False
    return True


def _zero(x) -> float:
    """Float where an empty cell means 0 (bulk concentrations)."""
    v = _num(x)
    return 0.0 if math.isnan(v) else v


def _flag(cell) -> bool:
    """Checkbox cell: empty (None, NaN, pd.NA) is unticked."""
    if cell is None or (not isinstance(cell, str) and pd.isna(cell)):
        return False
    return bool(cell)


def _text(cell) -> str:
    """Stripped text of a cell; empty (None, NaN, pd.NA) is "", never the string 'nan'."""
    if cell is None or (not isinstance(cell, str) and pd.isna(cell)):
        return ""
    return str(cell).strip()


def _whole(x) -> float:
    """A cell that must hold a whole number: its float, or NaN if it is empty, not finite
    or not whole (int() of inf would raise)."""
    v = _num(x)
    return v if math.isfinite(v) and v == int(v) else math.nan


def _malformed(tag: str, row: pd.Series, numbers: tuple[str, ...], flags: tuple[str, ...] = ()):
    """Problems of cells that are filled in but unusable: a number column holding text or a
    non-finite value, a checkbox holding anything but a truth value. Empty cells are not
    problems here (validate() names the missing ones); without this, junk read as empty
    and became a default (α 0.5, no H⁺, reversible) and inf passed validate()."""
    out = []
    for col in numbers:
        if col in row and _text(row[col]) and not math.isfinite(_num(row[col])):
            out.append(f"{tag}: {col} must be a finite number, not {_text(row[col])!r}")
    for col in flags:
        cell = row.get(col)
        if _text(cell) and not (isinstance(cell, (bool, np.bool_)) or cell in (0, 1)):
            out.append(f"{tag}: {col} must be ticked or not, not {_text(cell)!r}")
    return out


def _optional(cell) -> float | None:
    """An optional number cell (a pKa bound): its float, None when empty or unusable
    (_malformed reports the latter)."""
    v = _num(cell)
    return v if math.isfinite(v) else None


def with_pka_columns(transfers: pd.DataFrame) -> pd.DataFrame:
    """A transfers table with the pKa Ox / pKa Red columns (empty) after H⁺ when it has
    none: tables saved before the pKa columns existed (sessions) get them; the other
    columns stay as they are."""
    if all(c in transfers for c in PKA_COLS):
        return transfers
    out = transfers.copy()
    at = list(out.columns).index("H⁺") + 1 if "H⁺" in out else len(out.columns)
    for col in PKA_COLS:
        if col not in out:
            out.insert(at, col, pd.Series([math.nan] * len(out), index=out.index, dtype=float))
        at = list(out.columns).index(col) + 1
    return out


def proton_warnings(transfers: pd.DataFrame, pH: float | None) -> list[str]:
    """Transfers whose H⁺ cell is empty in a pH-dependent mechanism (`pH` set): empty is
    read as 0 protons, which an explicit 0 says on purpose. [] without a pH."""
    if pH is None:
        return []
    # Numbered as the spec's transfers (scheme, checklist, pH_range_warnings): blank rows,
    # which tables_to_spec drops, do not count.
    rows = _kept_rows(transfers, lambda r: _text(r["ox"]) or _text(r["red"]))
    return [
        f"H⁺ empty in ET{i} is taken as 0: no pH dependence"
        for i, r in enumerate(rows, 1)
        if not _text(r.get("H⁺"))
    ]


def kinetics_of(t: ElectronTransfer) -> str:
    """The kinetics column of a transfer: k⁰ None is Nernstian, a λ (even NaN, still to fill
    in) Marcus–Hush–Chidsey, anything else Butler–Volmer."""
    if t.k0_cm_s is None:
        return NERNST
    return MHC if t.lambda_eV is not None else BV


def _row_kinetics(r: pd.Series) -> str:
    """Kinetics of a table row: the 'kinetics' cell, or for a table laid out as in 1.0
    (a 'reversible' checkbox, λ empty = BV) what those cells meant then; "" if empty."""
    if "kinetics" in r:
        return _text(r["kinetics"])
    if "reversible" not in r or pd.isna(r["reversible"]) or _flag(r["reversible"]):
        return NERNST  # 1.0 read an empty checkbox as ticked
    return MHC if _text(r.get("λ (eV)")) else BV


def k_units(kind: str) -> tuple[str, str | None]:
    """Units of (k, k_b) for a step of this kind; k_b is None where the kind has none."""
    return K_UNITS.get(kind, "?"), KB_UNITS if kind == "reversible" else None


def kb_units_of(n_products: int) -> str:
    """Unit of a reversible second-order step's k_b, by its number of products."""
    return KB_UNITS_BY_PRODUCTS.get(n_products, "?")


def _kb_cell(kind: str, cell) -> float | None:
    """A chemistry row's k_b: required for a reversible step (empty is NaN, missing, as a
    file has it); optional on a second-order step, where a value makes the step
    reversible (k_b in M^(1−p) s⁻¹, units_table) and empty leaves it one-way; else None."""
    if kind == "reversible":
        return _num(cell)
    if kind in SECOND_ORDER_KINDS:
        return math.nan if _text(cell) == KB_TO_FILL else _optional(cell)
    return None


def _kb_text(c: ChemicalStep):
    """A step's k_b cell: KB_TO_FILL for a reversible second-order step whose k_b is still
    to fill in (an empty cell would read back as one-way), else k_b."""
    if c.kind in SECOND_ORDER_KINDS and c.kb is not None and math.isnan(c.kb):
        return KB_TO_FILL
    return c.kb


def _names(cell) -> tuple[str, ...]:
    """'A, B' -> ('A', 'B'); empty -> ()."""
    return tuple(p.strip() for p in _text(cell).split(",") if p.strip())


def _form(c: ChemicalStep) -> str:
    """Table 'reacting form' of a step: gate, 'cycle' for a derived pKa, or 'any'."""
    if c.kind == "protonation":
        return "cycle" if c.pKa is None else "any"
    return "any" if c.pKa is None else c.active_form


def spec_to_tables(spec: MechanismSpec) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Species, transfers and chemistry tables for st.data_editor."""
    species = pd.DataFrame(
        [[s.name, s.D_cm2_s, s.c_mM] for s in spec.species], columns=SPECIES_COLS
    )
    transfers = pd.DataFrame(
        [
            [
                t.ox,
                t.red,
                t.n,
                t.protons,
                t.pKa_ox,
                t.pKa_red,
                t.E0,
                kinetics_of(t),
                t.k0_cm_s,
                t.alpha,
                t.lambda_eV,
            ]  # fmt: skip
            for t in spec.transfers
        ],
        columns=TRANSFER_COLS,
    )
    chemistry = pd.DataFrame(
        [
            [c.kind, ", ".join(c.reactants), ", ".join(c.products), c.k, _kb_text(c), c.pKa,
             _form(c), c.fast]
            for c in spec.chemistry
        ],
        columns=CHEM_COLS,
    )  # fmt: skip
    return species, transfers, chemistry


def tables_to_spec(
    name: str,
    species: pd.DataFrame,
    transfers: pd.DataFrame,
    chemistry: pd.DataFrame,
    pH: float | None = None,
    pH_ref: float = 0.0,
    notes: str = "",
    Ru_ohm: float = 0.0,
) -> tuple[MechanismSpec, list[str]]:
    """Build a MechanismSpec from edited tables; returns it with row-level problems.

    Ru_ohm: the cell's uncompensated resistance (Ω), which has no table of its own: the
    builder passes the sidebar's value, so a mechanism loaded with R_u keeps it.
    """
    problems: list[str] = []
    sp_rows = [r for _, r in species.iterrows() if _text(r["name"])]
    for r in sp_rows:
        problems += _malformed(f"species {_text(r['name'])}", r, ("D (cm²/s)", "c bulk (mM)"))
        if _num(r["D (cm²/s)"]) <= 0:  # NaN (empty, junk) is reported elsewhere
            problems.append(f"species {_text(r['name'])}: D (cm²/s) must be > 0")
    sp = tuple(
        SpeciesSpec(_text(r["name"]), _num(r["D (cm²/s)"]), _zero(r["c bulk (mM)"]))
        for r in sp_rows
    )
    et = []
    for i, (_, r) in enumerate(transfers.iterrows(), 1):
        ox, red = _text(r["ox"]), _text(r["red"])
        if not ox and not red:
            continue
        if not ox or not red:
            problems.append(f"ET{i}: name both the oxidised and the reduced species")
        problems += _malformed(
            f"ET{i}",
            r,
            ("E⁰ (V)", "k⁰ (cm/s)", "α", "λ (eV)", *PKA_COLS),
            flags=("reversible",) if "reversible" in r else (),
        )
        kinetics = _row_kinetics(r)
        if kinetics not in ET_KINETICS:
            problems.append(f"ET{i}: choose the kinetics, one of {ET_KINETICS}")
            kinetics = NERNST  # a placeholder for the draft; the problem blocks the run
        # Nernstian: k⁰ and λ unused. BV: k⁰ and α required, λ unused. MHC: k⁰ and λ
        # required (an empty one is NaN, missing), α unused.
        k0 = None if kinetics == NERNST else _num(r["k⁰ (cm/s)"])
        if k0 is not None and k0 <= 0:
            problems.append(f"ET{i}: k⁰ (cm/s) must be > 0")
        lam = _num(r["λ (eV)"]) if kinetics == MHC and "λ (eV)" in r else None
        n = _whole(r["n"])
        if math.isnan(n) or n < 1:
            problems.append(f"ET{i}: n must be a whole number ≥ 1")
            n = 1
        h = _num(r["H⁺"])
        if not _text(r["H⁺"]):  # empty: no protons (junk text is reported below)
            h = 0.0
        elif math.isnan(_whole(h)) or h < 0:
            problems.append(f"ET{i}: H⁺ must be a whole number ≥ 0")
            h = 0.0
        alpha = _num(r["α"])
        if math.isnan(alpha) and kinetics != BV:  # unused: the dataclass default
            alpha = 0.5
        et.append(
            ElectronTransfer(
                ox=ox,
                red=red,
                E0=_num(r["E⁰ (V)"]),
                n=int(n),
                k0_cm_s=k0,
                alpha=alpha,
                protons=int(h),
                lambda_eV=lam,
                pKa_ox=_optional(r.get("pKa Ox")),  # tables saved before the pKa columns have none
                pKa_red=_optional(r.get("pKa Red")),
            )
        )
    ch = []
    for i, (_, r) in enumerate(chemistry.iterrows(), 1):
        kind = _text(r["kind"])
        if not kind:
            if _names(r["reactants"]) or _names(r["products"]):  # a row half filled in
                problems.append(f"C{i}: choose a kind from {KINDS}")
            continue
        if kind not in CHEMICAL_KINDS:
            problems.append(f"C{i}: choose a kind from {KINDS}")
            continue
        if not _names(r["reactants"]):
            problems.append(f"C{i}: name the reactant(s) of this {kind} step")
        numbers = ("k", "k_b (s⁻¹)", "pKa")
        if kind in SECOND_ORDER_KINDS and _text(r["k_b (s⁻¹)"]) == KB_TO_FILL:
            numbers = ("k", "pKa")  # reversible, k_b still to fill in (_kb_cell)
        problems += _malformed(f"C{i}", r, numbers, flags=("fast",))
        # "any": the step is not pH-gated. "base"/"acid": gated, and an empty pKa then
        # means "still to fill in", not "no gating".
        form = _text(r["reacting form"]) or "any"
        fast = _flag(r.get("fast"))  # lumped as an equilibrium (lumping.py)
        if kind == "protonation":
            # Not a gate: pKa belongs to the acid formed. Form "cycle" = derived from the
            # square; otherwise an empty pKa is still to fill in (NaN), so the two survive
            # the table round trip as different things.
            ch.append(
                ChemicalStep(
                    kind=kind,
                    reactants=_names(r["reactants"]),
                    products=_names(r["products"]),
                    k=_num(r["k"]),
                    pKa=None if form == "cycle" else _num(r["pKa"]),
                    fast=fast,
                )
            )
            continue
        if form == "cycle":
            problems.append(f"C{i}: reacting form 'cycle' applies to protonation steps only")
            form = "any"
        if form not in FORMS:
            problems.append(f"C{i}: reacting form must be one of {FORMS}")
            form = "any"
        ch.append(
            ChemicalStep(
                kind=kind,
                reactants=_names(r["reactants"]),
                products=_names(r["products"]),
                k=_num(r["k"]),
                kb=_kb_cell(kind, r["k_b (s⁻¹)"]),
                pKa=None if form == "any" else _num(r["pKa"]),
                active_form="base" if form == "any" else form,
                fast=fast,
            )
        )
    spec = MechanismSpec(
        name=name or "custom",
        species=sp,
        transfers=tuple(et),
        chemistry=tuple(ch),
        pH=pH,
        pH_ref=pH_ref,
        notes=notes,
        Ru_ohm=Ru_ohm,
    )
    return spec, problems


def _g(x, fmt: str = ".3g") -> str:
    """A number for a scheme or checklist line; None or NaN (still to fill in) reads '?', a
    non-number (a draft built by hand, a file not yet validated) as written; never raises."""
    if x is None:
        return "?"
    try:
        if math.isnan(x):
            return "?"
        return format(x, fmt)
    except (TypeError, ValueError):
        return str(x)


def describe(spec: MechanismSpec) -> list[str]:
    """One readable line per step, for the app to show the scheme being simulated.

    Runs on drafts too (before validate): an empty name or value reads '?', never an
    IndexError or 'nan'. Every rate constant carries its unit, from the step's kind.
    """
    lines = []
    g = _g
    for i, t in enumerate(spec.transfers, 1):
        h = f" + {t.protons} H⁺" if t.protons else ""
        kinetics = kinetics_of(t)
        if kinetics == NERNST:
            kin = "Nernstian"
        elif kinetics == MHC:
            kin = f"k⁰ = {g(t.k0_cm_s)} cm/s, Marcus–Hush–Chidsey λ = {g(t.lambda_eV, 'g')} eV"
        else:
            kin = f"k⁰ = {g(t.k0_cm_s)} cm/s, Butler–Volmer α = {g(t.alpha, 'g')}"
        ox, red = t.ox or "?", t.red or "?"
        lines.append(f"ET{i}: {ox} + {t.n} e⁻{h} ⇌ {red}   (E⁰ = {g(t.E0, '.3f')} V, {kin})")
    for i, c in enumerate(spec.chemistry, 1):
        unit, kb_unit = k_units(c.kind)
        if c.kind == "protonation":
            try:
                pKa = spec.cycle_pKa(i - 1)
            except TypeError:  # a partner E⁰ or pKa that is None, not NaN: underivable
                pKa = None
            src = " (from the square)" if c.pKa is None and pKa is not None else ""
            shown = "to fill in" if pKa is None else f"{g(pKa)}{src}"
            lines.append(
                f"C{i}: {', '.join(c.reactants) or '?'} + H⁺ ⇌ {', '.join(c.products) or '?'}   "
                f"(k = {g(c.k)} {unit}, pKa {shown}){FAST_NOTE if c.fast else ''}"
            )
            continue
        lhs = " + ".join(c.reactants) or "?"
        if c.kind in ("dimerization", "disproportionation"):  # 2 X → ...
            lhs = f"2 {c.reactants[0] if c.reactants else '?'}"
        rhs = " + ".join(c.products) or "(inactive)"
        two_way = c.kind in SECOND_ORDER_KINDS and c.kb is not None
        if two_way:
            kb_unit = kb_units_of(len(c.products))
        if kb_unit is not None:  # reversible: both directions, each with its unit
            rates = f"k_f = {g(c.k)} {unit}, k_b = {g(c.kb)} {kb_unit}"
        else:
            rates = f"k = {g(c.k)} {unit}"
        arrow = "⇌" if c.kind == "reversible" or two_way else "→"
        gate = f", only {c.active_form} form (pKa {g(c.pKa, 'g')})" if c.pKa is not None else ""
        fast = FAST_NOTE if c.fast else ""
        lines.append(f"C{i}: {lhs} {arrow} {rhs}   ({rates}{gate}){fast}")
    return lines


def units_table(chemistry: pd.DataFrame) -> pd.DataFrame:
    """Read-only units of each chemistry row's rate constants, from the row's kind as
    edited (st.data_editor cannot recompute a column of the table being edited)."""
    rows = []
    # Numbered as the steps of the spec (C1 = first row with a kind), as describe() and the
    # checklist number them, not by table position.
    kept = [r for _, r in chemistry.iterrows() if _text(r["kind"]) in CHEMICAL_KINDS]
    for i, r in enumerate(kept, 1):
        kind = _text(r["kind"])
        unit, kb_unit = k_units(kind)
        if kind == "reversible":
            k_col, kb_col = f"k_f: {unit}", f"k_b: {kb_unit}"
        elif kind == "protonation":
            k_col, kb_col = f"k: {unit} (by H⁺)", "— (from pKa)"
        elif kind in SECOND_ORDER_KINDS:  # a k_b makes the step reversible
            n_p = len(_names(r["products"]))
            kb_unit = kb_units_of(n_p) if n_p else "needs products"
            k_col, kb_col = f"k: {unit}", f"k_b: {kb_unit}, or empty (one-way)"
        else:
            k_col, kb_col = f"k: {unit}", "— (not used)"
        rows.append([f"C{i}", kind, k_col, kb_col])
    return pd.DataFrame(rows, columns=["step", "kind", "k", "k_b"])


# ---------------------------------------------------------------------- checklist
_KEY_TEXT = {"E0": "E⁰ (V)", "k0": "k⁰ (cm/s)", "alpha": "α", "lambda_eV": "λ (eV)",
             "kb": f"k_b ({KB_UNITS})", "pKa": "pKa"}  # fmt: skip


def _missing_item(spec: MechanismSpec, key: str) -> tuple[str, str]:
    """(table, readable line) for one key of MechanismSpec.missing()."""
    head, _, attr = key.partition(".")
    if head == "D":
        return TABLE_SPECIES, f"D of species {attr or '?'} (cm²/s) · {MISSING}"
    if head.startswith("ET"):
        i = int(head[2:])
        why = {"k0": kinetics_of(spec.transfers[i - 1]), "alpha": BV, "lambda_eV": MHC}
        note = f" for {why[attr]}" if attr in why else ""
        return TABLE_TRANSFERS, f"{head} · {_KEY_TEXT.get(attr, attr)} · {MISSING}{note}"
    i = int(head[1:])
    c = spec.chemistry[i - 1]
    if attr == "k":
        unit, kb_unit = k_units(c.kind)
        what = f"{'k_f' if kb_unit else 'k'} ({unit})"
    elif attr == "kb" and c.kind in SECOND_ORDER_KINDS:
        what = f"k_b ({kb_units_of(len(c.products))})"
    else:
        what = _KEY_TEXT.get(attr, attr)
    note = ""
    if attr == "pKa" and c.kind == "protonation" and c.pKa is None:
        note = ": no single square to derive it from"
    return TABLE_CHEMISTRY, f"{head} · {what} · {MISSING}{note}"


def _kept_rows(df: pd.DataFrame, keep) -> list[pd.Series]:
    """The rows tables_to_spec turns into steps, in order (blank and kindless rows go)."""
    return [r for _, r in df.iterrows() if keep(r)]


def checklist(
    spec: MechanismSpec, transfers: pd.DataFrame | None = None,
    chemistry: pd.DataFrame | None = None,
) -> dict[str, dict[str, list[str]]]:  # fmt: skip
    """What a blank cell means, step by step, for the builder.

    Returns {status: {table: [lines]}} for status MISSING (a value the run needs), UNUSED
    (a cell the step's kinetics or kind ignores, listed when it holds a value or, for a
    transfer, its kinetics' whole set) and DERIVED (a pKa that follows from its square).
    With the edited tables, a filled cell that will be ignored is named with its value.
    """
    out: dict[str, dict[str, list[str]]] = {MISSING: {}, UNUSED: {}, DERIVED: {}}

    def add(status: str, table: str, line: str) -> None:
        out[status].setdefault(table, []).append(line)

    for key in spec.missing():
        add(MISSING, *_missing_item(spec, key))

    et_rows = (
        _kept_rows(transfers, lambda r: _text(r["ox"]) or _text(r["red"]))
        if transfers is not None
        else []
    )
    for i, t in enumerate(spec.transfers, 1):
        kinetics = kinetics_of(t)
        unused = {NERNST: ["k⁰ (cm/s)", "α", "λ (eV)"], BV: ["λ (eV)"], MHC: ["α"]}[kinetics]
        r = et_rows[i - 1] if i <= len(et_rows) else None
        shown = []
        for col in unused:
            value = _text(r[col]) if r is not None and col in r else ""
            shown.append(f"{col} = {value}" if value else col)
        add(UNUSED, TABLE_TRANSFERS, f"ET{i} · {kinetics}: {', '.join(shown)} {UNUSED}")

    ch_rows = (
        _kept_rows(chemistry, lambda r: _text(r["kind"]) in CHEMICAL_KINDS)
        if chemistry is not None
        else []
    )
    for i, c in enumerate(spec.chemistry, 1):
        r = ch_rows[i - 1] if i <= len(ch_rows) else None
        ignored = []
        # a k_b is used by a reversible step and by a second-order one
        kb_used = c.kind == "reversible" or c.kind in SECOND_ORDER_KINDS
        if r is not None and not kb_used and _text(r["k_b (s⁻¹)"]):
            ignored.append(f"k_b = {_text(r['k_b (s⁻¹)'])}")
        form = _text(r["reacting form"]) if r is not None else ""
        if r is not None and c.kind != "protonation" and form in ("", "any"):
            if _text(r["pKa"]):
                ignored.append(f"pKa = {_text(r['pKa'])} (reacting form 'any')")
        if ignored:
            add(UNUSED, TABLE_CHEMISTRY, f"C{i} · {c.kind}: {', '.join(ignored)} {UNUSED}")
        if c.kind == "protonation" and c.pKa is None:
            try:
                pKa = spec.cycle_pKa(i - 1)
            except TypeError:
                pKa = None
            if pKa is not None:
                value = _g(pKa)
                tail = f" = {value}" if value != "?" else ", once its E⁰ values and pKa are in"
                add(DERIVED, TABLE_CHEMISTRY, f"C{i} · pKa · {DERIVED} from the square{tail}")
    return out
