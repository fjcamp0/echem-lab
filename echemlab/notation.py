"""
notation.py — a mechanism written as text, one reaction per line, and back.

DigiSim/KISSA-style entry: the text carries the structure (species, phases, electron
transfers, chemical steps, exchanges); every number lives in a list of variables the text
generates, so values survive editing the text. The model built is one of the three the
app already stores (MechanismSpec, SurfaceModel, MixedModel): files, fit.yaml, sessions
and manifests are unchanged.

Syntax, one reaction per line, comments after '#':
- terms separated by ' + ' (spaces around the plus; a trailing '+' is a charge: Med2+);
  electrons 'e' (also 'e-', 'e⁻'), protons 'H+' ('H⁺'), stoichiometry '2 B' or '2B';
- '=' for every step. Electron transfers may be written either way (A + e = B or
  B = A + e): the side with the electrons is the oxidised one, and its protons
  (Ox + m H⁺ + n e⁻ = Red) are the transfer's H⁺;
- chemical steps in solution, kind from the stoichiometry: A = B reversible (k, k_b;
  '[irreversible]' makes it first order), A = (nothing) first order, A + B = C second
  order (also A + B = C + D and A + C = 2 B), 2 A = A2 (or 2 A =) dimerization,
  2 B = A + C disproportionation, base + H+ = acid protonation (k, pKa; '[cycle]'
  derives the pKa from its square); a second-order step is one-way unless marked
  '[reversible]' (k_f, k_b; k_b in M^(1−p) s⁻¹, p the number of products);
- optional attributes in brackets at the end of a line: [irreversible], [reversible]
  (second-order steps), [fast] (reversible and protonation steps, lumped), [base] /
  [acid] (the form that reacts, gated by a pKa), [cycle];
- phases as a suffix: none, '(sol)' or '(aq)' dissolved; '(ads)' adsorbed monolayer;
  '(film)' thick film with diffusional charge transport (surface.py's finite film, Aoki
  1983 / Andrieux–Savéant 1980); '(solid)' is reserved (solid deposits reacting by ion
  insertion with nucleation and growth, e.g. Med microcrystals, are not modelled) and
  refused, as is the ambiguous '(s)';
- X(ads) = Y(sol) is a Langmuir exchange (k_ads, k_des) of the mixed model;
  X(ads) = Y(sol) [solubility] is the dissolution of a solid surface state limited by its
  solubility (k_dis, S₀), [ksp] that of a salt (k_dis, Ksp, the counter-ion's
  concentration, ν) (mixed.Dissolution);
- X(film) = Y(sol), with or without [solubility]/[ksp], is the same through a finite
  film's outer face (mixed.FilmBlock): a release (k_des only, no uptake into a
  film), or a dissolution at the state's fraction (no reprecipitation).

The model kind follows from the phases: all dissolved → solution; all (ads) or all (film)
→ surface (Langmuir chain, the 1e⁻/1H⁺ square, or the finite film); dissolved with (ads)
or (film) → mixed (a Langmuir layer, or a finite film losing material). What a
model cannot do yet is refused with the line and the reason, never approximated (the
limits are those of MechanismSpec.problems, SurfaceModel.validate and MixedModel.validate,
which are also run on a placeholder model as a safety net).

Design decisions: values never
change structure, so a one-way A = B is marked in the text ([irreversible]) rather than
inferred from an empty k_b; the film offers Γ_T and τ = d²/D_ct, the quantities the model
holds (the d, D_ct calculator stays in the form); values are keyed by reaction identity
(phases, roles, stoichiometry), not by position, so inserting a line keeps them; renamed
species are only flagged as candidates for the interface to confirm.

Inputs:  text; or a MechanismSpec / SurfaceModel / MixedModel to render.
Outputs: Parsed (Scheme or line-numbered errors), Variable rows, models, text.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace

import numpy as np

from .mechanism import ChemicalStep, ElectronTransfer, MechanismSpec, SpeciesSpec
from .mixed import Dissolution, Exchange, MixedModel
from .surface import SurfaceCouple, SurfaceModel, SurfaceSquare
from .tables import BV, ET_KINETICS, K_UNITS, KB_UNITS, MHC, NERNST, kb_units_of, kinetics_of

SOL, ADS, FILM = "sol", "ads", "film"
SOLUTION, SURFACE, MIXED = "solution", "surface", "mixed"
# Surface regimes a text can give (the form's regimes; Frumkin and dispersion are form
# options on a one-couple / any Langmuir layer, not text).
LAYER, FILM_REGIME, SQUARE = "layer", "film", "square"
PHASE_SUFFIX = {"sol": SOL, "aq": SOL, "ads": ADS, "film": FILM}
SOLID_MESSAGE = (
    "(solid) is reserved: solid deposits reacting by ion insertion with nucleation and "
    "growth (e.g. Med microcrystals) are not modelled yet; write (ads) only for an "
    "adsorbed monolayer"
)
ELECTRONS = {"e", "e-", "e⁻"}
PROTONS = {"H+", "H⁺"}
ATTRIBUTES = (
    "irreversible", "reversible", "fast", "base", "acid", "cycle", "solubility", "ksp"
)  # fmt: skip
# Kinds a [reversible] attribute applies to (k_b on a second-order step; A = B is
# reversible unless [irreversible])
SECOND_ORDER_TEXT_KINDS = ("second_order", "dimerization", "disproportionation")
# Exchange laws: a Langmuir exchange (no attribute) or a dissolution (mixed.Dissolution).
LANGMUIR = "langmuir"
DISSOLUTION_LAWS = ("solubility", "ksp")
# The reprecipitation choice of a dissolution (mixed.Dissolution.reprecipitate).
REPRECIPITATE = ("no", "yes")
MIXED_KINETICS = (NERNST, BV)  # a mixed film, the square: Butler–Volmer (or Nernstian)
# the finite film: Nernstian, or a rate law at the electrode/film boundary
FILM_KINETICS = (NERNST, BV, MHC)
NAMELESS = "∅"  # an empty side in a reaction key

_ATTR = re.compile(r"\[([^\[\]]*)\]\s*$")
_TERM = re.compile(r"^(\d+)?\s*([^\s()]+?)\s*(?:\(\s*([^()]*?)\s*\))?$")
# A name starts with a letter; '+'/'-' only as a trailing charge, so 'A+B' is not a name.
_NAME = re.compile(r"^[^\W\d_][\w'•·^]*[+\-⁺⁻]*$")


# ---------------------------------------------------------------------------- results
@dataclass(frozen=True)
class NotationError:
    """A problem of the text, with the line(s) it is on (none: the text as a whole)."""

    lines: tuple[int, ...]
    message: str

    def __str__(self) -> str:
        if not self.lines:
            return self.message
        word = "line" if len(self.lines) == 1 else "lines"
        return f"{word} {', '.join(map(str, self.lines))}: {self.message}"


@dataclass(frozen=True)
class Transfer:
    """ox + n e⁻ (+ m H⁺) = red, both in one phase (sol: a transfer; ads/film: a couple)."""

    line: int
    ox: str
    red: str
    n: int = 1
    protons: int = 0
    phase: str = SOL


@dataclass(frozen=True)
class Step:
    """A chemical step: in solution any kind; on the surface a protonation of the square."""

    line: int
    kind: str
    reactants: tuple[str, ...]
    products: tuple[str, ...] = ()
    form: str = "any"  # any, base, acid (gated), cycle (protonation pKa derived)
    fast: bool = False
    phase: str = SOL
    reversible: bool = False  # a second-order step with a k_b ([reversible])


@dataclass(frozen=True)
class ExchangeLine:
    """X(ads) = Y(sol): surface state X exchanges with dissolved species Y (law: LANGMUIR,
    or a dissolution, 'solubility' or 'ksp'); X(film) = Y(sol) through a film's outer face."""

    line: int
    state: str
    species: str
    law: str = LANGMUIR
    phase: str = "ads"  # ADS, or FILM


@dataclass(frozen=True)
class Scheme:
    """The structure a text describes; values are separate (variables, build)."""

    kind: str  # SOLUTION, SURFACE or MIXED
    regime: str = ""  # surface: LAYER, FILM_REGIME or SQUARE
    species: tuple[str, ...] = ()  # dissolved, in order of first appearance
    states: tuple[str, ...] = ()  # surface states: chain S0..Sk, then a square's HRed, HOx
    transfers: tuple[Transfer, ...] = ()  # in solution, text order (ET1, ET2, ...)
    steps: tuple[Step, ...] = ()  # in solution, text order (C1, C2, ...)
    couples: tuple[Transfer, ...] = ()  # surface chain, couple j oxidises S(j-1) to Sj
    square: tuple[Transfer, Step, Step] | None = None  # HOx/HRed; Ox→HOx; Red→HRed
    exchanges: tuple[ExchangeLine, ...] = ()


@dataclass(frozen=True)
class Parsed:
    """A parse: the scheme, or None with every error found (all lines are read)."""

    scheme: Scheme | None
    errors: tuple[NotationError, ...] = ()

    @property
    def ok(self) -> bool:
        """True when the text describes a model this version can build."""
        return self.scheme is not None and not self.errors


@dataclass(frozen=True)
class Variable:
    """One value a text asks for: its key, label, unit, phase and what it belongs to."""

    key: str
    label: str
    unit: str
    phase: str  # SOL, ADS, FILM
    owner: str  # what it belongs to, readable: "A", "ET1 A/B", "C1 B → C", "layer"...
    optional: bool = False  # empty is a valid answer (no bound, pure release, Henry)
    choices: tuple[str, ...] = ()  # a choice (kinetics), not a number
    default: object = math.nan  # what a new variable starts from


@dataclass(frozen=True)
class Built:
    """A model built from a scheme and values (a draft: NaN where values are missing)."""

    model: MechanismSpec | SurfaceModel | MixedModel | None
    problems: tuple[str, ...] = ()  # values that cannot be read (junk, a bad choice)
    notes: tuple[str, ...] = ()  # form settings of the previous model left out


@dataclass(frozen=True)
class Rename:
    """A species that disappeared while another appeared in the same phase."""

    old: str
    new: str
    phase: str
    same_role: bool  # it takes part in the same reactions once renamed


@dataclass(frozen=True)
class CarryOver:
    """Values for a new text from the old ones: persist, new (default), removed, renames."""

    values: dict
    kept: tuple[str, ...]
    new: tuple[str, ...]
    removed: dict
    renames: tuple[Rename, ...]
    changed: tuple[str, ...] = ()  # transfers whose n or H⁺ changed: values kept, check them


@dataclass(frozen=True)
class Rendered:
    """A model as text, its scheme and its values (from_model)."""

    text: str
    scheme: Scheme
    values: dict
    notes: tuple[str, ...] = field(default=())
    # Not empty: the text cannot express this model (a name with a space or '/', a step
    # the notation has no form for): keep it in the tables.
    problems: tuple[str, ...] = field(default=())


# ---------------------------------------------------------------------------- parsing
@dataclass(frozen=True)
class _Term:
    coef: int
    name: str  # "e" and "H+" for the reservoirs
    phase: str  # "" for e and H+


def _terms(side: str, line: int, errors: list) -> list[_Term] | None:
    """Terms of one side of a reaction, or None (errors appended)."""
    tokens = side.split()
    if not tokens:
        return []
    groups: list[list[str]] = [[]]
    for tok in tokens:
        if tok == "+":
            groups.append([])
        else:
            groups[-1].append(tok)
    out, ok = [], True
    for g in groups:
        if not g:
            errors.append(NotationError((line,), "a '+' with nothing on one side of it"))
            ok = False
            continue
        text = " ".join(g)
        m = _TERM.match(text)
        if m is None:
            errors.append(NotationError((line,), f"cannot read {text!r}"))
            ok = False
            continue
        if m.group(1) and len(m.group(1)) > 3:  # int() of thousands of digits raises
            errors.append(NotationError((line,), f"stoichiometry {m.group(1)[:8]}… is too large"))
            ok = False
            continue
        coef = int(m.group(1)) if m.group(1) else 1
        name, suffix = m.group(2), m.group(3)
        if name in ELECTRONS or name in PROTONS:
            if suffix is not None:
                errors.append(NotationError((line,), f"{name} takes no phase"))
                ok = False
                continue
            out.append(_Term(coef, "e" if name in ELECTRONS else "H+", ""))
            continue
        if not _NAME.match(name):
            errors.append(
                NotationError(
                    (line,),
                    f"{name!r} is not a species name: names start with a letter, have "
                    "no spaces or parentheses, and a '+' or '-' only as a trailing charge; "
                    "separate terms with ' + '",
                )
            )
            ok = False
            continue
        phase = SOL
        if suffix is not None:
            low = suffix.lower()
            if low == "solid":
                errors.append(NotationError((line,), SOLID_MESSAGE))
                ok = False
                continue
            if low not in PHASE_SUFFIX:
                hint = " ((s) is ambiguous: solid or surface)" if low == "s" else ""
                errors.append(
                    NotationError(
                        (line,), f"unknown phase ({suffix}){hint}: use (sol), (ads) or (film)"
                    )
                )
                ok = False
                continue
            phase = PHASE_SUFFIX[low]
        if coef < 1:
            errors.append(NotationError((line,), f"stoichiometry of {name} must be ≥ 1"))
            ok = False
            continue
        out.append(_Term(coef, name, phase))
    return out if ok else None


def _attributes(raw: str, line: int, errors: list) -> set[str] | None:
    """The bracketed attributes of a line, or None (errors appended)."""
    attrs = {a.strip().lower() for a in raw.split(",") if a.strip()}
    bad = sorted(attrs - set(ATTRIBUTES))
    if bad:
        errors.append(
            NotationError(
                (line,), f"unknown attribute {', '.join(bad)}: use {', '.join(ATTRIBUTES)}"
            )
        )
        return None
    if {"base", "acid"} <= attrs:
        errors.append(NotationError((line,), "a step reacts by its base or its acid form"))
        return None
    return attrs


def _split_counts(terms: list[_Term]) -> tuple[int, int, list[_Term]]:
    """Electrons, protons and the species terms of one side."""
    e = sum(t.coef for t in terms if t.name == "e")
    h = sum(t.coef for t in terms if t.name == "H+")
    return e, h, [t for t in terms if t.name not in ("e", "H+")]


def _line_item(no: int, body: str, errors: list):
    """One line as (Transfer, Step or ExchangeLine, dissolved names as written); None if it
    is not one (errors appended)."""
    attrs: set[str] = set()
    m = _ATTR.search(body)
    if m:
        got = _attributes(m.group(1), no, errors)
        if got is None:
            return None
        attrs, body = got, body[: m.start()]
    if "[" in body or "]" in body:
        errors.append(NotationError((no,), "attributes go in one [...] at the end of the line"))
        return None
    if "->" in body or "⇌" in body or "<=>" in body or "→" in body:
        errors.append(
            NotationError(
                (no,), "write every step with '=' (mark a one-way A = B with [irreversible])"
            )
        )
        return None
    if body.count("=") == 0:
        errors.append(NotationError((no,), "no '='"))
        return None
    if body.count("=") > 1:
        errors.append(NotationError((no,), "more than one '='"))
        return None
    left, right = body.split("=")
    n_err = len(errors)
    lhs, rhs = _terms(left, no, errors), _terms(right, no, errors)
    if lhs is None or rhs is None or len(errors) > n_err:
        return None
    if not lhs:
        errors.append(NotationError((no,), "nothing on the left of '='"))
        return None
    for side in (lhs, rhs):
        names = [t.name for t in side if t.name not in ("e", "H+")]
        if len(set(names)) != len(names):
            errors.append(NotationError((no,), "a species twice on one side: write 2 A"))
            return None
    e_l, h_l, sp_l = _split_counts(lhs)
    e_r, h_r, sp_r = _split_counts(rhs)
    if e_l or e_r:
        item = _transfer(no, attrs, (e_l, h_l, sp_l), (e_r, h_r, sp_r), errors)
    elif h_l or h_r:
        item = _protonation(no, attrs, (h_l, sp_l), (h_r, sp_r), errors)
    else:
        item = _step_or_exchange(no, attrs, sp_l, sp_r, errors)
    # dissolved species in the order written: their first appearance fixes the table order
    written = tuple(t.name for t in (*sp_l, *sp_r) if t.phase == SOL)
    return None if item is None else (item, written)


def _transfer(no: int, attrs: set, left, right, errors: list) -> Transfer | None:
    """An electron transfer line: the side with the electrons is the oxidised form."""
    if left[0] and right[0]:
        errors.append(NotationError((no,), "electrons on both sides of '='"))
        return None
    (n, h_ox, ox_side), (_, h_red, red_side) = (left, right) if left[0] else (right, left)
    if attrs:
        errors.append(
            NotationError(
                (no,), f"an electron transfer takes no attribute ({', '.join(sorted(attrs))})"
            )
        )
        return None
    if h_red:
        errors.append(
            NotationError((no,), "H⁺ goes on the side of the electrons: Ox + m H+ + n e = Red")
        )
        return None
    if len(ox_side) != 1 or len(red_side) != 1:
        errors.append(
            NotationError(
                (no,),
                "an electron transfer joins one oxidised and one reduced species (Ox + n e = Red)",
            )
        )
        return None
    ox, red = ox_side[0], red_side[0]
    if ox.coef != 1 or red.coef != 1:
        errors.append(
            NotationError((no,), "no stoichiometry on the species of a transfer: put it on e (2 e)")
        )
        return None
    if ox.name == red.name and ox.phase == red.phase:
        errors.append(NotationError((no,), "the oxidised and reduced species must differ"))
        return None
    if ox.phase != red.phase:
        errors.append(
            NotationError(
                (no,),
                f"an electron transfer stays in one phase ({ox.name}({ox.phase}), "
                f"{red.name}({red.phase})): write the couple in one phase and an exchange, "
                "e.g. X(ads) = X+(ads) + e and X+(ads) = X+(sol)",
            )
        )
        return None
    return Transfer(no, ox.name, red.name, n, h_ox, ox.phase)


def _protonation(no: int, attrs: set, left, right, errors: list) -> Step | None:
    """base + H⁺ = acid (no electrons)."""
    usage = "a protonation is base + H+ = acid"
    if left[0] and right[0]:
        errors.append(NotationError((no,), f"H⁺ on both sides: {usage}"))
        return None
    (h, base_side), (_, acid_side) = (left, right) if left[0] else (right, left)
    if not left[0]:
        errors.append(NotationError((no,), f"write the protonation forwards: {usage}"))
        return None
    if h != 1 or len(base_side) != 1 or len(acid_side) != 1:
        errors.append(NotationError((no,), f"{usage}, one proton"))
        return None
    base, acid = base_side[0], acid_side[0]
    if base.coef != 1 or acid.coef != 1 or base.phase != acid.phase:
        errors.append(NotationError((no,), f"{usage}, both in one phase"))
        return None
    if base.name == acid.name:
        errors.append(NotationError((no,), "base and acid must differ"))
        return None
    bad = sorted(attrs - {"cycle", "fast"})
    if bad:
        errors.append(
            NotationError((no,), f"a protonation takes [cycle] or [fast], not {', '.join(bad)}")
        )
        return None
    form = "cycle" if "cycle" in attrs else "any"
    return Step(no, "protonation", (base.name,), (acid.name,), form, "fast" in attrs, base.phase)


def _step_or_exchange(no: int, attrs: set, lhs: list, rhs: list, errors: list):
    """A chemical step between dissolved species, or an exchange X(ads) = Y(sol) (or
    X(film) = Y(sol))."""
    phases = {t.phase for t in (*lhs, *rhs)}
    laws = attrs & set(DISSOLUTION_LAWS)
    if len(phases) > 1:
        pair = phases in ({SOL, ADS}, {SOL, FILM})
        if (len(lhs), len(rhs)) == (1, 1) and pair and attrs == laws:
            if len(laws) > 1:
                errors.append(NotationError((no,), "an exchange is [solubility] or [ksp]"))
                return None
            if lhs[0].coef == 1 and rhs[0].coef == 1:
                state, sp = (lhs[0], rhs[0]) if lhs[0].phase != SOL else (rhs[0], lhs[0])
                law = laws.pop() if laws else LANGMUIR
                return ExchangeLine(no, state.name, sp.name, law, state.phase)
        msg = (
            "an exchange is one surface and one dissolved species, X(ads) = Y(sol) or "
            "X(film) = Y(sol), without attributes but [solubility] or [ksp]; other steps "
            "stay in one phase"
        )
        errors.append(NotationError((no,), msg))
        return None
    if laws:
        errors.append(
            NotationError(
                (no,),
                f"[{', '.join(sorted(laws))}] is for an exchange X(ads) = Y(sol) (a solid "
                "surface state dissolving), not for a step in one phase",
            )
        )
        return None
    phase = phases.pop()
    if phase != SOL:
        errors.append(
            NotationError(
                (no,),
                "chemical steps between surface species are not modelled (the surface "
                "takes the 1e⁻/1H⁺ square scheme only)",
            )
        )
        return None
    kind = _kind(lhs, rhs, attrs)
    if kind is None:
        errors.append(
            NotationError(
                (no,),
                "not a supported step: use A = B, A =, A + B = C (or C + D, or 2 C), "
                "2 A = A2 (or 2 A =), 2 B = A + C, or base + H+ = acid",
            )
        )
        return None
    if "cycle" in attrs:
        errors.append(NotationError((no,), "[cycle] is for protonation steps"))
        return None
    reversible = "reversible" in attrs
    if reversible and (kind not in SECOND_ORDER_TEXT_KINDS or "irreversible" in attrs):
        errors.append(
            NotationError(
                (no,),
                "[reversible] is for second-order steps (A + B = C, 2 A = A2, 2 B = A + C); "
                "A = B is reversible unless [irreversible]",
            )
        )
        return None
    if reversible and not rhs:
        errors.append(NotationError((no,), "a [reversible] step needs its products"))
        return None
    if "fast" in attrs and kind != "reversible":
        # a fast second-order equilibrium does not lump; it runs as algebraic rows, which
        # the text's safety net (lumped) does not check: library models only
        errors.append(
            NotationError((no,), "only reversible (A = B) and protonation steps can be [fast]")
        )
        return None
    form = "base" if "base" in attrs else "acid" if "acid" in attrs else "any"
    reactants = tuple(t.name for t in lhs)
    # A + C = 2 B: the product counted with its stoichiometry, as ChemicalStep holds it
    products = tuple(t.name for t in rhs for _ in range(t.coef))
    return Step(no, kind, reactants, products, form, "fast" in attrs, reversible=reversible)


def _kind(lhs: list, rhs: list, attrs: set) -> str | None:
    """Chemical kind from the stoichiometry (and [irreversible] for A = B). A + B takes up to
    two products counted with their stoichiometry (C + D, 2 C); other kinds take
    products with coefficient 1."""
    coefs_l = [t.coef for t in lhs]
    if coefs_l == [1, 1] and sum(t.coef for t in rhs) <= 2:
        return "second_order"
    if any(t.coef != 1 for t in rhs):
        return None
    if coefs_l == [1]:
        if not rhs:
            return "first_order"
        if len(rhs) == 1:
            return "first_order" if "irreversible" in attrs else "reversible"
        return None
    if coefs_l == [2]:
        if len(rhs) <= 1:
            return "dimerization"
        if len(rhs) == 2:
            return "disproportionation"
    return None


def parse(text: str) -> Parsed:
    """Read a text: the scheme it describes, or every error with its line number."""
    errors: list[NotationError] = []
    items, species = [], []
    for no, raw in enumerate((text or "").splitlines(), 1):
        body = raw.split("#", 1)[0].strip()
        if not body:
            continue
        got = _line_item(no, body, errors)
        if got is not None:
            items.append(got[0])
            species += [n for n in got[1] if n not in species]
    if errors:
        return Parsed(None, tuple(errors))
    if not items:
        return Parsed(None, (NotationError((), "write at least one reaction"),))
    scheme = _assemble(items, tuple(species), errors)
    if scheme is not None and not errors:
        errors += _safety_net(scheme)
    if errors:
        return Parsed(None, tuple(errors))
    return Parsed(scheme)


def _duplicates(items, ident, what: str) -> list[NotationError]:
    """Lines that repeat a reaction (same identity)."""
    seen: dict = {}
    for it in items:
        seen.setdefault(ident(it), []).append(it.line)
    return [
        NotationError(tuple(ls), f"the same {what} twice") for ls in seen.values() if len(ls) > 1
    ]


def _assemble(items: list, species: tuple[str, ...], errors: list) -> Scheme | None:
    """The scheme of the parsed lines: model kind from the phases, then its limits."""
    transfers = [i for i in items if isinstance(i, Transfer) and i.phase == SOL]
    couples = [i for i in items if isinstance(i, Transfer) and i.phase != SOL]
    steps = [i for i in items if isinstance(i, Step) and i.phase == SOL]
    surf_steps = [i for i in items if isinstance(i, Step) and i.phase != SOL]
    exchanges = [i for i in items if isinstance(i, ExchangeLine)]
    errors += _duplicates(transfers, lambda t: (t.ox, t.red), "electron transfer")
    errors += _duplicates(couples, lambda t: frozenset((t.ox, t.red)), "surface couple")
    errors += _duplicates(steps, _step_ident, "chemical step")
    # a Langmuir exchange and a dissolution of one pair are two laws, both valid;
    # two dissolutions of one state are refused by MixedModel.validate
    errors += _duplicates(exchanges, lambda x: (x.state, x.species, x.law == LANGMUIR), "exchange")
    surf = (*couples, *surf_steps, *exchanges)
    film_lines = tuple(i.line for i in surf if i.phase == FILM)
    ads_lines = tuple(i.line for i in surf if i.phase == ADS)
    sol_lines = tuple(i.line for i in (*transfers, *steps))
    if film_lines and ads_lines:
        errors.append(
            NotationError(
                tuple(sorted(film_lines + ads_lines)),
                "a text is either an (ads) monolayer or a (film), not both",
            )
        )
        return None
    if errors:
        return None
    if not couples and not surf_steps and not exchanges:
        if not transfers:
            errors.append(
                NotationError(
                    sol_lines, "at least one electron transfer is needed (Ox + n e = Red)"
                )
            )
            return None
        return Scheme(
            SOLUTION, species=tuple(species), transfers=tuple(transfers), steps=tuple(steps)
        )
    for t in couples:
        if t.protons:
            errors.append(
                NotationError(
                    (t.line,),
                    "surface couples take no H⁺: write the 1e⁻/1H⁺ square (Ox + e = "
                    "Red, HOx + e = HRed, Ox + H+ = HOx, Red + H+ = HRed)",
                )
            )
    for s in surf_steps:
        if s.form != "any" or s.fast:
            errors.append(
                NotationError(
                    (s.line,), "a surface protonation takes no attribute (both pKa are given)"
                )
            )
    if errors:
        return None
    square = None
    chain_couples = couples
    phase = FILM if film_lines else ADS
    if surf_steps:
        found = _square(couples, surf_steps, errors)
        if found is None:
            return None
        main, square = found
        chain_couples = [main]
        if phase == FILM:
            errors.append(
                NotationError(
                    tuple(sorted(film_lines)), "the square scheme is for an (ads) layer, not a film"
                )
            )
            return None
    if not chain_couples:
        errors.append(
            NotationError(
                ads_lines or film_lines,
                "the layer needs at least one couple (X(ads) = Y(ads) + e)",
            )
        )
        return None
    chain = _chain(chain_couples, errors)
    if chain is None:
        return None
    states = [chain[0].red, *(c.ox for c in chain)]
    if square is not None:
        states += [square[0].red, square[0].ox]
    if not transfers and not steps and not exchanges:
        regime = SQUARE if square else FILM_REGIME if phase == FILM else LAYER
        return Scheme(SURFACE, regime, (), tuple(states), couples=tuple(chain), square=square)
    # ------------------------------------------------------------- mixed: its limits
    if square is not None:
        lines = (*sorted(i.line for i in surf_steps),)
        errors.append(NotationError(lines, "mixed models take no square scheme on the layer"))
    for t in transfers:
        if t.protons:
            errors.append(
                NotationError(
                    (t.line,), "mixed models take no pH dependence: no H⁺ in solution transfers"
                )
            )
    for s in steps:
        if s.kind == "protonation" or s.form in ("base", "acid"):
            errors.append(
                NotationError(
                    (s.line,), "mixed models take no pH dependence (protonations, gated steps)"
                )
            )
        elif s.kind not in ("first_order", "reversible"):
            errors.append(
                NotationError(
                    (s.line,),
                    f"mixed models (native engine) take first-order and reversible "
                    f"steps only, not {s.kind.replace('_', ' ')}",
                )
            )
        elif s.fast:
            errors.append(
                NotationError((s.line,), "fast (lumped) equilibria are not built into mixed models")
            )
    for x in exchanges:
        if x.state not in states:
            errors.append(NotationError((x.line,), f"{x.state}({x.phase}) is in no surface couple"))
    if not transfers:
        errors.append(
            NotationError(
                tuple(sorted(sol_lines + tuple(x.line for x in exchanges))),
                "mixed models need at least one electron transfer in solution",
            )
        )
    if errors:
        return None
    return Scheme(
        MIXED,
        FILM_REGIME if phase == FILM else "",  # a mixed film keeps its regime
        tuple(species),
        tuple(states),
        tuple(transfers),
        tuple(steps),
        tuple(chain),
        None,
        tuple(exchanges),
    )


def _step_ident(s: Step) -> tuple:
    """Identity of a solution step: roles and stoichiometry, not reversibility."""
    return (_eq(s), s.phase)


def _square(couples: list, prots: list, errors: list):
    """(Ox/Red couple, (HOx/HRed couple, Ox→HOx, Red→HRed)) or None (errors)."""
    lines = tuple(sorted(i.line for i in (*couples, *prots)))
    usage = (
        "the surface takes chemical steps only as the 1e⁻/1H⁺ square: Ox + e = Red, "
        "HOx + e = HRed, Ox + H+ = HOx, Red + H+ = HRed"
    )
    if len(prots) != 2 or len(couples) != 2:
        errors.append(NotationError(lines, usage))
        return None
    bases = {p.reactants[0]: p for p in prots}
    acids = {p.products[0] for p in prots}
    main = [c for c in couples if {c.ox, c.red} == set(bases)]
    other = [c for c in couples if {c.ox, c.red} == acids]
    if len(main) != 1 or len(other) != 1:
        errors.append(NotationError(lines, usage))
        return None
    main, other = main[0], other[0]
    if len({main.ox, main.red, other.ox, other.red}) != 4:
        errors.append(NotationError(lines, usage + " (four different species)"))
        return None
    p_ox, p_red = bases[main.ox], bases[main.red]
    if p_ox.products[0] != other.ox or p_red.products[0] != other.red:
        errors.append(NotationError(lines, usage + " (HOx is Ox protonated, HRed is Red)"))
        return None
    if main.n != 1 or other.n != 1:
        errors.append(NotationError(lines, "the square scheme takes 1-electron couples"))
        return None
    return main, (other, p_ox, p_red)


def _chain(couples: list, errors: list) -> list[Transfer] | None:
    """The couples as one chain S0 ⇌ S1 + n e⁻ ⇌ S2 ..., in chain order; None (errors)."""
    lines = tuple(sorted(c.line for c in couples))
    by_red: dict[str, list] = {}
    by_ox: dict[str, list] = {}
    for c in couples:
        by_red.setdefault(c.red, []).append(c)
        by_ox.setdefault(c.ox, []).append(c)
    for table, role in ((by_red, "reduced"), (by_ox, "oxidised")):
        for name, cs in table.items():
            if len(cs) > 1:
                errors.append(
                    NotationError(
                        tuple(sorted(c.line for c in cs)),
                        f"{name} is the {role} form of two "
                        "couples: the layer is one chain S0 ⇌ S1 ⇌ S2 …, without branches",
                    )
                )
    if errors:
        return None
    starts = [c for c in couples if c.red not in by_ox]
    if len(starts) != 1:
        errors.append(
            NotationError(lines, "the surface couples must form one chain S0 ⇌ S1 + e ⇌ S2 + e …")
        )
        return None
    chain = [starts[0]]
    while chain[-1].ox in by_red and len(chain) <= len(couples):
        chain.append(by_red[chain[-1].ox][0])
    if len(chain) != len(couples):
        errors.append(
            NotationError(lines, "the surface couples must form one chain S0 ⇌ S1 + e ⇌ S2 + e …")
        )
        return None
    return chain


def _safety_net(scheme: Scheme) -> list[NotationError]:
    """The model's own validation on a complete placeholder model of this structure: a
    limit the line checks above missed (a closed loop of protonations, a fast equilibrium
    that cannot be lumped) is still refused, never built."""
    model = build(scheme, _placeholders(scheme)).model
    try:
        if isinstance(model, MechanismSpec):
            # pH = pH_ref = every pKa: each E⁰′ is its E⁰ and each equilibrium constant 1,
            # so every thermodynamic cycle closes with the placeholders (pH 7 on
            # pH_ref 0 shifted proton-coupled couples and refused a lumpable square)
            model = replace(model, pH=7.0, pH_ref=7.0)
            out = []
            for i, step in enumerate(scheme.steps, 1):  # missing with every value given
                if f"C{i}.pKa" in model.missing():
                    out.append(
                        NotationError(
                            (step.line,),
                            "[cycle]: this protonation closes no square whose "
                            "other pKa is given; give its pKa instead",
                        )
                    )
            if out:
                return out
            problems = model.problems(include_missing=False)  # runs lumping too
            if problems:
                raise ValueError("; ".join(problems))
        else:
            model.validate()
    except ValueError as exc:
        return [NotationError((), f"not supported by the model: {exc}")]
    return []


def _placeholders(scheme: Scheme) -> dict:
    """Values that fix nothing but the structure (safety net only, never shown): every
    value given, so the model's checks all run (lumping needs a complete mechanism):
    bulks 1 mM, every E⁰ 0.1 V and every pKa 7 (so any square closes), rates 1, layers
    1e-10 mol/cm², kinetics Nernstian; the surface square's pKa 5 and 9 (the sidebar's)."""
    values = defaults(scheme)
    fill = {
        "D": 1e-5,
        "c": 1.0,
        "E0": 0.1,
        "k": 1.0,
        "kb": 1.0,
        "pKa": 7.0,
        "Gamma": 1e-10,
        "tau_film": 1.0,
        "k_des": 1.0,
        # a dissolution: S₀ = Ksp/c_X = 1e-6 M² / 0.1 M = 0.01 mM, positive and finite
        "k_dis": 1e-3,
        "S0": 1.0,
        "Ksp": 1e-6,
        "counter_mM": 100.0,
        "nu": 1.0,
    }
    sq = _sq_keys(scheme) if scheme.square is not None else {}
    for v in variables(scheme):
        attr = v.key[0] if v.key[:2] in ("D[", "c[") else v.key.rsplit(".", 1)[-1]
        if v.choices or attr in ("pKa_ox", "pKa_red", "Gamma_max", "k_ads"):
            continue  # defaults: Nernstian, no bound, Henry, pure release
        values[v.key] = fill.get(attr, math.nan)
    if sq:
        values[sq["pKa_ox"]], values[sq["pKa_red"]] = 5.0, 9.0
    return values


# ---------------------------------------------------------------------------- keys
def _side(names: tuple[str, ...], kind: str, left: bool) -> str:
    """One side of a step as written: '2 A' for dimerization/disproportionation."""
    if left and kind in ("dimerization", "disproportionation"):
        return f"2 {names[0]}"
    if left and kind == "protonation":
        return f"{names[0]} + H+"
    return " + ".join(names)


def _eq(s: Step) -> str:
    """A step's equation, the core of its key: roles and stoichiometry, not reversibility
    (A = B keeps its k across [irreversible])."""
    right = " + ".join(s.products) or NAMELESS
    return f"{_side(s.reactants, s.kind, True)} > {right}"


def _key_transfer(t: Transfer) -> str:
    """Key prefix of a transfer: ET[ox/red] in solution, SC[ox/red] on the surface."""
    return f"{'ET' if t.phase == SOL else 'SC'}[{t.ox}/{t.red}]"


def _key_step(s: Step) -> str:
    """Key prefix of a step: C[...] in solution, SP[...] for a surface protonation."""
    return f"{'C' if s.phase == SOL else 'SP'}[{_eq(s)}]"


def _key_exchange(x: ExchangeLine) -> str:
    """Key prefix of an exchange."""
    return f"X[{x.state}/{x.species}]"


def _sq_keys(scheme: Scheme) -> dict[str, str]:
    """The keys behind a square's SurfaceSquare fields."""
    other, p_ox, p_red = scheme.square
    return {
        "ks": f"{_key_transfer(other)}.ks",
        "alpha": f"{_key_transfer(other)}.alpha",
        "pKa_ox": f"{_key_step(p_ox)}.pKa",
        "pKa_red": f"{_key_step(p_red)}.pKa",
        "kH_ox": f"{_key_step(p_ox)}.k",
        "kH_red": f"{_key_step(p_red)}.k",
    }


# ---------------------------------------------------------------------------- variables
def variables(scheme: Scheme) -> list[Variable]:
    """Every value the text asks for, grouped by phase, in a stable order."""
    out: list[Variable] = []
    for name in scheme.species:
        out += [
            Variable(f"D[{name}]", "D", "cm²/s", SOL, name),
            Variable(f"c[{name}]", "c bulk", "mM", SOL, name, optional=True, default=math.nan),
        ]
    for i, t in enumerate(scheme.transfers, 1):
        k, own = _key_transfer(t), f"ET{i} {t.ox}/{t.red}"
        out += [
            Variable(
                f"{k}.kinetics",
                "kinetics",
                "",
                SOL,
                own,
                choices=tuple(ET_KINETICS),
                default=NERNST,
            ),
            Variable(f"{k}.E0", "E⁰", "V", SOL, own),
            Variable(f"{k}.k0", "k⁰", "cm/s", SOL, own),
            Variable(f"{k}.alpha", "α", "", SOL, own),
            Variable(f"{k}.lambda_eV", "λ", "eV", SOL, own),
            Variable(f"{k}.pKa_ox", "pKa Ox", "", SOL, own, optional=True),
            Variable(f"{k}.pKa_red", "pKa Red", "", SOL, own, optional=True),
        ]
    for i, s in enumerate(scheme.steps, 1):
        k, own = _key_step(s), f"C{i} {_eq(s).replace('>', '→')}"
        out.append(
            Variable(
                f"{k}.k",
                "k_f" if s.kind == "reversible" or s.reversible else "k",
                K_UNITS[s.kind],
                SOL,
                own,
            )
        )
        if s.kind == "reversible":
            out.append(Variable(f"{k}.kb", "k_b", KB_UNITS, SOL, own))
        elif s.reversible:  # k_b in M^(1−p) s⁻¹, p products
            out.append(Variable(f"{k}.kb", "k_b", kb_units_of(len(s.products)), SOL, own))
        if s.form in ("base", "acid") or (s.kind == "protonation" and s.form != "cycle"):
            out.append(Variable(f"{k}.pKa", "pKa", "", SOL, own))
    if scheme.kind == SOLUTION:
        return out
    phase = FILM if scheme.regime == FILM_REGIME else ADS
    lay = "film" if phase == FILM else "layer"
    gamma_label = "Γ_T at the start" if scheme.kind == MIXED else "Γ_T"
    out.append(Variable("S.Gamma", gamma_label, "mol/cm²", phase, lay))
    if phase == FILM:
        out.append(Variable("S.tau_film", "τ = d²/D_ct", "s", FILM, lay))
    if scheme.kind == MIXED and phase == ADS:  # a film takes no Γ_max
        out.append(Variable("S.Gamma_max", "Γ_max", "mol/cm²", ADS, lay, optional=True))
    kinetics = _surface_kinetics(scheme)
    for j, c in enumerate(scheme.couples, 1):
        k, own = _key_transfer(c), f"couple {j} {c.red}/{c.ox}"
        out.append(Variable(f"{k}.E0", "E⁰′", "V", phase, own))
        out += [
            Variable(f"{k}.kinetics", "kinetics", "", phase, own, choices=kinetics, default=NERNST),
            Variable(f"{k}.ks", "k_s", "s⁻¹", phase, own),
            Variable(f"{k}.alpha", "α", "", phase, own),
        ]
        if MHC in kinetics:  # a mixed monolayer too, never a square or mixed film
            out.append(Variable(f"{k}.lambda_eV", "λ", "eV", phase, own))
    if scheme.square is not None:
        other, p_ox, p_red = scheme.square
        own = f"square {other.red}/{other.ox}"
        sq = _sq_keys(scheme)
        out += [
            Variable(sq["ks"], "k_s", "s⁻¹", ADS, own),
            Variable(sq["alpha"], "α", "", ADS, own),
            Variable(sq["pKa_ox"], f"pKa of {p_ox.products[0]}", "", ADS, own),
            Variable(sq["pKa_red"], f"pKa of {p_red.products[0]}", "", ADS, own),
            Variable(sq["kH_ox"], f"k_H {p_ox.reactants[0]} + H+", "M⁻¹ s⁻¹", ADS, own),
            Variable(sq["kH_red"], f"k_H {p_red.reactants[0]} + H+", "M⁻¹ s⁻¹", ADS, own),
        ]
    for x in scheme.exchanges:
        # a film only releases and takes no reprecipitation: no k_ads, no choice
        k, own = _key_exchange(x), f"exchange {x.state}({phase}) = {x.species}(sol)"
        if x.law == LANGMUIR:
            if phase == ADS:
                out.append(Variable(f"{k}.k_ads", "k_ads", "M⁻¹ s⁻¹", ADS, own, optional=True))
            out.append(Variable(f"{k}.k_des", "k_des", "s⁻¹", phase, own))
            continue
        own += f" [{x.law}]"
        out.append(Variable(f"{k}.k_dis", "k_dis", "cm/s", phase, own))
        if x.law == "ksp":
            out += [
                Variable(f"{k}.Ksp", "Ksp", "M^(1+ν)", phase, own),
                Variable(f"{k}.counter_mM", "c of the counter-ion X", "mM", phase, own),
                Variable(f"{k}.nu", "ν, X per formula unit", "", phase, own, default=1.0),
            ]
        else:
            out.append(Variable(f"{k}.S0", "S₀, solubility", "mM", phase, own))
        if phase == ADS:
            out.append(
                Variable(
                    f"{k}.reprecipitate", "reprecipitation", "", ADS, own,
                    choices=REPRECIPITATE, default="no",
                )
            )  # fmt: skip
    return out


def _surface_kinetics(scheme: Scheme) -> tuple[str, ...]:
    """Kinetics a surface couple may take: the film takes all three at its electrode
    boundary; a mixed film and the square take Butler–Volmer (or Nernstian) only
    (MixedModel / SurfaceModel.validate); a mixed monolayer all three, Marcus
    included."""
    if scheme.regime == SQUARE or (scheme.kind == MIXED and scheme.regime == FILM_REGIME):
        return MIXED_KINETICS  # a mixed film takes Butler–Volmer couples
    if scheme.regime == FILM_REGIME:
        return FILM_KINETICS
    return tuple(ET_KINETICS)


def defaults(scheme: Scheme) -> dict:
    """Values of a new text: empty (NaN, the template rule), Nernstian kinetics."""
    return {v.key: v.default for v in variables(scheme)}


def inactive(scheme: Scheme, values: dict) -> set[str]:
    """Keys the current choices do not use (k⁰ of a Nernstian transfer...), as the
    builder's 'not used'."""
    out = set()
    for t in (*scheme.transfers, *scheme.couples):
        k = _key_transfer(t)
        kin = _choice_of(values.get(f"{k}.kinetics"))
        if t.phase == SOL:
            if kin == NERNST:
                out |= {f"{k}.k0", f"{k}.alpha", f"{k}.lambda_eV"}
            elif kin == BV:
                out.add(f"{k}.lambda_eV")
            elif kin == MHC:
                out.add(f"{k}.alpha")
        elif t.phase in (ADS, FILM):
            if kin == NERNST:
                out |= {f"{k}.ks", f"{k}.alpha", f"{k}.lambda_eV"}
            elif kin == BV:
                out.add(f"{k}.lambda_eV")
            elif kin == MHC:
                out.add(f"{k}.alpha")
    if (
        scheme.square is not None
        and _choice_of(values.get(f"{_key_transfer(scheme.couples[0])}.kinetics")) == NERNST
    ):
        sq = _sq_keys(scheme)
        out |= {sq["ks"], sq["alpha"], sq["kH_ox"], sq["kH_red"]}
    return out & {v.key for v in variables(scheme)}


# ---------------------------------------------------------------------------- building
def _empty_choice(x) -> bool:
    """An empty choice cell: None, NaN or pd.NA (never compared, so arrays cannot raise)."""
    return x is None or (isinstance(x, float) and math.isnan(x)) or type(x).__name__ == "NAType"


def _choice_of(x) -> str:
    """A choice cell as text: empty is the default (Nernstian); a non-string is no option."""
    if _empty_choice(x):
        return NERNST
    return x if isinstance(x, str) else ""


def _show(x) -> str:
    """repr of a cell for a message, short; never raises (a 5000-digit int's repr does)."""
    try:
        text = repr(x)
    except ValueError:
        return f"a {type(x).__name__} too large to show"
    return text if len(text) <= 40 else text[:37] + "..."


class _Reader:
    """Reads values by key, collecting a problem for each unusable one."""

    def __init__(self, scheme: Scheme, values: dict):
        self.values = values
        self.labels = {v.key: f"{v.owner}: {v.label}" for v in variables(scheme)}
        self.problems: list[str] = []

    def num(self, key: str) -> float:
        """A number; NaN when empty (None, NaN, blank) or unusable (a problem)."""
        x = self.values.get(key, math.nan)
        if x is None or (isinstance(x, str) and not x.strip()):
            return math.nan
        if isinstance(x, (bool, np.bool_)):  # np.bool_ too
            self.problems.append(f"{self.labels.get(key, key)} must be a number, not {_show(x)}")
            return math.nan
        try:
            v = float(x)
        except (TypeError, ValueError, OverflowError):  # 10**400 overflows float()
            self.problems.append(f"{self.labels.get(key, key)} must be a number, not {_show(x)}")
            return math.nan
        if math.isnan(v):
            return v
        if not math.isfinite(v):
            self.problems.append(f"{self.labels.get(key, key)} must be finite")
            return math.nan
        return v

    def opt(self, key: str) -> float | None:
        """An optional number: None when empty."""
        v = self.num(key)
        return None if math.isnan(v) else v

    def choice(self, key: str, options: tuple[str, ...], default: str = NERNST) -> str:
        """A choice; the default with a problem when it is not one of the options."""
        x = self.values.get(key)
        if _empty_choice(x):
            x = default  # an empty choice cell (None, NaN, pd.NA): the default, as a new one
        if not isinstance(x, str) or x not in options:  # never compare arrays or NA
            self.problems.append(
                f"{self.labels.get(key, key)} must be one of {list(options)}, not {_show(x)}"
            )
            return default
        return x

    def whole(self, key: str) -> int | float | None:
        """A whole number ≥ 1 (ν): None when empty; NaN, with a problem, when it is not one
        (never rounded or replaced). Integers are kept as integers."""
        x = self.values.get(key)
        if _empty_choice(x) or (isinstance(x, str) and not x.strip()):
            return None
        bad = f"{self.labels.get(key, key)} must be a whole number ≥ 1, not {_show(x)}"
        if isinstance(x, (bool, np.bool_)):
            self.problems.append(bad)
            return math.nan
        if isinstance(x, (int, np.integer)):
            if x >= 1:
                return int(x)
            self.problems.append(bad)
            return math.nan
        v = self.num(key)
        if math.isnan(v):
            return v
        if v < 1 or v != int(v):
            self.problems.append(bad)
            return math.nan
        return int(v)


def build(scheme: Scheme, values: dict, base=None) -> Built:
    """The model of a scheme with these values (a draft: NaN where missing).

    base: the previous model, whose settings that have no place in the text (name, pH,
    pH_ref, notes, R_u; a layer's T, interactions, dispersion, the square's pH) are kept
    where the new structure allows them; the rest is named in Built.notes.
    """
    r = _Reader(scheme, values)
    notes: list[str] = []
    if scheme.kind == SOLUTION:
        spec = _solution(scheme, r, base if isinstance(base, MechanismSpec) else None)
        return Built(spec, tuple(dict.fromkeys(r.problems)), ())
    if scheme.kind == SURFACE:
        layer = _layer(scheme, r, base if isinstance(base, SurfaceModel) else None, notes)
        return Built(layer, tuple(dict.fromkeys(r.problems)), tuple(notes))
    old = base if isinstance(base, MixedModel) else None
    spec = _solution(scheme, r, old.solution if old is not None else None, mixed=True)
    # the layer's settings the text cannot show (interactions, dispersion) come from the
    # old surface, as for a surface text
    layer = _layer(scheme, r, old.surface if old is not None else None, notes)
    states = {name: j for j, name in enumerate(scheme.states)}
    exchanges = []
    for x in scheme.exchanges:
        k = _key_exchange(x)
        if x.law != LANGMUIR:
            exchanges.append(_dissolution(x, states[x.state], r))
            continue
        k_ads = r.num(f"{k}.k_ads")
        exchanges.append(
            Exchange(
                states[x.state],
                x.species,
                0.0 if math.isnan(k_ads) else k_ads,  # empty: pure release
                r.num(f"{k}.k_des"),
            )
        )
    model = MixedModel(
        spec, layer, tuple(exchanges), r.opt("S.Gamma_max"), old.Ru_ohm if old is not None else 0.0
    )
    return Built(model, tuple(dict.fromkeys(r.problems)), tuple(notes))


def _dissolution(x: ExchangeLine, state: int, r: _Reader) -> Dissolution:
    """A dissolution line's mixed.Dissolution (a draft: NaN where values are missing)."""
    k = _key_exchange(x)
    rep = r.choice(f"{k}.reprecipitate", REPRECIPITATE, default="no") == "yes"
    if x.law == "ksp":
        nu = r.whole(f"{k}.nu")
        return Dissolution(
            state, x.species, r.num(f"{k}.k_dis"), None, "ksp", r.num(f"{k}.Ksp"),
            r.num(f"{k}.counter_mM"), 1 if nu is None else nu, rep,
        )  # fmt: skip
    return Dissolution(state, x.species, r.num(f"{k}.k_dis"), r.num(f"{k}.S0"), reprecipitate=rep)


def _solution(scheme: Scheme, r: _Reader, base: MechanismSpec | None, mixed=False):
    """MechanismSpec of the dissolved part (the tables' reading rules)."""
    species = []
    for name in scheme.species:
        c = r.num(f"c[{name}]")
        species.append(SpeciesSpec(name, r.num(f"D[{name}]"), 0.0 if math.isnan(c) else c))
    transfers = []
    for t in scheme.transfers:
        k = _key_transfer(t)
        kin = r.choice(f"{k}.kinetics", tuple(ET_KINETICS))
        alpha = r.num(f"{k}.alpha")
        if math.isnan(alpha) and kin != BV:  # unused: the dataclass default (as tables)
            alpha = 0.5
        transfers.append(
            ElectronTransfer(
                ox=t.ox,
                red=t.red,
                E0=r.num(f"{k}.E0"),
                n=t.n,
                k0_cm_s=None if kin == NERNST else r.num(f"{k}.k0"),
                alpha=alpha,
                protons=t.protons,
                lambda_eV=r.num(f"{k}.lambda_eV") if kin == MHC else None,
                pKa_ox=r.opt(f"{k}.pKa_ox"),
                pKa_red=r.opt(f"{k}.pKa_red"),
            )
        )
    steps = []
    for s in scheme.steps:
        k = _key_step(s)
        if s.kind == "protonation":
            pka = None if s.form == "cycle" else r.num(f"{k}.pKa")
            form = "base"
        else:
            pka = r.num(f"{k}.pKa") if s.form in ("base", "acid") else None
            form = s.form if s.form in ("base", "acid") else "base"
        steps.append(
            ChemicalStep(
                kind=s.kind,
                reactants=s.reactants,
                products=s.products,
                k=r.num(f"{k}.k"),
                kb=r.num(f"{k}.kb") if s.kind == "reversible" or s.reversible else None,
                pKa=pka,
                active_form=form,
                fast=s.fast,
            )
        )
    if base is not None:
        return replace(
            base,
            species=tuple(species),
            transfers=tuple(transfers),
            chemistry=tuple(steps),
            Ru_ohm=0.0 if mixed else base.Ru_ohm,
        )
    return MechanismSpec(
        name="Mechanism (text)",
        species=tuple(species),
        transfers=tuple(transfers),
        chemistry=tuple(steps),
    )


def _layer(scheme: Scheme, r: _Reader, base: SurfaceModel | None, notes: list) -> SurfaceModel:
    """SurfaceModel of the layer or film (mixed: a Langmuir layer, R_u on the model)."""
    film = scheme.regime == FILM_REGIME
    allowed = _surface_kinetics(scheme)
    couples = []
    for c in scheme.couples:
        k = _key_transfer(c)
        kin = r.choice(f"{k}.kinetics", allowed)
        alpha = r.num(f"{k}.alpha")
        if math.isnan(alpha) and kin in (NERNST, MHC):
            alpha = 0.5  # unused by a Nernstian or Marcus couple (inactive() says so)
        couples.append(
            SurfaceCouple(
                E0=r.num(f"{k}.E0"),
                n=c.n,
                ks_s=math.inf if kin == NERNST else r.num(f"{k}.ks"),
                alpha=alpha,
                lambda_eV=r.num(f"{k}.lambda_eV") if kin == MHC else None,
            )
        )
    square = None
    if scheme.square is not None:
        sq = _sq_keys(scheme)
        rev = r.choice(f"{_key_transfer(scheme.couples[0])}.kinetics", allowed) == NERNST
        alpha = r.num(sq["alpha"])
        square = SurfaceSquare(
            pH=base.square.pH if base is not None and base.square is not None else 7.0,
            pKa_ox=r.num(sq["pKa_ox"]),
            pKa_red=r.num(sq["pKa_red"]),
            ks_s=math.inf if rev else r.num(sq["ks"]),
            alpha=0.5 if rev and math.isnan(alpha) else alpha,
            kH_ox=math.inf if rev else r.num(sq["kH_ox"]),
            kH_red=math.inf if rev else r.num(sq["kH_red"]),
        )
    layer = SurfaceModel(
        couples=tuple(couples),
        Gamma_mol_cm2=r.num("S.Gamma"),
        tau_film_s=r.num("S.tau_film") if film else None,
        square=square,
    )
    if base is None:
        return layer
    layer = replace(layer, T_K=base.T_K, Ru_ohm=base.Ru_ohm, notes=base.notes)
    if base.tau_ratio != 1:  # the text has no D(θ) field; keep it if it fits
        if film and len(couples) == 1 and scheme.kind == SURFACE:
            layer = replace(layer, tau_ratio=base.tau_ratio)
        else:
            notes.append("D(θ) (tau_ratio) dropped: it applies to a one-couple film only")
    # a Langmuir layer: a surface text's LAYER regime, or a mixed text's monolayer (mixed models
    # take interactions and dispersion; a film takes neither)
    plain = scheme.regime == LAYER or (scheme.kind == MIXED and scheme.regime != FILM_REGIME)
    if base.has_interactions:
        if plain and len(couples) == 1:
            layer = replace(layer, beta=base.beta, gamma=base.gamma, lam=base.lam, mu=base.mu)
        else:
            notes.append("Frumkin interactions dropped: they take one couple on a Langmuir layer")
    if base.sigma_E0_V > 0:
        if plain:
            layer = replace(layer, sigma_E0_V=base.sigma_E0_V)
        else:
            notes.append("E⁰′ dispersion dropped: it applies to a Langmuir layer only")
    return layer


# ---------------------------------------------------------------------------- from a model
def scheme_of(model, names: tuple[str, ...] | None = None) -> tuple[Scheme, list[str]]:
    """The scheme of a model, and notes on what the text cannot show.

    names: surface state names to use (a previous text's Scheme.states, same count);
    otherwise S0, S1, ... (a square: Red, Ox, HRed, HOx; a mixed state exchanging with one
    species takes that species' name when free).
    """
    notes: list[str] = []
    if isinstance(model, MechanismSpec):
        return _solution_scheme(model, notes, SOLUTION), notes
    if isinstance(model, SurfaceModel):
        return _surface_scheme(model, names, SURFACE), notes
    if isinstance(model, MixedModel):
        exchanged = {x.species for x in model.exchanges}
        sol = _solution_scheme(model.solution, notes, MIXED, exchanged)
        n_states = len(model.surface.couples) + 1
        if names is None or len(names) != n_states:
            auto = [f"S{j}" for j in range(n_states)]
            for j in range(n_states):  # a state exchanging with one species takes its name
                partners = {x.species for x in model.exchanges if x.state == j}
                if len(partners) == 1 and (cand := partners.pop()) not in auto:
                    auto[j] = cand
            names = tuple(auto)
        lay = _surface_scheme(model.surface, names, MIXED)
        film = model.surface.tau_film_s is not None
        phase = FILM if film else ADS
        exchanges = tuple(
            ExchangeLine(0, lay.states[x.state], x.species, _law_of(x), phase)
            for x in model.exchanges
        )
        return Scheme(
            MIXED,
            FILM_REGIME if film else "",
            sol.species,
            lay.states,
            sol.transfers,
            sol.steps,
            lay.couples,
            None,
            exchanges,
        ), notes
    raise TypeError(f"not a mechanism model: {type(model).__name__}")


def _law_of(x: Exchange | Dissolution) -> str:
    """The text's law of a model exchange: LANGMUIR, or the dissolution's kind (never a
    Langmuir line for a dissolution)."""
    if isinstance(x, Dissolution):
        return x.kind
    if isinstance(x, Exchange):
        return LANGMUIR
    raise TypeError(f"not an exchange: {type(x).__name__}")


def _solution_scheme(spec: MechanismSpec, notes: list, kind: str, exchanged=frozenset()):
    """Scheme of a MechanismSpec; species in no reaction are noted, not written."""
    transfers = tuple(Transfer(0, t.ox, t.red, t.n, t.protons) for t in spec.transfers)
    steps = []
    for c in spec.chemistry:
        if c.kind == "protonation":
            form = "cycle" if c.pKa is None else "any"
        else:
            form = "any" if c.pKa is None else c.active_form
        rev = c.kind in SECOND_ORDER_TEXT_KINDS and c.kb is not None
        steps.append(Step(0, c.kind, tuple(c.reactants), tuple(c.products), form, c.fast,
                          reversible=rev))  # fmt: skip
    used = {n for t in transfers for n in (t.ox, t.red)}
    used |= {n for s in steps for n in (*s.reactants, *s.products)} | set(exchanged)
    for s in spec.species:
        if s.name not in used:
            notes.append(f"species {s.name} takes part in no reaction: left out of the text")
    species = tuple(s.name for s in spec.species if s.name in used)
    return Scheme(kind, "", species, (), transfers, tuple(steps))


def _surface_scheme(layer: SurfaceModel, names, kind: str) -> Scheme:
    """Scheme of a SurfaceModel's chain (and square)."""
    n_chain = len(layer.couples) + 1
    n_all = n_chain + (2 if layer.square is not None else 0)
    if names is None or len(names) != n_all:
        if layer.square is not None:
            names = ("Red", "Ox", "HRed", "HOx")
        else:
            names = tuple(f"S{j}" for j in range(n_chain))
    phase = FILM if layer.tau_film_s is not None else ADS
    couples = tuple(
        Transfer(0, names[j + 1], names[j], c.n, 0, phase) for j, c in enumerate(layer.couples)
    )
    square = None
    if layer.square is not None:
        red, ox, hred, hox = names[0], names[1], names[2], names[3]
        square = (
            Transfer(0, hox, hred, 1, 0, ADS),
            Step(0, "protonation", (ox,), (hox,), "any", False, ADS),
            Step(0, "protonation", (red,), (hred,), "any", False, ADS),
        )
    regime = SQUARE if square else FILM_REGIME if phase == FILM else LAYER
    return Scheme(
        kind, regime if kind == SURFACE else "", (), tuple(names), couples=couples, square=square
    )


def values_of(model, scheme: Scheme) -> dict:
    """The values a model holds, keyed as variables(scheme) (NaN where empty)."""
    out = defaults(scheme)
    keys = set(out)

    def put(key, value):
        if key in keys:
            out[key] = math.nan if value is None else value

    spec = model if isinstance(model, MechanismSpec) else getattr(model, "solution", None)
    if spec is not None:
        by_name = {s.name: s for s in spec.species}
        for name in scheme.species:
            if name in by_name:
                put(f"D[{name}]", by_name[name].D_cm2_s)
                put(f"c[{name}]", by_name[name].c_mM)
        for t, et in zip(scheme.transfers, spec.transfers):
            k = _key_transfer(t)
            put(f"{k}.kinetics", kinetics_of(et))
            put(f"{k}.E0", et.E0)
            put(f"{k}.k0", et.k0_cm_s)
            put(f"{k}.alpha", et.alpha)
            put(f"{k}.lambda_eV", et.lambda_eV)
            put(f"{k}.pKa_ox", et.pKa_ox)
            put(f"{k}.pKa_red", et.pKa_red)
        for s, c in zip(scheme.steps, spec.chemistry):
            k = _key_step(s)
            put(f"{k}.k", c.k)
            put(f"{k}.kb", c.kb)
            put(f"{k}.pKa", c.pKa)
    layer = model if isinstance(model, SurfaceModel) else getattr(model, "surface", None)
    if layer is not None:
        put("S.Gamma", layer.Gamma_mol_cm2)
        put("S.tau_film", layer.tau_film_s)
        for t, c in zip(scheme.couples, layer.couples):
            k = _key_transfer(t)
            put(f"{k}.E0", c.E0)
            kin = NERNST if c.reversible else MHC if c.marcus else BV
            put(f"{k}.kinetics", kin)
            put(f"{k}.ks", None if c.reversible else c.ks_s)
            put(f"{k}.alpha", c.alpha)
            put(f"{k}.lambda_eV", c.lambda_eV)
        if layer.square is not None and scheme.square is not None:
            sq, keys_sq = layer.square, _sq_keys(scheme)
            for attr in ("pKa_ox", "pKa_red", "alpha"):
                put(keys_sq[attr], getattr(sq, attr))
            for attr, v in (("ks", sq.ks_s), ("kH_ox", sq.kH_ox), ("kH_red", sq.kH_red)):
                put(keys_sq[attr], None if v == math.inf else v)
    if isinstance(model, MixedModel):
        put("S.Gamma_max", model.Gamma_max_mol_cm2)
        for x, ex in zip(scheme.exchanges, model.exchanges):
            k = _key_exchange(x)
            if isinstance(ex, Dissolution):
                put(f"{k}.k_dis", ex.k_dis_cm_s)
                put(f"{k}.S0", ex.S0_mM)
                put(f"{k}.Ksp", ex.Ksp)
                put(f"{k}.counter_mM", ex.counter_mM)
                put(f"{k}.nu", ex.nu)
                put(f"{k}.reprecipitate", "yes" if ex.reprecipitate else "no")
                continue
            put(f"{k}.k_ads", ex.k_ads_M_s)
            put(f"{k}.k_des", ex.k_des_s)
    return out


def _shape(scheme: Scheme) -> Scheme:
    """A scheme without line numbers, to compare structures."""

    def bare(items):
        return tuple(replace(i, line=0) for i in items)

    square = None if scheme.square is None else bare(scheme.square)
    return replace(
        scheme,
        transfers=bare(scheme.transfers),
        steps=bare(scheme.steps),
        couples=bare(scheme.couples),
        square=square,
        exchanges=bare(scheme.exchanges),
    )


def from_model(model, previous: str | None = None) -> Rendered:
    """A model as text with its scheme and values (tables → text).

    previous: the last text of this mechanism. When it describes the same structure it
    is returned unchanged (its comments, line order and surface names kept); otherwise
    the canonical text is rendered (deterministic: render(scheme)).
    """
    if isinstance(model, MixedModel) and model.surface.square is not None:
        # the text takes no square on a mixed model's layer (_assemble refuses it): say so
        # rather than render a 2-state chain that reads back without it
        scheme, notes = scheme_of(model)
        return Rendered(
            "", scheme, {}, tuple(notes),
            ("cannot be written as text: a mixed model's layer takes no square scheme in "
             "the text yet; it stays in the tables",),
        )  # fmt: skip
    if previous:
        p = parse(previous)
        if p.ok:
            scheme, notes = scheme_of(model, p.scheme.states or None)
            if _shape(scheme) == _shape(p.scheme):
                return Rendered(previous, p.scheme, values_of(model, p.scheme), tuple(notes))
    scheme, notes = scheme_of(model)
    text = render(scheme)
    p = parse(text)
    problems: tuple[str, ...] = ()
    if not p.ok:
        problems = tuple(f"cannot be written as text: {e}" for e in p.errors)
    elif _shape(replace(p.scheme, species=())) != _shape(replace(scheme, species=())):
        problems = ("cannot be written as text: it would read back as another mechanism",)
    elif p.scheme.species != scheme.species:
        notes.append("the text lists the species in another order than the tables")
    return Rendered(text, scheme, values_of(model, scheme), tuple(notes), problems)


# ---------------------------------------------------------------------------- rendering
def _term(name: str, phase: str, explicit: bool) -> str:
    """A species as written: name, with its phase where it is not obvious."""
    if phase == SOL:
        return f"{name}(sol)" if explicit else name
    return f"{name}({phase})"


def _render_transfer(t: Transfer, first: str | None, explicit: bool) -> str:
    """ox + n e = red, or red = ox + n e when the reduced form should come first."""
    e = "e" if t.n == 1 else f"{t.n} e"
    h = "" if not t.protons else (" + H+" if t.protons == 1 else f" + {t.protons} H+")
    ox, red = _term(t.ox, t.phase, explicit), _term(t.red, t.phase, explicit)
    if first == t.red:
        return f"{red} = {ox}{h} + {e}"
    return f"{ox}{h} + {e} = {red}"


def _render_step(s: Step, explicit: bool) -> str:
    """A chemical step as written, with its attributes."""
    left = [_term(n, s.phase, explicit) for n in s.reactants]
    if len(s.products) == 2 and s.products[0] == s.products[1]:  # A + C = 2 B
        right = f"2 {_term(s.products[0], s.phase, explicit)}"
    else:
        right = " + ".join(_term(n, s.phase, explicit) for n in s.products)
    if s.kind in ("dimerization", "disproportionation"):
        lhs = f"2 {left[0]}"
    elif s.kind == "protonation":
        lhs = f"{left[0]} + H+"
    else:
        lhs = " + ".join(left)
    attrs = []
    if s.kind == "first_order" and s.products:
        attrs.append("irreversible")
    if s.reversible:
        attrs.append("reversible")
    if s.form in ("base", "acid", "cycle"):
        attrs.append(s.form)
    if s.fast:
        attrs.append("fast")
    tail = f"  [{', '.join(attrs)}]" if attrs else ""
    return f"{lhs} = {right}".rstrip() + tail


def render(scheme: Scheme) -> str:
    """Canonical text of a scheme: deterministic, and parse(render(s)) has s's shape."""
    lines: list[str] = []
    for c in scheme.couples:  # surface chain as oxidations, S(j-1) = Sj + n e
        lines.append(_render_transfer(c, c.red, False))
    if scheme.square is not None:
        other, p_ox, p_red = scheme.square
        lines.append(_render_transfer(other, other.red, False))
        lines += [_render_step(p_ox, False), _render_step(p_red, False)]
    lines += _render_solution(scheme, scheme.kind == MIXED)
    # exchanges after the solution lines, so the dissolved species keep their order
    lines += [
        f"{x.state}({x.phase}) = {x.species}(sol)" + ("" if x.law == LANGMUIR else f"  [{x.law}]")
        for x in scheme.exchanges
    ]
    return "\n".join(lines) + "\n"


def _render_solution(scheme: Scheme, explicit: bool) -> list[str]:
    """Solution lines, transfers and steps each in their own order, interleaved so the
    species first appear in the scheme's order (the tables' row order survives the round
    trip whenever it can be written so)."""
    order = {n: i for i, n in enumerate(scheme.species)}
    seen: set[str] = set()
    ts, cs = list(scheme.transfers), list(scheme.steps)
    out = []

    def rank(names: tuple[str, ...], is_transfer: bool) -> tuple:
        new = [order[n] for n in names if n not in seen]
        return (min(new) if new else -1, -sum(n in seen for n in names), not is_transfer)

    while ts or cs:
        t_rank = rank((ts[0].ox, ts[0].red), True) if ts else None
        c_rank = rank((*cs[0].reactants, *cs[0].products), False) if cs else None
        if c_rank is None or (t_rank is not None and t_rank < c_rank):
            t = ts.pop(0)
            out.append(_render_transfer(t, min((t.ox, t.red), key=order.get), explicit))
            seen |= {t.ox, t.red}
        else:
            c = cs.pop(0)
            out.append(_render_step(c, explicit))
            seen |= {*c.reactants, *c.products}
    return out


# ---------------------------------------------------------------------------- carry-over
def _renamed(scheme: Scheme, old: str, new: str, phase: str) -> Scheme:
    """The scheme with one species renamed (dissolved, or surface states for ads/film)."""

    def sub(n):
        return new if n == old else n

    if phase == SOL:
        return replace(
            scheme,
            species=tuple(sub(n) for n in scheme.species),
            transfers=tuple(replace(t, ox=sub(t.ox), red=sub(t.red)) for t in scheme.transfers),
            steps=tuple(
                replace(
                    s, reactants=tuple(map(sub, s.reactants)), products=tuple(map(sub, s.products))
                )
                for s in scheme.steps
            ),
            exchanges=tuple(replace(x, species=sub(x.species)) for x in scheme.exchanges),
        )
    square = None
    if scheme.square is not None:
        o, a, b = scheme.square
        square = (
            replace(o, ox=sub(o.ox), red=sub(o.red)),
            replace(
                a, reactants=tuple(map(sub, a.reactants)), products=tuple(map(sub, a.products))
            ),
            replace(
                b, reactants=tuple(map(sub, b.reactants)), products=tuple(map(sub, b.products))
            ),
        )
    return replace(
        scheme,
        states=tuple(sub(n) for n in scheme.states),
        couples=tuple(replace(c, ox=sub(c.ox), red=sub(c.red)) for c in scheme.couples),
        square=square,
        exchanges=tuple(replace(x, state=sub(x.state)) for x in scheme.exchanges),
    )


def _names_by_phase(scheme: Scheme) -> dict[str, tuple[str, ...]]:
    """Species names of a scheme by phase group (sol; ads or film)."""
    phase = FILM if scheme.regime == FILM_REGIME else ADS
    return {SOL: scheme.species, phase: scheme.states}


def _role(scheme: Scheme, name: str, phase: str) -> set[str]:
    """Reaction identities (key prefixes) a species takes part in: its role."""
    out = set()
    if phase == SOL:
        out |= {_key_transfer(t) for t in scheme.transfers if name in (t.ox, t.red)}
        out |= {_key_step(s) for s in scheme.steps if name in (*s.reactants, *s.products)}
        out |= {_key_exchange(x) for x in scheme.exchanges if x.species == name}
        return out
    out |= {_key_transfer(c) for c in scheme.couples if name in (c.ox, c.red)}
    if scheme.square is not None:
        other, p_ox, p_red = scheme.square
        out |= {_key_transfer(other)} if name in (other.ox, other.red) else set()
        out |= {_key_step(p) for p in (p_ox, p_red) if name in (*p.reactants, *p.products)}
    out |= {_key_exchange(x) for x in scheme.exchanges if x.state == name}
    return out


def carry_over(values: dict, old: Scheme | None, new: Scheme) -> CarryOver:
    """Values for the new text: a variable that persists keeps its value, a new one starts
    from its default (NaN), a removed one is returned apart; species that disappeared
    while others appeared in the same phase are flagged (renames), never moved."""
    fresh = defaults(new)
    out, kept, added = {}, [], []
    for key, default in fresh.items():
        if key in values:
            out[key] = values[key]
            kept.append(key)
        else:
            out[key] = default
            added.append(key)
    removed = {k: v for k, v in values.items() if k not in fresh}
    changed = []
    if old is not None:  # a transfer's key is its couple: n and H⁺ edits keep its values
        before = {_key_transfer(t): t for t in (*old.transfers, *old.couples)}
        for t in (*new.transfers, *new.couples):
            b = before.get(_key_transfer(t))
            if b is not None and (b.n, b.protons) != (t.n, t.protons):
                changed.append(
                    f"{t.ox}/{t.red}: n {b.n} → {t.n}, H⁺ {b.protons} → "
                    f"{t.protons}; its values were kept, check them"
                )
    renames: list[Rename] = []
    if old is not None:
        before, after = _names_by_phase(old), _names_by_phase(new)
        for phase in after:
            gone = [n for n in before.get(phase, ()) if n not in after[phase]]
            came = [n for n in after[phase] if n not in before.get(phase, ())]
            for g in gone:
                for c in came:
                    moved = _renamed(old, g, c, phase)
                    same = _role(moved, c, phase) == _role(new, c, phase)
                    if same or (len(gone) == 1 and len(came) == 1):
                        renames.append(Rename(g, c, phase, same))
    return CarryOver(out, tuple(kept), tuple(added), removed, tuple(renames), tuple(changed))


def apply_rename(carry: CarryOver, old: Scheme, new: Scheme, rename: Rename) -> dict:
    """Values with a confirmed rename applied: the old species' values (carry.removed) move
    to the new name, only into variables the new text has that were created by this edit
    and still hold their default (a value typed since is never overwritten)."""
    moved = _renamed(old, rename.old, rename.new, rename.phase)
    mapping = dict(zip((v.key for v in variables(old)), (v.key for v in variables(moved))))
    fresh = defaults(new)
    out = dict(carry.values)
    for old_key, new_key in mapping.items():
        if old_key not in carry.removed or new_key not in carry.new or new_key not in out:
            continue
        if repr(out[new_key]) == repr(fresh[new_key]):  # untouched (NaN == NaN here)
            out[new_key] = carry.removed[old_key]
    return out


__all__ = [
    "ADS",
    "ATTRIBUTES",
    "Built",
    "CarryOver",
    "ExchangeLine",
    "FILM",
    "MIXED",
    "NotationError",
    "Parsed",
    "Rename",
    "Rendered",
    "SOL",
    "SOLUTION",
    "SURFACE",
    "Scheme",
    "Step",
    "Transfer",
    "Variable",
    "apply_rename",
    "build",
    "carry_over",
    "defaults",
    "from_model",
    "inactive",
    "parse",
    "render",
    "scheme_of",
    "values_of",
    "variables",
]
