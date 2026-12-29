"""
scheme.py — a MechanismSpec drawn as a reaction scheme (Graphviz DOT), and its pH view.

The builder shows the mechanism being edited as a diagram above its tables. The diagram draws
reactions, not mere connections:

- an electron transfer is a vertical electrode couple, ox above red, whatever its
  kinetics, labelled "ET1 · +n e⁻ (+m H⁺)", E⁰ and the kinetics;
- a chemical step is horizontal. A + B → C, 2 B → A + C and 2 A → A₂ go through a
  reaction junction (a small box naming the step), so the stoichiometry is the one the
  engine runs, with "×2" on the edge of a doubled reactant; A → B, A ⇌ B and a protonation
  are one edge. Every edge carries its reaction id (ET1, C2).
- missing, invalid and derived are told apart by line style **and** a text mark (dashed
  "missing: …", dotted "invalid", bold "derived"); colour only repeats them.

Layout: each species gets a rank (row). A transfer puts red one row below ox; a chemical
step keeps its species on one row. Constraints are applied in that order (transfers
first) with a weighted union-find; one that contradicts the rows already fixed is
dropped, and its edge is drawn without constraining the layout. A square scheme then
lays out as a square, an ECE as a staircase, and anything else falls back to Graphviz's
own placement within those rows.

Two views: "entered" shows the constants as typed (E⁰ at pH_ref, intrinsic k, bulk
totals); "at pH" shows what the engine runs at the mechanism's pH (MechanismSpec.at_pH):
effective E⁰′, effective rates, bulk split at equilibrium; a cycle-derived pKa is
labelled as such in both.

Inputs:  a MechanismSpec, complete or a draft (never raises on a draft).
Outputs: a DOT string for st.graphviz_chart (`to_dot`); text lines of the pH view
         (`ph_lines`); the row of each species (`ranks`), for tests.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace

from .mechanism import ChemicalStep, ElectronTransfer, MechanismSpec
from .tables import MHC, NERNST, _g, k_units, kinetics_of

ENTERED, AT_PH = "entered", "at_pH"
VIEWS = {ENTERED: "Entered parameters", AT_PH: "At this pH"}
COMPLETE, MISSING, INVALID, DERIVED = "complete", "missing", "invalid", "derived"
# Line style and colour of each status. The style and the text mark carry the meaning;
# the colour (dark enough on white) only repeats it.
STYLE = {COMPLETE: "solid", MISSING: "dashed", INVALID: "dotted", DERIVED: "bold"}
COLOUR = {COMPLETE: "#2E2E2E", MISSING: "#9A5B00", INVALID: "#B00020", DERIVED: "#0D52A0"}
# One legend entry per line style; a diagram lists only the styles it uses (an ECE draft
# should not explain "bold: derived").
LEGEND_ENTRIES = {
    COMPLETE: "solid: complete",
    MISSING: "dashed: value missing",
    INVALID: "dotted: invalid (see 'To fix')",
    DERIVED: "bold: derived from the square",
}
# Kinds whose stoichiometry a single arrow cannot show: two reactants, or one taken twice.
DOUBLED = {"dimerization", "disproportionation"}
# A problem string of MechanismSpec.problems() that names its step: "ET2: ...",
# "C1 (dimerization): ...", "C1/C2: the square does not close ...", and lumping's
# "ET1/ET2: parallel transfers ...": the tag matches those forms too, not only "C/C".
_TAG = re.compile(r"^((?:ET|C)\d+(?:/(?:ET|C)\d+)*)[:\s(]")
# Exceptions a hand-built or half-typed spec can raise in at_pH() or the checks.
_DRAFT_ERRORS = (ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError,
                 ZeroDivisionError)  # fmt: skip


@dataclass
class _Mark:
    """What is wrong or special about one element: its status and the words for it."""

    missing: list[str] = field(default_factory=list)
    invalid: bool = False
    derived: bool = False

    @property
    def status(self) -> str:
        """The status that sets the line style: invalid, then missing, then derived."""
        if self.invalid:
            return INVALID
        if self.missing:
            return MISSING
        return DERIVED if self.derived else COMPLETE

    def text(self) -> list[str]:
        """The text marks, so the status is readable without the line style or colour."""
        out = []
        if self.invalid:
            out.append("✗ invalid: see 'To fix'")
        if self.missing:
            out.append("⚠ missing: " + ", ".join(self.missing))
        return out


# ---------------------------------------------------------------------- status of each step
_KEY_WORDS = {"E0": "E⁰", "k0": "k⁰", "alpha": "α", "lambda_eV": "λ", "k": "k", "kb": "k_b",
              "pKa": "pKa"}  # fmt: skip


def _marks(spec: MechanismSpec) -> tuple[dict[str, _Mark], set[str], str]:
    """Marks by id ('ET1', 'C2', 'S:<name>'), the names of species that are invalid, and a
    note when the checks themselves could not run on this draft ("" when they did)."""
    marks: dict[str, _Mark] = {}

    def mark(tag: str) -> _Mark:
        return marks.setdefault(tag, _Mark())

    try:
        missing = spec.missing()
    except _DRAFT_ERRORS:
        missing = []
    for key in missing:
        head, _, what = key.partition(".")
        if head == "D":
            mark(f"S:{what}").missing.append("D")
        else:
            mark(head).missing.append(_KEY_WORDS.get(what, what))
    note = ""
    try:
        problems = spec.problems(include_missing=False)
    except _DRAFT_ERRORS as exc:
        # A value the checks cannot even compare (n = None in a hand-built draft; the
        # tables never give one). Say so, rather than draw every step as if it were fine.
        problems = []
        note = f"checks not run on this draft ({type(exc).__name__}): marks incomplete"
    for p in problems:
        m = _TAG.match(p)
        if m:
            for tag in m.group(1).split("/"):
                mark(tag).invalid = True
    names = [_txt(s.name) for s in spec.species]
    bad_species = {n for n in names if names.count(n) > 1}
    bad_species |= {_txt(s.name) for s in spec.species if _negative(s.c_mM)}
    for i, c in enumerate(spec.chemistry, 1):
        # Derived only once the cycle gives a number: NaN means its inputs are still empty
        # (otherwise it would be drawn bold, "derived", with pKa = ?).
        if c.kind == "protonation" and c.pKa is None and _finite(_cycle(spec, i)):
            mark(f"C{i}").derived = True
    return marks, bad_species, note


def _finite(x) -> bool:
    """True for a finite number."""
    try:
        return math.isfinite(x)
    except TypeError:
        return False


def _txt(x) -> str:
    """A name as text for the drawing: None is empty, anything else as written."""
    return "" if x is None else str(x)


def _seq(x) -> tuple[str, ...]:
    """Reactants or products as a tuple of names, whatever a hand-built draft holds."""
    if x is None:
        return ()
    if isinstance(x, str):
        return (x,)
    try:
        return tuple(_txt(v) for v in x)
    except TypeError:
        return (_txt(x),)


def _clean(spec: MechanismSpec) -> MechanismSpec:
    """The spec with every name and kind as text, for drawing only (the checks and at_pH
    run on the spec as given): an int name, a None reactant or kind cannot break a label."""
    return replace(
        spec,
        name=_txt(spec.name),
        species=tuple(replace(s, name=_txt(s.name)) for s in spec.species),
        transfers=tuple(replace(t, ox=_txt(t.ox), red=_txt(t.red)) for t in spec.transfers),
        chemistry=tuple(
            replace(c, kind=_txt(c.kind), reactants=_seq(c.reactants), products=_seq(c.products),
                    active_form=_txt(c.active_form))
            for c in spec.chemistry
        ),
    )  # fmt: skip


def _negative(x) -> bool:
    """True for a number below zero; a draft's None or text is not judged here."""
    try:
        return x < 0
    except TypeError:
        return False


def _cycle(spec: MechanismSpec, i: int) -> float | None:
    """pKa of chemical step i (1-based), given or derived; None when neither is known."""
    try:
        return spec.cycle_pKa(i - 1)
    except _DRAFT_ERRORS:
        return None


# ---------------------------------------------------------------------- layout
class _Rows:
    """Weighted union-find: rank(x) - rank(root) is kept for every node, so a constraint
    rank(b) - rank(a) = d either joins two groups or is checked against them."""

    def __init__(self) -> None:
        self.parent: dict[str, str] = {}
        self.offset: dict[str, int] = {}

    def find(self, x: str) -> tuple[str, int]:
        """(root, rank(x) - rank(root))."""
        self.parent.setdefault(x, x)
        self.offset.setdefault(x, 0)
        if self.parent[x] == x:
            return x, 0
        root, off = self.find(self.parent[x])
        self.parent[x] = root
        self.offset[x] += off
        return root, self.offset[x]

    def constrain(self, a: str, b: str, d: int) -> bool:
        """Ask rank(b) = rank(a) + d; False (nothing changed) if the rows already disagree."""
        ra, oa = self.find(a)
        rb, ob = self.find(b)
        if ra == rb:
            return ob - oa == d
        self.parent[rb] = ra
        self.offset[rb] = oa + d - ob
        return True

    def ranks(self) -> dict[str, int]:
        """Rank of every node, the top row of each connected group at 0."""
        raw = {x: self.find(x) for x in self.parent}
        top: dict[str, int] = {}
        for root, off in raw.values():
            top[root] = min(top.get(root, off), off)
        return {x: off - top[root] for x, (root, off) in raw.items()}


@dataclass
class _Edge:
    """One drawn edge; `fits` is False when its row constraint was dropped."""

    tail: str
    head: str
    label: str
    status: str
    both: bool = False  # ⇌: arrowheads at both ends
    fits: bool = True
    arrow: bool = True  # False: the edge into a junction carries no arrowhead


@dataclass
class _Node:
    """One drawn node: a species (or a reference to an unknown one), a junction, a sink."""

    id: str
    label: str
    status: str = COMPLETE
    shape: str = "box"


class _Scheme:
    """Nodes, edges and rows of a mechanism in one view; rendered by to_dot."""

    def __init__(self, spec: MechanismSpec, view: str) -> None:
        self.spec = _clean(spec)  # drawn; checks and at_pH run on `spec` as given
        self.view = view
        self.nodes: dict[str, _Node] = {}
        self.edges: list[_Edge] = []
        self.rows = _Rows()
        self.note = ""
        self.eff: MechanismSpec | None = None
        if view == AT_PH and spec.pH_dependent:
            try:
                self.eff = spec.at_pH()
            except _DRAFT_ERRORS as exc:
                self.note = f"not resolvable at a pH yet: {exc}"
        self.marks, self.bad_species, self.checks_note = _marks(spec)
        self._ids: dict[str, str] = {}
        self._extra = 0
        for k, s in enumerate(self.spec.species):
            if s.name in self._ids:  # a duplicate name: drawn once, marked invalid
                continue
            self._ids[s.name] = f"s{k}"
            self.nodes[f"s{k}"] = self._species_node(f"s{k}", k)
            self.rows.find(f"s{k}")
        for i, t in enumerate(self.spec.transfers, 1):
            self._transfer(i, t)
        for i, c in enumerate(self.spec.chemistry, 1):
            self._step(i, c)
        self.lumped: list[str] = []
        if self.eff is not None and any(c.fast for c in spec.chemistry):
            self._lump()

    def _lump(self) -> None:
        """The model the engine runs when fast steps are lumped (the pH view must not show the
        constants before lumping as what runs: a merged couple's E⁰′ moves).
        """
        from . import lumping
        from .tables import describe

        try:
            reduced = lumping.reduce(self.eff).spec
        except _DRAFT_ERRORS as exc:
            self.lumped = [f"Fast steps cannot be lumped yet: {exc}"]
            return
        self.lumped = [
            "Fast steps are lumped into equilibria before the run; the engine runs:",
            *(f"  {line}" for line in describe(reduced)),
        ]

    # ------------------------------------------------------------------ nodes
    def _species_node(self, nid: str, k: int) -> _Node:
        """A species: name, D and bulk concentration (entered, or split at this pH)."""
        s = self.spec.species[k]
        mark = self.marks.get(f"S:{s.name}", _Mark())
        if s.name in self.bad_species:
            mark.invalid = True
        lines = [s.name or "?", f"D = {_g(s.D_cm2_s)} cm²/s"]
        c = s.c_mM
        if self.eff is not None:
            c_eff = self.eff.species[k].c_mM
            if _differs(c_eff, c):
                lines.append(f"bulk {_g(c_eff)} mM at pH {_g(self.spec.pH, 'g')}")
                lines.append(f"(entered {_g(c)} mM)")
            elif _positive(c):
                lines.append(f"bulk {_g(c)} mM")
        elif _positive(c) or not isinstance(c, (int, float)):
            lines.append(f"bulk {_g(c)} mM")
        return _Node(nid, "\n".join(lines + mark.text()), mark.status)

    def _ref(self, name: str) -> str:
        """Node id of a species named by a step; an unknown or empty name gets its own
        dotted node, so the step is still drawn and the gap is visible."""
        if name and name in self._ids:
            return self._ids[name]
        self._extra += 1
        nid = f"u{self._extra}"
        why = "✗ not in the species table" if name else "✗ name missing"
        self.nodes[nid] = _Node(nid, f"{name or '?'}\n{why}", INVALID)
        if name:  # every later mention of the same unknown name reuses this node
            self._ids[name] = nid
        self.rows.find(nid)
        return nid

    # ------------------------------------------------------------------ transfers
    def _transfer(self, i: int, t: ElectronTransfer) -> None:
        """ox above red, one edge carrying the couple's label."""
        tag = f"ET{i}"
        mark = self.marks.get(tag, _Mark())
        ox, red = self._ref(t.ox), self._ref(t.red)
        fits = ox != red and self.rows.constrain(ox, red, 1)
        label = [self._et_head(tag, t), *self._et_values(i, t), *mark.text()]
        self.edges.append(_Edge(ox, red, "\n".join(label), mark.status, both=True, fits=fits))

    @staticmethod
    def _et_head(tag: str, t: ElectronTransfer) -> str:
        """'ET1 · +e⁻', 'ET1 · +2 e⁻ (+2 H⁺)': a count of one is not written."""
        h = f" (+{_count(t.protons)}H⁺)" if t.protons else ""
        return f"{tag} · +{_count(t.n)}e⁻{h}"

    def _et_values(self, i: int, t: ElectronTransfer) -> list[str]:
        """E⁰ (entered or effective) and the kinetics of transfer i."""
        out = []
        if self.eff is not None and t.protons:
            pH = _g(self.spec.pH, "g")
            out.append(f"E⁰′ = {_g(self.eff.transfers[i - 1].E0, '.3f')} V at pH {pH}")
            out.append(f"(E⁰ = {_g(t.E0, '.3f')} V at pH_ref {_g(self.spec.pH_ref, 'g')})")
        elif t.protons:
            out.append(f"E⁰ = {_g(t.E0, '.3f')} V at pH_ref {_g(self.spec.pH_ref, 'g')}")
        else:
            out.append(f"E⁰ = {_g(t.E0, '.3f')} V")
        kinetics = kinetics_of(t)
        if kinetics == NERNST:
            out.append("Nernstian")
        elif kinetics == MHC:
            out.append(f"MHC: k⁰ = {_g(t.k0_cm_s)} cm/s, λ = {_g(t.lambda_eV, 'g')} eV")
        else:
            out.append(f"BV: k⁰ = {_g(t.k0_cm_s)} cm/s, α = {_g(t.alpha, 'g')}")
        return out

    # ------------------------------------------------------------------ chemistry
    def _step(self, i: int, c: ChemicalStep) -> None:
        """A chemical step: one horizontal edge, or a junction for honest stoichiometry."""
        tag = f"C{i}"
        mark = self.marks.get(tag, _Mark())
        status = mark.status
        label = [*self._step_values(i, c), *mark.text()]
        both = c.kind in ("reversible", "protonation")
        reactants = [self._ref(r) for r in c.reactants] or [self._ref("")]
        products = [self._ref(p) for p in c.products]
        if not products:  # an inactive product, its own sink node on the same row
            self._extra += 1
            sink = f"z{self._extra}"
            self.nodes[sink] = _Node(sink, "∅ (inactive)", COMPLETE, shape="plaintext")
            products = [sink]
        doubled = c.kind in DOUBLED
        if len(reactants) == 1 and len(products) == 1 and not doubled:
            a, b = reactants[0], products[0]
            fits = a != b and self.rows.constrain(a, b, 0)
            head = f"{tag} · {self._kind_words(c)}"
            self.edges.append(_Edge(a, b, "\n".join([head, *label]), status, both, fits))
            return
        # Junction: a small box naming the step, every species joined to it by an edge.
        j = f"j{i}"
        self.nodes[j] = _Node(j, "\n".join([f"{tag} · {_equation(c)}", *label]), status)
        self.rows.find(j)
        for r in reactants:
            fits = self.rows.constrain(j, r, 0)
            times = " ×2" if doubled else ""
            self.edges.append(_Edge(r, j, f"{tag}{times}", status, fits=fits, arrow=False))
        for p in products:
            fits = self.rows.constrain(j, p, 0)
            self.edges.append(_Edge(j, p, tag, status, both, fits))

    @staticmethod
    def _kind_words(c: ChemicalStep) -> str:
        """Short name of a one-edge step."""
        return {"protonation": "+H⁺ (protonation)", "reversible": "reversible"}.get(
            c.kind, c.kind.replace("_", " ")
        )

    def _step_values(self, i: int, c: ChemicalStep) -> list[str]:
        """Rate constants (entered or effective), the pH gate, a fast mark."""
        unit, kb_unit = k_units(c.kind)
        eff = self.eff.chemistry[i - 1] if self.eff is not None else None
        pH = _g(self.spec.pH, "g")
        out = []
        if c.kind == "protonation":
            pKa = _cycle(self.spec, i)
            src = " (derived from the square)" if c.pKa is None and _finite(pKa) else ""
            if c.pKa is None and pKa is not None and not _finite(pKa):
                src = " (to be derived from the square)"
            if eff is not None:
                out.append(f"k_f = k·10^-pH = {_g(eff.k)} s⁻¹ at pH {pH}")
                out.append(f"k_b = k·10^-pKa = {_g(eff.kb)} s⁻¹")
            else:
                out.append(f"k = {_g(c.k)} {unit}")
            out.append(f"pKa = {_g(pKa)}{src}" if pKa is not None else "pKa = ?")
        else:
            if eff is not None and c.pKa is not None:
                out.append(f"k_eff = {_g(eff.k)} {unit} at pH {pH} (k = {_g(c.k)})")
                if kb_unit is not None:
                    out.append(f"k_b,eff = {_g(eff.kb)} {kb_unit} (k_b = {_g(c.kb)})")
            elif kb_unit is not None:
                out.append(f"k_f = {_g(c.k)} {unit}, k_b = {_g(c.kb)} {kb_unit}")
            else:
                out.append(f"k = {_g(c.k)} {unit}")
            if c.pKa is not None:
                out.append(f"only the {c.active_form} form reacts (pKa {_g(c.pKa, 'g')})")
        if c.fast:
            out.append("fast: lumped as an equilibrium")
        return out


def _equation(c: ChemicalStep) -> str:
    """The step's equation as the engine reads it, '2 B → A + C'."""
    lhs = " + ".join(c.reactants) or "?"
    if c.kind in DOUBLED:
        lhs = f"2 {c.reactants[0] if c.reactants else '?'}"
    elif c.kind == "protonation":
        lhs += " + H⁺"
    rhs = " + ".join(c.products) or "∅"
    arrow = "⇌" if c.kind in ("reversible", "protonation") else "→"
    return f"{lhs} {arrow} {rhs}"


def _positive(x) -> bool:
    """True for a number above zero (a bulk worth showing)."""
    try:
        return x > 0
    except TypeError:
        return False


def _differs(a, b) -> bool:
    """True when two concentrations differ beyond rounding (both numbers)."""
    try:
        return not math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
    except TypeError:
        return False


# ---------------------------------------------------------------------- DOT
def _q(text: str) -> str:
    """A DOT double-quoted string; newlines become centred line breaks."""
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n") + '"'


def to_dot(spec: MechanismSpec, view: str = ENTERED, legend: bool = False) -> str:
    """The mechanism as a Graphviz DOT digraph, for st.graphviz_chart.

    view: ENTERED (constants as typed) or AT_PH (what runs at spec.pH). legend: add a line
    explaining the line styles used, if any (the app shows `legend()` as a caption).
    """
    s = _Scheme(spec, view)
    title = spec.name or "mechanism"
    if view == AT_PH:
        if s.eff is not None:
            title += f" · at pH {_g(spec.pH, 'g')}"
        elif s.note:
            title += f" · {s.note}"
        else:
            title += " · pH-independent: as entered"
        if s.lumped:
            title += " · fast steps lumped before the run: see the text below"
    if s.checks_note:
        title += f" · {s.checks_note}"
    lines = [
        "digraph scheme {",
        f"  graph [rankdir=TB, bgcolor=white, nodesep=0.6, ranksep=0.7, labelloc=b, "
        f"fontname=Helvetica, fontsize=12, label={_q(title)}];",
        '  node [fontname=Helvetica, fontsize=11, margin="0.12,0.06"];',
        "  edge [fontname=Helvetica, fontsize=9];",
    ]
    for n in s.nodes.values():
        style = "rounded" if n.shape == "box" and not n.id.startswith("j") else ""
        if n.shape != "plaintext":
            style = ",".join(x for x in (style, STYLE[n.status]) if x)
        if n.id.startswith("j"):
            attrs = f"shape=box, fontsize=9, style={_q(style)}"
        else:
            attrs = f"shape={n.shape}" + (f", style={_q(style)}" if style else "")
        colour = COLOUR[n.status]
        lines.append(f"  {n.id} [label={_q(n.label)}, {attrs}, color={_q(colour)}, "
                     f"fontcolor={_q(colour)}];")  # fmt: skip
    for e in s.edges:
        colour = _q(COLOUR[e.status])
        attrs = [f"label={_q(e.label)}", f"style={STYLE[e.status]}", f"color={colour}",
                 f"fontcolor={colour}"]  # fmt: skip
        if e.both:
            attrs.append("dir=both")
        elif not e.arrow:
            attrs.append("arrowhead=none")
        if not e.fits:
            attrs.append("constraint=false")
        lines.append(f"  {e.tail} -> {e.head} [{', '.join(attrs)}];")
    by_rank: dict[int, list[str]] = {}
    for nid, r in s.rows.ranks().items():
        by_rank.setdefault(r, []).append(nid)
    for r in sorted(by_rank):
        members = sorted(by_rank[r], key=_order(s))
        lines.append(f"  {{rank=same; {'; '.join(members)};}}")
    if by_rank.get(0):
        # Graphviz (also the WebAssembly build st.graphviz_chart uses) leaves the labels of
        # flat edges on the top row outside the picture's bounding box, so they are cut off.
        # An invisible anchor above that row makes room for them.
        lines.append("  top [style=invis, shape=point, width=0.01];")
        lines.append("  {rank=min; top;}")
        lines += [f"  top -> {nid} [style=invis];" for nid in sorted(by_rank[0], key=_order(s))]
    key = _legend(s)
    if legend and key:
        lines.append(f"  legend [shape=plaintext, fontsize=9, label={_q(key)}];")
        lines.append("  {rank=sink; legend;}")
    lines.append("}")
    return "\n".join(lines) + "\n"


def _count(n) -> str:
    """'' for one (+e⁻, +H⁺), '2 ' for two (+2 e⁻), as a draft writes it otherwise."""
    return "" if n == 1 else f"{_g(n, 'g')} "


def _legend(s: _Scheme) -> str:
    """The line styles this diagram uses, in a fixed order; "" when every element is
    complete (nothing to explain)."""
    used = {n.status for n in s.nodes.values() if n.shape != "plaintext"}
    used |= {e.status for e in s.edges}
    if used <= {COMPLETE}:
        return ""
    return " · ".join(text for status, text in LEGEND_ENTRIES.items() if status in used)


def legend(spec: MechanismSpec, view: str = ENTERED) -> str:
    """The legend of to_dot(spec, view): only the line styles it draws; "" if none needs
    explaining. The app shows it as a caption under the diagram."""
    return _legend(_Scheme(spec, view))


def _order(s: _Scheme):
    """Sort key keeping nodes in the order they were made (species table order first)."""
    order = {nid: k for k, nid in enumerate(s.nodes)}
    return lambda nid: order.get(nid, len(order))


def ranks(spec: MechanismSpec) -> dict[str, int]:
    """Row of every species named in the species table (0 = top of its group)."""
    s = _Scheme(spec, ENTERED)
    rows = s.rows.ranks()
    return {name: rows[nid] for name, nid in s._ids.items() if nid.startswith("s")}


def ph_lines(spec: MechanismSpec) -> list[str]:
    """The 'At this pH' view as text, one line per transfer, step and pH-split species:
    the textual equivalent of to_dot(spec, AT_PH)."""
    s = _Scheme(spec, AT_PH)
    if not spec.pH_dependent:
        return ["No step depends on the pH: the entered constants are the ones that run."]
    if s.eff is None:
        return [f"At this pH: {s.note}"]
    shown = s.spec  # names as text
    out = [f"At pH {_g(spec.pH, 'g')} (E⁰ entered at pH_ref {_g(spec.pH_ref, 'g')}):"]
    for i, t in enumerate(shown.transfers, 1):
        out.append(f"{_Scheme._et_head(f'ET{i}', t)}: " + "; ".join(s._et_values(i, t)))
    for i, c in enumerate(shown.chemistry, 1):
        out.append(f"C{i} · {_equation(c)}: " + "; ".join(s._step_values(i, c)))
    for k, sp in enumerate(shown.species):
        c_eff = s.eff.species[k].c_mM
        if _differs(c_eff, sp.c_mM):
            out.append(f"{sp.name}: bulk {_g(c_eff)} mM at equilibrium (entered {_g(sp.c_mM)} mM)")
    return out + s.lumped


__all__ = ["AT_PH", "ENTERED", "LEGEND_ENTRIES", "VIEWS", "legend", "ph_lines", "ranks", "to_dot"]
