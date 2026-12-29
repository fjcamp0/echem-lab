"""Reaction scheme (scheme.py): DOT snapshots of every template, layout, marks, pH view.

The snapshots in tests/snapshots/scheme/ are the DOT the builder hands to st.graphviz_chart.
After an intended change of the drawing, rewrite them with
`ECHEMLAB_UPDATE_SNAPSHOTS=1 pytest tests/test_scheme.py` and look at the diff (and at a
rendering of it) before committing.
"""

import math
import os
import re
from dataclasses import replace
from pathlib import Path

import pytest
from _drafts import blank

from echemlab import scheme
from echemlab.mechanism import (
    F_RT_25C,
    TEMPLATES,
    ChemicalStep,
    ElectronTransfer,
    MechanismSpec,
    SpeciesSpec,
    from_chemistry,
)
from echemlab.params import Chemistry

SNAPSHOTS = Path(__file__).parent / "snapshots" / "scheme"
SLOPE = math.log(10) / F_RT_25C  # V per pH unit, 59.16 mV


def _partial() -> MechanismSpec:
    """A draft: a disproportionation (complete) and an A + B → C step whose second
    reactant is not in the species table and whose k is still empty."""
    return MechanismSpec(
        "partial",
        (SpeciesSpec("A", 1e-5, 1.0), SpeciesSpec("B", 1e-5), SpeciesSpec("C", math.nan)),
        (ElectronTransfer("A", "B", 0.1),),
        (
            ChemicalStep("disproportionation", ("B",), ("A", "C"), 1e3),
            ChemicalStep("second_order", ("B", "Z"), ("C",), math.nan),
        ),
    )


def _dimerization() -> MechanismSpec:
    """EC2 dimerization, illustrative values: A + e⁻ ⇌ B, 2 B → P."""
    return MechanismSpec(
        "Dimerization (illustrative values)",
        (SpeciesSpec("A", 1e-5, 1.0), SpeciesSpec("B", 1e-5), SpeciesSpec("P", 5e-6)),
        (ElectronTransfer("A", "B", -0.5),),
        (ChemicalStep("dimerization", ("B",), ("P",), 1e4),),
    )


def _disproportionation() -> MechanismSpec:
    """DISP, illustrative values: A + e⁻ ⇌ B, B + e⁻ ⇌ C, 2 B → A + C."""
    return MechanismSpec(
        "Disproportionation (illustrative values)",
        (SpeciesSpec("A", 1e-5, 1.0), SpeciesSpec("B", 1e-5), SpeciesSpec("C", 1e-5)),
        (ElectronTransfer("A", "B", -0.5), ElectronTransfer("B", "C", -0.3)),
        (ChemicalStep("disproportionation", ("B",), ("A", "C"), 1e5),),
    )


CASES = {
    "E": lambda: from_chemistry(Chemistry()),
    "EC": lambda: from_chemistry(Chemistry(mechanism="EC")),
    "EC_prime": lambda: from_chemistry(Chemistry(mechanism="EC'")),
    # The snapshots draw the templates as empty drafts (dashed, "missing: D"), the case the
    # scheme's marks are for; the shipped templates carry values (see blank in _drafts.py).
    "ECE": lambda: blank(TEMPLATES["ECE"]()),
    "EE": lambda: blank(TEMPLATES["EE"]()),
    "dopamine": lambda: blank(TEMPLATES["Dopamine (2e⁻/2H⁺, cyclization)"]()),
    "square": lambda: blank(TEMPLATES["Square scheme (1e⁻/1H⁺)"]()),
    # The solid, valued rendering of a template as shipped.
    "ECE_shipped": lambda: TEMPLATES["ECE"](),
    "dopamine_shipped": lambda: TEMPLATES["Dopamine (2e⁻/2H⁺, cyclization)"](),
    "partial": _partial,
    "dimerization": _dimerization,
    "disproportionation": _disproportionation,
}


def _views(name: str) -> list[str]:
    """Both views for a pH-dependent case, the entered one otherwise."""
    return [scheme.ENTERED, scheme.AT_PH] if CASES[name]().pH_dependent else [scheme.ENTERED]


@pytest.mark.parametrize(
    "name, view", [(n, v) for n in CASES for v in _views(n)], ids=lambda x: str(x)
)
def test_to_dot_matches_its_snapshot(name, view):
    """Every template (and a partial draft) draws exactly the recorded DOT."""
    dot = scheme.to_dot(CASES[name](), view)
    path = SNAPSHOTS / f"{name}.{view}.dot"
    if os.environ.get("ECHEMLAB_UPDATE_SNAPSHOTS") == "1":
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(dot, encoding="utf-8")
    assert dot == path.read_text(encoding="utf-8")
    assert "nan" not in dot.lower()
    assert dot.count("{") == dot.count("}")


def test_square_lays_out_as_a_square_and_ece_as_a_staircase():
    """Transfers stack ox above red, chemical steps keep one row."""
    assert scheme.ranks(CASES["square"]()) == {"Ox": 0, "Red": 1, "HOx": 0, "HRed": 1}
    assert scheme.ranks(CASES["ECE"]()) == {"A": 0, "B": 1, "C": 1, "D": 2}
    # Dopamine is an oxidation: the staircase climbs (DA → DAQ, cyclized LDAC → DAC).
    assert scheme.ranks(CASES["dopamine"]()) == {"DA": 2, "DAQ": 1, "LDAC": 1, "DAC": 0}
    assert scheme.ranks(CASES["EE"]()) == {"C": 0, "B": 1, "A": 2}


def test_a_step_that_contradicts_the_rows_does_not_constrain_the_layout():
    """EC': Red → Ox cannot keep one row with the couple Ox over Red, so its edge is
    drawn with constraint=false (the generic fallback) and the couple stays vertical."""
    dot = scheme.to_dot(CASES["EC_prime"]())
    et = next(line for line in dot.splitlines() if "ET1" in line)
    c1 = next(line for line in dot.splitlines() if "C1" in line)
    assert "constraint=false" not in et and "constraint=false" in c1
    assert scheme.ranks(CASES["EC_prime"]()) == {"Ox": 0, "Red": 1}


def test_junctions_keep_the_stoichiometry():
    """2 B → A + C and B + Z → C go through a junction; the doubled reactant says ×2."""
    dot = scheme.to_dot(_partial())
    assert 'j1 [label="C1 · 2 B → A + C' in dot
    assert re.search(r's1 -> j1 \[label="C1 ×2".*arrowhead=none', dot)
    assert 's0 [label="A' in dot and "j1 -> s0" in dot and "j1 -> s2" in dot
    assert 'j2 [label="C2 · B + Z → C' in dot
    assert "s1 -> j2" in dot and "u1 -> j2" in dot and "j2 -> s2" in dot
    # every edge names its reaction
    for line in dot.splitlines():
        if "->" in line and "style=invis" not in line:  # not the layout anchor
            assert re.search(r'label="(ET|C)\d', line), line


def test_missing_invalid_and_derived_have_a_line_style_and_words():
    """Not by colour alone: dashed + 'missing', dotted + '✗', bold + 'derived'."""
    dot = scheme.to_dot(_partial())
    lines = dot.splitlines()
    z = next(line for line in lines if line.startswith("  u1 "))
    assert "not in the species table" in z and "dotted" in z
    j2 = next(line for line in lines if line.startswith("  j2 "))
    assert "invalid" in j2 and "missing: k" in j2 and "dotted" in j2
    c = next(line for line in lines if line.startswith("  s2 "))  # D of C empty
    assert "missing: D" in c and "dashed" in c
    j1 = next(line for line in lines if line.startswith("  j1 "))
    assert "missing" not in j1 and "invalid" not in j1 and "solid" in j1
    sq = _square_filled()
    c2 = next(line for line in scheme.to_dot(sq).splitlines() if "C2 ·" in line)
    assert "derived from the square" in c2 and "style=bold" in c2


def _square_filled(**kw) -> MechanismSpec:
    """The square template with illustrative constants: pKa(HOx) 7 given, pKa(HRed)
    derived; E⁰ 0.2 V (Ox/Red) and 0.3 V (HOx/HRed)."""
    spec = TEMPLATES["Square scheme (1e⁻/1H⁺)"]()
    species = tuple(replace(s, D_cm2_s=1e-5) for s in spec.species)
    transfers = (replace(spec.transfers[0], E0=0.2), replace(spec.transfers[1], E0=0.3))
    chemistry = (replace(spec.chemistry[0], k=1e10, pKa=7.0),
                 replace(spec.chemistry[1], k=1e10))  # fmt: skip
    return replace(spec, species=species, transfers=transfers, chemistry=chemistry, **kw)


def test_at_ph_view_shows_what_runs():
    """E⁰′ moves 59 mV/pH per H⁺/e⁻, a gated k is k·f, the bulk splits by the pKa, and a
    derived pKa says so; the text view agrees with the diagram."""
    dop = TEMPLATES["Dopamine (2e⁻/2H⁺, cyclization)"]()
    dop = replace(
        dop,
        transfers=tuple(replace(t, E0=0.75) for t in dop.transfers),
        chemistry=(replace(dop.chemistry[0], k=0.1, pKa=9.0),),
    )
    dot = scheme.to_dot(dop, scheme.AT_PH)
    e_eff = 0.75 - SLOPE * 7.0  # 2 H⁺ / 2 e⁻ from pH_ref 0 to pH 7
    assert f"E⁰′ = {e_eff:.3f} V at pH 7" in dot and "E⁰ = 0.750 V at pH_ref 0" in dot
    k_eff = 0.1 / (1 + 10 ** (9.0 - 7.0))
    assert f"k_eff = {k_eff:.3g} s⁻¹ at pH 7 (k = 0.1)" in dot
    assert f"E⁰′ = {e_eff:.3f} V at pH 7" in "\n".join(scheme.ph_lines(dop))

    sq = _square_filled()
    dot = scheme.to_dot(sq, scheme.AT_PH)
    assert "bulk 0.5 mM at pH 7" in dot and "(entered 1 mM)" in dot  # pKa 7 at pH 7
    derived = 7.0 + (0.3 - 0.2) / SLOPE
    assert f"pKa = {derived:.3g} (derived from the square)" in dot
    assert f"k_f = k·10^-pH = {1e10 * 1e-7:.3g} s⁻¹ at pH 7" in dot
    text = scheme.ph_lines(sq)
    assert text[0] == "At pH 7 (E⁰ entered at pH_ref 0):"
    assert "Ox: bulk 0.5 mM at equilibrium (entered 1 mM)" in text
    # The entered view keeps the constants as typed.
    entered = scheme.to_dot(sq)
    assert "k = 1e+10 M⁻¹ s⁻¹" in entered and "bulk 1 mM" in entered and "E⁰′" not in entered


def test_at_ph_view_of_a_ph_independent_or_unresolvable_mechanism():
    """No pH dependence: the entered constants run; no pH set: the view says why."""
    ece = TEMPLATES["ECE"]()
    assert scheme.ph_lines(ece)[0].startswith("No step depends on the pH")
    assert "pH-independent: as entered" in scheme.to_dot(ece, scheme.AT_PH)
    no_ph = replace(_square_filled(), pH=None)
    assert "not resolvable at a pH yet" in scheme.to_dot(no_ph, scheme.AT_PH)
    assert scheme.ph_lines(no_ph)[0].startswith("At this pH: not resolvable")


DRAFTS = [
    replace(_partial(), transfers=(ElectronTransfer("", "", math.nan, n=None),)),
    replace(_partial(), chemistry=(ChemicalStep("dimerization", (), ()),)),
    replace(_partial(), chemistry=(ChemicalStep("bogus", ("A",), ("B",), None),)),
    replace(_partial(), species=(SpeciesSpec("A", None, None), SpeciesSpec("A", 1e-5, -1.0))),
    replace(
        _square_filled(),
        chemistry=(replace(_square_filled().chemistry[0], pKa=None), _square_filled().chemistry[1]),
    ),  # fmt: skip
    replace(_square_filled(), pH=float("nan")),
    MechanismSpec("empty", (), ()),
    # malformed entries: a None kind, an integer name, None among the reactants.
    replace(_partial(), chemistry=(ChemicalStep(None, ("B", None), None, 1.0),)),
    replace(
        _partial(),
        species=(SpeciesSpec(7, 1e-5, 1.0), SpeciesSpec("B", 1e-5)),
        transfers=(ElectronTransfer(7, "B", 0.1),),
    ),  # fmt: skip
]


@pytest.mark.parametrize("spec", DRAFTS, ids=range(len(DRAFTS)))
def test_drafts_never_raise(spec):
    """Empty names, None values, unknown kinds, duplicates, an underivable square: the
    builder draws what it can and marks the rest; it never crashes the page."""
    for view in (scheme.ENTERED, scheme.AT_PH):
        dot = scheme.to_dot(spec, view)
        assert dot.startswith("digraph scheme {") and dot.endswith("}\n")
    assert isinstance(scheme.ph_lines(spec), list)


def test_names_are_escaped_for_dot():
    """A quote or backslash in a species name cannot break the DOT string."""
    spec = MechanismSpec(
        'q"x', (SpeciesSpec('A"', 1e-5, 1.0), SpeciesSpec("B\\", 1e-5)),
        (ElectronTransfer('A"', "B\\", 0.0),),
    )  # fmt: skip
    dot = scheme.to_dot(spec)
    assert 'label="A\\"\\nD' in dot and 'label="B\\\\\\nD' in dot


def test_legend_is_optional():
    """The app shows the legend as a caption; a saved picture can carry it."""
    assert "legend" not in scheme.to_dot(CASES["ECE"]())
    assert 'label="dashed: value missing"' in scheme.to_dot(CASES["ECE"](), legend=True)


def test_legend_lists_only_the_styles_drawn():
    """No 'bold: derived' under an ECE; no legend when all is complete."""
    assert scheme.legend(CASES["E"]()) == ""
    assert "legend" not in scheme.to_dot(CASES["E"](), legend=True)
    assert scheme.legend(CASES["ECE"]()) == "dashed: value missing"
    assert scheme.legend(_partial()) == (
        "solid: complete · dashed: value missing · dotted: invalid (see 'To fix')"
    )
    assert scheme.legend(_square_filled()) == "solid: complete · bold: derived from the square"


def test_a_count_of_one_is_not_written():
    """+e⁻ for one electron, +2 e⁻ for two; the same for H⁺."""
    assert "ET1 · +e⁻\\n" in scheme.to_dot(CASES["ECE"]())
    dop = scheme.to_dot(CASES["dopamine"]())
    assert "ET1 · +2 e⁻ (+2 H⁺)" in dop
    one = MechanismSpec("x", (SpeciesSpec("O", 1e-5, 1.0), SpeciesSpec("R", 1e-5)),
                        (ElectronTransfer("O", "R", 0.1, protons=1),), pH=7.0)  # fmt: skip
    assert "ET1 · +e⁻ (+H⁺)" in scheme.to_dot(one)


@pytest.mark.parametrize(
    "spec, junction, edges",
    [
        # A + B → C: two reactant edges into the junction, one product edge out.
        (MechanismSpec("ab", (SpeciesSpec("O", 1e-5, 1.0), SpeciesSpec("A", 1e-5),
                              SpeciesSpec("B", 1e-5, 1.0), SpeciesSpec("C", 1e-5)),
                       (ElectronTransfer("O", "A", 0.0),),
                       (ChemicalStep("second_order", ("A", "B"), ("C",), 1e3),)),
         "C1 · A + B → C", ['s1 -> j1 [label="C1"', 's2 -> j1 [label="C1"', "j1 -> s3"]),
        # 2 B → P: one reactant edge marked ×2, one product.
        (_dimerization(), "C1 · 2 B → P", ['s1 -> j1 [label="C1 ×2"', "j1 -> s2"]),
        # 2 B → A + C: one reactant edge ×2, two products.
        (_disproportionation(), "C1 · 2 B → A + C",
         ['s1 -> j1 [label="C1 ×2"', "j1 -> s0", "j1 -> s2"]),
    ],
    ids=["A+B->C", "2B->P", "2B->A+C"],
)  # fmt: skip
def test_stoichiometry_is_honest(spec, junction, edges):
    """Every multi-species step goes through its junction, with exactly its own edges."""
    dot = scheme.to_dot(spec)
    assert f'j1 [label="{junction}' in dot
    drawn = [line.strip() for line in dot.splitlines() if "j1" in line and "->" in line]
    assert len(drawn) == len(edges)
    for edge in edges:
        assert any(line.startswith(edge) for line in drawn), edge


# ---------------------------------------------------------------------- Regressions
def test_ph_view_shows_the_lumped_model_the_engine_runs():
    """A fast B ⇌ HB at pH = pKa merges B and HB: the engine runs A/(B|HB) at
    E⁰′ = E⁰ − (RT/F)·ln(1/2) = 0.2 + 17.8 mV, not the entered 0.200 V."""
    spec = MechanismSpec(
        "lump", (SpeciesSpec("A", 1e-5, 1.0), SpeciesSpec("B", 1e-5), SpeciesSpec("HB", 1e-5)),
        (ElectronTransfer("A", "B", 0.2),),
        (ChemicalStep("protonation", ("B",), ("HB",), 1e10, pKa=7.0, fast=True),), pH=7.0,
    )  # fmt: skip
    lines = scheme.ph_lines(spec)
    e_run = 0.2 + math.log(2) / F_RT_25C
    assert "Fast steps are lumped into equilibria before the run; the engine runs:" in lines
    assert f"  ET1: A + 1 e⁻ ⇌ B|HB   (E⁰ = {e_run:.3f} V, Nernstian)" in lines
    assert "fast steps lumped before the run" in scheme.to_dot(spec, scheme.AT_PH)


def test_parallel_transfer_problems_mark_both_transfers():
    """lumping's 'ET1/ET2: parallel ... same α' problem marks both couples invalid."""
    sq = _square_filled()
    sq = replace(
        sq,
        transfers=(replace(sq.transfers[0], k0_cm_s=1e-2, alpha=0.4),
                   replace(sq.transfers[1], k0_cm_s=1e-2, alpha=0.6)),
        chemistry=tuple(replace(c, fast=True) for c in sq.chemistry),
    )  # fmt: skip
    assert any(p.startswith("ET1/ET2:") for p in sq.problems())
    ets = [line for line in scheme.to_dot(sq).splitlines() if "-> " in line and "ET" in line]
    assert len(ets) == 2 and all("style=dotted" in e and "invalid" in e for e in ets)


def test_checks_that_cannot_run_are_named_not_silent():
    """n = None makes problems() raise: the drawing says its marks are incomplete."""
    spec = replace(_partial(), transfers=(ElectronTransfer("A", "B", 0.1, n=None),))
    assert "checks not run on this draft (TypeError)" in scheme.to_dot(spec)


def test_an_underivable_pka_is_not_drawn_as_derived():
    """The blank square template's C2 pKa is NaN until E⁰ and the partner pKa are in: it reads
    'to be derived', and its edge is not bold."""
    dot = scheme.to_dot(blank(TEMPLATES["Square scheme (1e⁻/1H⁺)"]()))
    c2 = next(line for line in dot.splitlines() if "C2 ·" in line)
    assert "pKa = ? (to be derived from the square)" in c2 and "style=bold" not in c2
