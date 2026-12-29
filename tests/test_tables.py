"""Builder tables: every template survives spec -> tables -> spec unchanged."""

from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
from _drafts import blank

from echemlab.mechanism import TEMPLATES
from echemlab.tables import describe, spec_to_tables, tables_to_spec


@pytest.mark.parametrize("draft", [False, True], ids=["shipped", "blank"])
@pytest.mark.parametrize("name", list(TEMPLATES))
def test_templates_round_trip(name, draft):
    """The template as shipped and as an empty draft (NaN 'to fill in' values, the pKa
    gating of the dopamine step) both go through the tables unchanged."""
    spec = TEMPLATES[name]()
    spec = blank(spec) if draft else spec
    back, problems = tables_to_spec(
        spec.name, *spec_to_tables(spec), pH=spec.pH, pH_ref=spec.pH_ref, notes=spec.notes
    )
    # The tables have no reference column; the app sets it from the working reference
    # (sidebar.py:666).
    back = replace(back, reference=spec.reference)
    assert problems == []
    assert back.missing() == spec.missing()
    # NaN != NaN, so compare the structure and every filled-in value via missing()/repr.
    assert repr(back).replace("nan", "N") == repr(spec).replace("nan", "N")


def test_empty_rows_are_ignored_and_bad_cells_reported():
    """Blank rows added by the editor vanish; a non-integer n is reported, not crashed on."""
    sp, et, ch = spec_to_tables(TEMPLATES["ECE"]())
    sp = pd.concat([sp, pd.DataFrame([[None, None, None]], columns=sp.columns)])
    et["n"] = et["n"].astype(float)
    et.loc[0, "n"] = 1.5
    spec, problems = tables_to_spec("x", sp, et, ch)
    assert len(spec.species) == 4
    assert problems == ["ET1: n must be a whole number ≥ 1"]


def test_describe_reads_like_a_scheme():
    """The human-readable scheme names steps, protons and gating."""
    lines = describe(TEMPLATES["Dopamine (2e⁻/2H⁺, cyclization)"]())
    assert lines[0].startswith("ET1: DAQ + 2 e⁻ + 2 H⁺ ⇌ DA")
    assert "only base form" in lines[2]


# ------------------------------------------------------------------ drafts and R_u
def test_ru_survives_the_tables_and_the_yaml_round_trip():
    """tables_to_spec built the spec without Ru_ohm, so a mechanism loaded
    with R_u lost it silently. The value passed in is kept, and a mechanism file written
    from the builder reads back with it."""
    from dataclasses import replace

    from echemlab.config import mechanism_from_yaml, mechanism_to_yaml

    spec = replace(TEMPLATES["ECE"](), Ru_ohm=150.0)
    loaded = mechanism_from_yaml(mechanism_to_yaml(spec))
    assert loaded.Ru_ohm == 150.0
    back, problems = tables_to_spec(
        loaded.name, *spec_to_tables(loaded), loaded.pH, loaded.pH_ref, loaded.notes,
        Ru_ohm=loaded.Ru_ohm,
    )  # fmt: skip
    assert problems == [] and back.Ru_ohm == 150.0
    assert mechanism_from_yaml(mechanism_to_yaml(back)).Ru_ohm == 150.0
    # Without a value (the mixed model's solution side): no R_u, as before.
    assert tables_to_spec(spec.name, *spec_to_tables(spec))[0].Ru_ohm == 0.0


def _blanked_drafts():
    """Every template with one cell emptied (None or NaN) or holding junk, one at a time."""
    for name, make in TEMPLATES.items():
        tables = spec_to_tables(make())
        for t, df in enumerate(tables):
            for row in range(len(df)):
                for col in df.columns:
                    for value in (None, float("nan"), "?", float("inf")):
                        edited = [d.copy() for d in tables]
                        edited[t] = edited[t].astype(object)
                        edited[t].at[edited[t].index[row], col] = value
                        yield f"{name}/{t}/{row}/{col}/{value}", edited


def test_no_partial_draft_crashes_the_builder():
    """describe() indexed reactants[0] of a dimerization or
    disproportionation step, so emptying that cell crashed the page. Any single emptied or
    junk cell of any template is read, described, validated (ValueError at most) and
    saved without an exception."""
    from echemlab.config import mechanism_to_yaml

    for label, (sp, et, ch) in _blanked_drafts():
        spec, problems = tables_to_spec("draft", sp, et, ch)
        assert all(isinstance(p, str) for p in problems), label
        assert describe(spec), label
        mechanism_to_yaml(spec)
        try:
            spec.validate()
        except ValueError:
            pass


@pytest.mark.parametrize("kind", ["dimerization", "disproportionation"])
def test_an_emptied_reactant_is_a_problem_not_a_crash(kind):
    """The exact case above: the scheme line reads '2 ?' and the problem names the step."""
    spec = TEMPLATES["ECE"]()
    sp, et, ch = spec_to_tables(spec)
    ch.loc[0, "kind"] = kind
    ch.loc[0, "reactants"] = None
    draft, problems = tables_to_spec("draft", sp, et, ch)
    assert any(p.startswith("C1: name the reactant") for p in problems)
    assert any(line.startswith("C1: 2 ? →") for line in describe(draft))


def test_empty_names_and_kinds_are_reported():
    """A transfer with one side named, or a step with names but no kind, is a problem; a
    NaN name is empty, never a species called 'nan'."""
    sp, et, ch = spec_to_tables(TEMPLATES["ECE"]())
    sp = sp.astype(object)
    sp.loc[len(sp)] = [float("nan"), 1e-5, 0.0]
    et = et.astype(object)
    et.loc[0, "red"] = float("nan")
    ch = ch.astype(object)
    ch.loc[0, "kind"] = None
    spec, problems = tables_to_spec("draft", sp, et, ch)
    assert "nan" not in [s.name for s in spec.species]
    assert "ET1: name both the oxidised and the reduced species" in problems
    assert any(p.startswith("C1: choose a kind") for p in problems)


def test_a_bad_proton_count_is_reported():
    """H⁺ must be a whole number ≥ 0: 1.5 or -1 was truncated or accepted silently."""
    sp, et, ch = spec_to_tables(TEMPLATES["ECE"]())
    et = et.astype(object)
    et.loc[0, "H⁺"] = 1.5
    et.loc[1, "H⁺"] = -1
    _, problems = tables_to_spec("draft", sp, et, ch)
    assert "ET1: H⁺ must be a whole number ≥ 0" in problems
    assert "ET2: H⁺ must be a whole number ≥ 0" in problems


def test_junk_and_infinite_cells_are_reported_not_defaulted():
    """Junk α read as empty and became 0.5, junk H⁺ became 0, a junk
    'reversible' dropped k⁰, and an infinite D or E⁰ passed validate(). Each is now a
    problem naming the cell; a complete mechanism with one of them is not complete."""
    spec = TEMPLATES["ECE"]()
    cases = [
        (1, "α", "x", "ET1: α must be a finite number"),
        (1, "H⁺", "x", "ET1: H⁺ must be a whole number"),
        (1, "kinetics", "x", "ET1: choose the kinetics"),
        (1, "E⁰ (V)", float("inf"), "ET1: E⁰ (V) must be a finite number"),
        (0, "D (cm²/s)", "inf", "species A: D (cm²/s) must be a finite number"),
        (2, "k", "-inf", "C1: k must be a finite number"),
        (2, "fast", "yes", "C1: fast must be ticked or not"),
    ]
    for table, col, value, expected in cases:
        tables = [d.astype(object) for d in spec_to_tables(spec)]
        tables[table].loc[0, col] = value
        _, problems = tables_to_spec("draft", *tables)
        assert any(p.startswith(expected) for p in problems), (col, problems)


def test_describe_survives_none_in_a_hand_built_draft():
    """describe() formatted E⁰ and k with :.3f/:.3g, so a spec built by
    hand with None there raised TypeError; it now reads '?'."""
    from dataclasses import replace

    spec = TEMPLATES["ECE"]()
    draft = replace(
        spec,
        transfers=(replace(spec.transfers[0], E0=None), *spec.transfers[1:]),
        chemistry=(replace(spec.chemistry[0], k=None),),
    )
    lines = describe(draft)
    assert "E⁰ = ? V" in lines[0] and "(k = ? s⁻¹)" in lines[-1]


def test_any_junk_cell_makes_a_complete_mechanism_incomplete():
    """On a complete mechanism (E + gated dimerization + reversible step),
    junk text or inf in any one cell is a table problem or a validate() error, never a
    mechanism declared complete with a default or non-finite value in its place."""
    from echemlab.mechanism import ChemicalStep, ElectronTransfer, MechanismSpec, SpeciesSpec

    spec = MechanismSpec(
        "full",
        (SpeciesSpec("Ox", 1e-5, 1.0), SpeciesSpec("Red", 1e-5), SpeciesSpec("P", 1e-5),
         SpeciesSpec("Q", 1e-5)),
        (ElectronTransfer("Ox", "Red", 0.0, k0_cm_s=1e-2, alpha=0.4),),
        (ChemicalStep("dimerization", ("Red",), ("P",), 1e3, pKa=7.0),
         ChemicalStep("reversible", ("P",), ("Q",), 1.0, kb=2.0, fast=False)),
        pH=7.0,
    )  # fmt: skip
    spec.validate()
    tables = spec_to_tables(spec)
    for t, df in enumerate(tables):
        for col in df.columns:
            for value in ("?", float("inf")):
                edited = [d.astype(object) for d in tables]
                edited[t].loc[0, col] = value
                back, problems = tables_to_spec("full", *edited, pH=7.0)
                if problems:
                    continue
                with pytest.raises(ValueError):
                    back.validate()


# ------------------------------------------------------------------ describer tables
from echemlab.config import (  # noqa: E402
    legacy_mechanism_to_yaml,
    mechanism_from_yaml,
    mechanism_to_yaml,
)
from echemlab.mechanism import (  # noqa: E402
    ChemicalStep,
    ElectronTransfer,
    MechanismSpec,
    SpeciesSpec,
)
from echemlab.tables import (  # noqa: E402
    BV,
    DERIVED,
    ET_KINETICS,
    MHC,
    MISSING,
    NERNST,
    UNUSED,
    checklist,
    kinetics_of,
    units_table,
)

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "mechanisms"


def _same(a: MechanismSpec, b: MechanismSpec) -> bool:
    """Equal specs, NaN (still to fill in) counting as equal to NaN."""
    return repr(a).replace("nan", "N") == repr(b).replace("nan", "N")


def _round_trip(spec: MechanismSpec) -> tuple[MechanismSpec, list[str]]:
    """spec -> tables -> spec, with the spec's own pH, notes and R_u."""
    back, problems = tables_to_spec(
        spec.name, *spec_to_tables(spec), spec.pH, spec.pH_ref, spec.notes, Ru_ohm=spec.Ru_ohm
    )
    # The tables have no reference column; the app sets it from the working reference
    # (sidebar.py:666).
    return replace(back, reference=spec.reference), problems


def _with_kinetics(t: ElectronTransfer, kinetics: str, filled: bool) -> ElectronTransfer:
    """The transfer under one kinetics choice, its constants filled or left NaN."""
    from dataclasses import replace

    nan = float("nan")
    if kinetics == NERNST:
        return replace(t, k0_cm_s=None, lambda_eV=None)
    if kinetics == BV:
        return replace(t, k0_cm_s=1e-2 if filled else nan, alpha=0.4 if filled else nan,
                       lambda_eV=None)  # fmt: skip
    return replace(t, n=1, k0_cm_s=1e-2 if filled else nan, lambda_eV=0.8 if filled else nan)


@pytest.mark.parametrize("filled", [True, False])
@pytest.mark.parametrize("kinetics", ET_KINETICS)
@pytest.mark.parametrize("name", list(TEMPLATES))
def test_every_template_and_kinetics_round_trips(name, kinetics, filled):
    """The kinetics column carries each choice through spec -> tables -> spec, with its
    constants filled or still empty, and the table shows the choice by name."""
    from dataclasses import replace

    spec = TEMPLATES[name]()
    spec = replace(spec, transfers=tuple(_with_kinetics(t, kinetics, filled)
                                         for t in spec.transfers))  # fmt: skip
    assert list(spec_to_tables(spec)[1]["kinetics"]) == [kinetics] * len(spec.transfers)
    back, problems = _round_trip(spec)
    assert problems == []
    assert _same(back, spec) and back.missing() == spec.missing()
    assert [kinetics_of(t) for t in back.transfers] == [kinetics] * len(spec.transfers)


def test_an_empty_lambda_under_marcus_is_missing_never_butler_volmer():
    """In 1.0 an empty λ silently meant Butler–Volmer. With Marcus chosen, an
    empty λ stays Marcus and is named as missing; an empty α under Butler–Volmer is missing
    too, while under Nernst or Marcus an empty α is unused (the 0.5 default)."""
    spec = _complete()
    sp, et, ch = (d.astype(object) for d in spec_to_tables(spec))
    et.loc[0, "kinetics"] = MHC
    et.loc[0, "λ (eV)"] = None
    back, problems = tables_to_spec("x", sp, et, ch, pH=7.0)
    assert problems == [] and back.transfers[0].marcus
    assert back.missing() == ["ET1.lambda_eV"]
    with pytest.raises(ValueError, match=r"fill in: ET1\.lambda_eV"):
        back.validate()
    assert "lambda_eV must lie" not in "; ".join(back.problems())
    et.loc[0, "kinetics"] = BV
    et.loc[0, "α"] = None
    back, _ = tables_to_spec("x", sp, et, ch, pH=7.0)
    assert back.missing() == ["ET1.alpha"] and not back.transfers[0].marcus
    assert "alpha must lie" not in "; ".join(back.problems())
    for kinetics in (NERNST, MHC):
        et.loc[0, "kinetics"] = kinetics
        et.loc[0, "λ (eV)"] = 0.8
        back, _ = tables_to_spec("x", sp, et, ch, pH=7.0)
        assert back.transfers[0].alpha == 0.5 and back.missing() == []


def test_a_lambda_under_butler_volmer_is_ignored_and_said_so():
    """BV with a value left in λ: the run is Butler–Volmer, and the checklist names the
    ignored value instead of switching kinetics behind the user's back."""
    spec = _complete()
    sp, et, ch = (d.astype(object) for d in spec_to_tables(spec))
    et.loc[0, "λ (eV)"] = 0.8
    back, problems = tables_to_spec("x", sp, et, ch, pH=7.0)
    assert problems == [] and not back.transfers[0].marcus
    back.validate()
    unused = checklist(back, et, ch)[UNUSED]["Electron transfers"]
    assert unused == ["ET1 · Butler–Volmer: λ (eV) = 0.8 not used"]


def test_a_table_laid_out_as_in_1_0_still_reads():
    """A 'reversible' checkbox column (1.0's layout) reads as it did then: ticked or empty
    is Nernstian, unticked with λ empty Butler–Volmer, with λ Marcus."""
    spec = _complete()
    sp, et, ch = (d.astype(object) for d in spec_to_tables(spec))
    old = et.drop(columns="kinetics")
    old.insert(5, "reversible", False)
    old = old.astype(object)
    cases = [(True, None, NERNST), (None, None, NERNST), (False, None, BV), (False, 0.8, MHC)]
    for ticked, lam, expected in cases:
        old.loc[0, "reversible"] = ticked
        old.loc[0, "λ (eV)"] = lam
        back, problems = tables_to_spec("x", sp, old, ch, pH=7.0)
        assert problems == [] and kinetics_of(back.transfers[0]) == expected


# Mechanism files as 1.0 wrote them (mechanism_to_yaml at echem-lab-v1.0.0): Nernstian
# (k0_cm_s null), Butler–Volmer (no lambda_eV key) and Marcus (lambda_eV given).
YAML_1_0 = """\
schema: 1
mechanism:
  name: three kinetics
  species:
  - {name: A, D_cm2_s: 1.0e-05, c_mM: 1.0}
  - {name: B, D_cm2_s: 1.0e-05, c_mM: 0.0}
  - {name: C, D_cm2_s: .nan, c_mM: 0.0}
  - {name: D, D_cm2_s: 1.0e-05, c_mM: 0.0}
  transfers:
  - {ox: A, red: B, E0: 0.1, n: 1, k0_cm_s: null, alpha: 0.5, protons: 0}
  - {ox: B, red: C, E0: -0.2, n: 1, k0_cm_s: 0.01, alpha: 0.4, protons: 0}
  - {ox: C, red: D, E0: .nan, n: 1, k0_cm_s: 0.001, alpha: 0.5, protons: 0, lambda_eV: 0.85}
  chemistry:
  - {kind: reversible, reactants: [D], products: [A], k: 1.0, kb: .nan, pKa: null,
     active_form: base}
  pH: null
  pH_ref: 0.0
  notes: ''
"""


def test_1_0_mechanism_files_load_unchanged():
    """No change to the file format. A 1.0 file loads, its transfers show the kinetics
    they had (null k0 Nernstian, no λ Butler–Volmer, a λ Marcus), the tables give back the
    same mechanism, and the shipped 1.0 examples load and the legacy writer saves them byte
    for byte (mechanism_to_yaml now writes their network, which reads back the same)."""
    spec = mechanism_from_yaml(YAML_1_0)
    _, et, _ = spec_to_tables(spec)
    assert list(et["kinetics"]) == [NERNST, BV, MHC]
    back, problems = _round_trip(spec)
    assert problems == [] and _same(back, spec)
    assert back.missing() == ["D.C", "ET3.E0", "C1.kb"]
    assert _same(mechanism_from_yaml(mechanism_to_yaml(back)), spec)
    for path in sorted(EXAMPLES.glob("*.yaml")):
        text = path.read_text(encoding="utf-8")
        loaded = mechanism_from_yaml(text)
        back, problems = _round_trip(loaded)
        assert problems == [] and _same(back, loaded), path.name
        assert legacy_mechanism_to_yaml(back) == text, path.name
        assert _same(mechanism_from_yaml(mechanism_to_yaml(back)), loaded), path.name


def _complete() -> MechanismSpec:
    """A complete Butler–Volmer E + gated dimerization + reversible step, at pH 7."""
    return MechanismSpec(
        "full",
        (SpeciesSpec("Ox", 1e-5, 1.0), SpeciesSpec("Red", 1e-5), SpeciesSpec("P", 1e-5),
         SpeciesSpec("Q", 1e-5)),
        (ElectronTransfer("Ox", "Red", 0.0, k0_cm_s=1e-2, alpha=0.4),),
        (ChemicalStep("dimerization", ("Red",), ("P",), 1e3, pKa=7.0),
         ChemicalStep("reversible", ("P",), ("Q",), 1.0, kb=2.0)),
        pH=7.0,
    )  # fmt: skip


def test_checklist_reads_like_a_person_wrote_it():
    """The ECE template's missing values are named by table, with units, not as
    'D.A, ET1.E0, C1.k'; its Nernstian transfers say what they do not use."""
    spec = blank(TEMPLATES["ECE"]())
    sp, et, ch = spec_to_tables(spec)
    items = checklist(spec, et, ch)
    assert items[MISSING] == {
        "Species": [f"D of species {x} (cm²/s) · required" for x in "ABCD"],
        "Electron transfers": ["ET1 · E⁰ (V) · required", "ET2 · E⁰ (V) · required"],
        "Chemical steps": ["C1 · k (s⁻¹) · required"],
    }
    assert items[UNUSED]["Electron transfers"][0] == (
        "ET1 · Nernstian: k⁰ (cm/s), α = 0.5, λ (eV) not used"
    )
    assert items[DERIVED] == {}
    flat = " ".join(line for group in items[MISSING].values() for line in group)
    assert "D.A" not in flat and "nan" not in flat


def test_checklist_tells_missing_from_derived_and_unused():
    """Blank can mean missing, unused or derived. In the square scheme the
    'cycle' pKa is derived (with its value once the other three are in); a reversible
    step's k is k_f in s⁻¹ and its k_b is missing; a k_b left on a first-order step and a
    pKa with reacting form 'any' are named as not used."""
    from dataclasses import replace

    square = blank(TEMPLATES["Square scheme (1e⁻/1H⁺)"]())
    items = checklist(square, *spec_to_tables(square)[1:])
    assert items[DERIVED] == {"Chemical steps": [
        "C2 · pKa · derived from the square, once its E⁰ values and pKa are in"]}  # fmt: skip
    assert "C2 · pKa · required" not in " ".join(items[MISSING]["Chemical steps"])
    filled = replace(
        square,
        transfers=tuple(replace(t, E0=e) for t, e in zip(square.transfers, (0.0, 0.1))),
        chemistry=(replace(square.chemistry[0], pKa=5.0), square.chemistry[1]),
    )
    derived = checklist(filled)[DERIVED]["Chemical steps"][0]
    assert derived.startswith("C2 · pKa · derived from the square = ")
    assert derived.endswith(f"{filled.cycle_pKa(1):.3g}")

    spec = blank(TEMPLATES["ECE"]())
    sp, et, ch = (d.astype(object) for d in spec_to_tables(spec))
    ch.loc[0, "k_b (s⁻¹)"] = 3.0
    ch.loc[0, "pKa"] = 6.0
    items = checklist(tables_to_spec("x", sp, et, ch)[0], et, ch)
    assert items[UNUSED]["Chemical steps"] == [
        "C1 · first_order: k_b = 3.0, pKa = 6.0 (reacting form 'any') not used"
    ]
    ch.loc[0, "kind"] = "reversible"
    ch.loc[0, "k_b (s⁻¹)"] = None
    items = checklist(tables_to_spec("x", sp, et, ch)[0], et, ch)
    assert items[MISSING]["Chemical steps"] == [
        "C1 · k_f (s⁻¹) · required", "C1 · k_b (s⁻¹) · required"]  # fmt: skip


@pytest.mark.parametrize("kinetics", [BV, MHC])
def test_checklist_names_the_constant_each_kinetics_needs(kinetics):
    """Empty constants are named with the kinetics that needs them."""
    from dataclasses import replace

    spec = blank(TEMPLATES["EE"]())
    spec = replace(spec, transfers=tuple(_with_kinetics(t, kinetics, False)
                                         for t in spec.transfers))  # fmt: skip
    lines = checklist(spec)[MISSING]["Electron transfers"]
    own = "α" if kinetics == BV else "λ (eV)"
    assert f"ET1 · k⁰ (cm/s) · required for {kinetics}" in lines
    assert f"ET1 · {own} · required for {kinetics}" in lines


def test_units_follow_the_kind_and_describe_shows_them():
    """First-order and reversible k in s⁻¹ (a reversible step shows k_f and k_b); a
    step with two concentrations in M⁻¹ s⁻¹; NaN reads '?' in the scheme, never 'nan'."""
    kinds = ["first_order", "reversible", "second_order", "dimerization",
             "disproportionation", "protonation"]  # fmt: skip
    ch = pd.DataFrame([[k, "A", "B", None, None, None, "any", False] for k in kinds],
                      columns=spec_to_tables(TEMPLATES["ECE"]())[2].columns)  # fmt: skip
    units = units_table(ch)
    assert list(units["k"]) == ["k: s⁻¹", "k_f: s⁻¹", "k: M⁻¹ s⁻¹", "k: M⁻¹ s⁻¹",
                                "k: M⁻¹ s⁻¹", "k: M⁻¹ s⁻¹ (by H⁺)"]  # fmt: skip
    assert units["k_b"][1] == "k_b: s⁻¹"
    lines = describe(_complete())
    assert lines[1].endswith("(k = 1e+03 M⁻¹ s⁻¹, only base form (pKa 7))")
    assert lines[2].endswith("(k_f = 1 s⁻¹, k_b = 2 s⁻¹)")
    assert "Butler–Volmer α = 0.4" in lines[0]
    template = describe(blank(TEMPLATES["Dopamine (2e⁻/2H⁺, cyclization)"]()))
    assert not any("nan" in line for line in template)
    assert "E⁰ = ? V, Nernstian" in template[0]
    assert "(k = ? s⁻¹, only base form (pKa ?))" in template[2]


def test_an_unused_nernstian_alpha_does_not_block_the_run():
    """The checklist called a Nernstian α 'not used' while validate()
    still refused one outside (0, 1). Both engines run a Nernstian transfer at α 0.5, so
    only a Butler–Volmer or Marcus α (lumping reads the latter) is range-checked."""
    from dataclasses import replace

    spec = _complete()
    nernst = replace(spec, transfers=(replace(spec.transfers[0], k0_cm_s=None, alpha=0.0),))
    nernst.validate()
    for t in (replace(spec.transfers[0], alpha=0.0),
              replace(spec.transfers[0], alpha=0.0, lambda_eV=0.8)):  # fmt: skip
        with pytest.raises(ValueError, match="alpha must lie"):
            replace(spec, transfers=(t,)).validate()


def test_units_are_numbered_as_the_steps():
    """A blank row above a step made the units table call it C2 while
    the scheme and the checklist called it C1."""
    sp, et, ch = spec_to_tables(blank(TEMPLATES["ECE"]()))
    empty_row = pd.DataFrame([[None] * len(ch.columns)], columns=ch.columns)
    ch = pd.concat([empty_row, ch], ignore_index=True)
    spec, _ = tables_to_spec("x", sp, et, ch)
    assert list(units_table(ch)["step"]) == ["C1"]
    assert describe(spec)[-1].startswith("C1:")
    assert checklist(spec, et, ch)[MISSING]["Chemical steps"] == ["C1 · k (s⁻¹) · required"]


def test_an_underivable_cycle_keeps_the_rest_of_the_checklist():
    """A draft with None for a square's E⁰ made missing() raise in the
    cycle derivation, and the checklist dropped every missing value. The cycle pKa is now
    missing like the rest."""
    from dataclasses import replace

    square = blank(TEMPLATES["Square scheme (1e⁻/1H⁺)"]())
    draft = replace(square, transfers=(replace(square.transfers[0], E0=None),
                                       square.transfers[1]))  # fmt: skip
    missing = checklist(draft)[MISSING]
    assert len(missing["Species"]) == 4
    assert "C2 · pKa · required: no single square to derive it from" in missing["Chemical steps"]


# ------------------------------------------------------- scientific notation in cells
@pytest.mark.parametrize(
    "cell, value",
    [
        ("1e-9", 1e-9),
        ("1E-9", 1e-9),
        ("1.5e-9", 1.5e-9),
        ("1,5e-9", 1.5e-9),  # decimal comma, the group's locale
        ("  7.6e-6 ", 7.6e-6),
        ("−2e3", -2e3),  # U+2212, the minus sign the app prints
        ("+3", 3.0),
        (".5", 0.5),
        ("5.", 5.0),
        ("0,01", 0.01),
        ("1e+5", 1e5),
        ("0e5", 0.0),  # a zero is a zero, not an underflow
        ("1e-300", 1e-300),
        (2.5, 2.5),
        (3, 3.0),
    ],
)
def test_parse_number_reads_scientific_notation(cell, value):
    """Every form a cell may be typed in reads as the number meant."""
    from echemlab.tables import parse_number

    assert parse_number(cell) == pytest.approx(value, rel=0, abs=0)


@pytest.mark.parametrize("cell", [None, "", "   ", float("nan"), pd.NA])
def test_parse_number_reads_empty_as_nan(cell):
    """An empty cell is NaN, 'still to fill in', as before."""
    import math

    from echemlab.tables import parse_number

    assert math.isnan(parse_number(cell))


@pytest.mark.parametrize(
    "cell",
    ["-19e", "1e", "e-9", "1e-9x", "abc", "1,000.5", "1.000,5", "1,5,0", "1 e-9", "--1",
     "inf", "nan", "1_000", "0x10", True, "1e309", "-1e309", "1e-999", "2,5e-400",
     "\uff11e-999", "\uff11"],
)  # fmt: skip
def test_parse_number_rejects_what_is_not_one_number(cell):
    """Junk raises: never a silent number (float() would take 'inf' and '1_000')."""
    from echemlab.tables import parse_number

    with pytest.raises(ValueError):
        parse_number(cell)


@pytest.mark.parametrize(
    "x, text",
    [(1e-9, "1e-9"), (7.6e-6, "7.6e-6"), (0.01, "0.01"), (250.0, "250"), (1e5, "1e5"),
     (1.23456789e-5, "1.23456789e-5"), (0.0, "0"), (None, None), (float("nan"), None),
     ("1e-9x", "1e-9x")],
)  # fmt: skip
def test_sci_text_shows_the_same_number_readably(x, text):
    """Shortest text that reads back as the same float; empty stays empty, junk visible."""
    from echemlab.tables import parse_number, sci_text

    assert sci_text(x) == text
    if isinstance(x, float) and x == x:
        assert parse_number(text) == x  # exact: the display never rounds a value


def test_editor_round_trip_keeps_numbers_and_reports_junk():
    """to_editor -> (user types) -> from_editor gives numbers back; a junk cell stays as
    text, and tables_to_spec names it per cell instead of reading it as a number."""
    from echemlab.tables import SCI_CHEMISTRY, SCI_SPECIES, from_editor, to_editor

    spec = blank(TEMPLATES["ECE"]())
    sp, et, ch = spec_to_tables(spec)
    shown = to_editor(sp, SCI_SPECIES)
    assert shown["D (cm²/s)"].dtype == object and shown.loc[0, "D (cm²/s)"] is None
    shown.loc[0, "D (cm²/s)"] = "1,5e-9"
    shown.loc[1, "D (cm²/s)"] = " 1E-5 "
    back = from_editor(shown, SCI_SPECIES)
    assert back["D (cm²/s)"].dtype == float
    assert back.loc[0, "D (cm²/s)"] == 1.5e-9 and back.loc[1, "D (cm²/s)"] == 1e-5
    ch_shown = to_editor(ch, SCI_CHEMISTRY)
    ch_shown.loc[0, "k"] = "-19e"
    ch_back = from_editor(ch_shown, SCI_CHEMISTRY)
    assert ch_back.loc[0, "k"] == "-19e"  # kept for the user to fix, not lost
    built, problems = tables_to_spec("x", back, et, ch_back)
    assert built.species[0].D_cm2_s == 1.5e-9
    assert "C1: k must be a finite number, not '-19e'" in problems
    # untouched cells: the round trip through text leaves every value as it was
    full = spec.with_value("C1.k", 1.23456789e-3) if "C1.k" in spec.missing() else spec
    sp2, et2, ch2 = spec_to_tables(full)
    again = from_editor(to_editor(ch2, SCI_CHEMISTRY), SCI_CHEMISTRY)
    assert again.loc[0, "k"] == 1.23456789e-3


def test_tables_reject_a_non_positive_d_and_k0():
    """A D or k⁰ ≤ 0 is reported (1e-9 typed into the old number cell became -19, and a
    negative D passed unchecked)."""
    sp, et, ch = spec_to_tables(TEMPLATES["ECE"]())
    sp.loc[0, "D (cm²/s)"] = -19.0
    et.loc[0, "kinetics"] = "Butler–Volmer"
    et.loc[0, "k⁰ (cm/s)"] = 0.0
    _, problems = tables_to_spec("x", sp, et, ch)
    assert "species A: D (cm²/s) must be > 0" in problems
    assert "ET1: k⁰ (cm/s) must be > 0" in problems


def test_same_tables_ignores_dtypes_not_values():
    """1 = 1.0, '1e-9' = 1e-9, None = NaN; a changed value is a difference."""
    from echemlab.tables import SCI_SPECIES, same_tables, to_editor

    tables = spec_to_tables(blank(TEMPLATES["ECE"]()))
    shown = (to_editor(tables[0], SCI_SPECIES), *tables[1:])
    assert same_tables(tables, shown)
    edited = tables[0].copy()
    edited.loc[0, "D (cm²/s)"] = 1e-5
    assert not same_tables(tables, (edited, *tables[1:]))


# ------------------------------------------------------------------ pKa columns, H⁺
from echemlab.config import mechanism_body  # noqa: E402
from echemlab.tables import PKA_COLS, proton_warnings, with_pka_columns  # noqa: E402


def _couple(protons=2, pKa_ox=None, pKa_red=None) -> MechanismSpec:
    """A 2e⁻ couple with optional H⁺ and pKa range (test values)."""
    return MechanismSpec(
        "c", (SpeciesSpec("R", 6e-6, 1.0), SpeciesSpec("O", 6e-6)),
        (ElectronTransfer("O", "R", 0.75, n=2, protons=protons, pKa_ox=pKa_ox,
                          pKa_red=pKa_red),), pH=7.0,
    )  # fmt: skip


def test_pka_columns_sit_after_h_and_round_trip():
    """Both, one or no bound survive spec → tables → spec; empty cells are None."""
    _, et, _ = spec_to_tables(_couple(pKa_ox=4.0, pKa_red=9.0))
    cols = list(et.columns)
    assert cols[cols.index("H⁺") + 1 : cols.index("H⁺") + 3] == list(PKA_COLS)
    for bounds in ((4.0, 9.0), (4.0, None), (None, 9.0), (None, None)):
        spec = _couple(2, *bounds)
        back, problems = tables_to_spec("c", *spec_to_tables(spec), pH=7.0)
        assert not problems and back.transfers == spec.transfers, bounds


def test_unreadable_pka_text_is_a_cell_problem():
    """Junk in a pKa cell is named like any other cell, and the bound is left empty."""
    sp, et, ch = spec_to_tables(_couple())
    et["pKa Red"] = et["pKa Red"].astype(object)
    et.loc[0, "pKa Red"] = "nine"
    back, problems = tables_to_spec("c", sp, et, ch, pH=7.0)
    assert problems == ["ET1: pKa Red must be a finite number, not 'nine'"]
    assert back.transfers[0].pKa_red is None


def test_a_transfers_table_without_pka_columns_gets_them_empty():
    """A transfers table without the pKa columns (a 1.1 session) reads as before, and the
    builder gets the two columns, empty, after H⁺; other columns are left as they are."""
    sp, et, ch = spec_to_tables(_couple())
    old = et.drop(columns=list(PKA_COLS))
    back, problems = tables_to_spec("c", sp, old, ch, pH=7.0)
    assert not problems and back.transfers == _couple().transfers
    got = with_pka_columns(old)
    assert list(got.columns) == list(et.columns) and got[list(PKA_COLS)].isna().all().all()
    assert with_pka_columns(et) is et
    legacy = old.drop(columns=["kinetics"]).assign(reversible=True)  # the 1.0 layout
    assert "reversible" in with_pka_columns(legacy) and "kinetics" not in with_pka_columns(legacy)


def test_empty_h_warns_in_a_ph_dependent_mechanism_but_explicit_zero_does_not():
    """Empty H⁺ is still read as 0; with a pH set it is named, an explicit 0 is not, and a
    mechanism without a pH never warns."""
    sp, et, ch = spec_to_tables(_couple(protons=0))
    et.loc[1] = ["O", "R", 1, None, None, None, 0.5, NERNST, None, 0.5, None]
    et.loc[2] = [None] * len(et.columns)  # a blank row: not a transfer
    assert proton_warnings(et, 7.0) == ["H⁺ empty in ET2 is taken as 0: no pH dependence"]
    assert proton_warnings(et, None) == []
    back, problems = tables_to_spec("c", sp, et, ch, pH=7.0)
    assert [t.protons for t in back.transfers] == [0, 0]


def test_h_and_pka_warnings_name_the_same_transfer_after_a_blank_row():
    """A blank row before a transfer is dropped by tables_to_spec, so
    the H⁺ warning numbers transfers as the spec (and its pKa warning) does."""
    sp, et, ch = spec_to_tables(_couple(pKa_red=9.0))
    et["H⁺"] = et["H⁺"].astype(float)
    et.loc[0, "H⁺"] = None
    blank = pd.DataFrame([[None] * len(et.columns)], columns=et.columns)
    et = pd.concat([blank, et], ignore_index=True)
    spec, _ = tables_to_spec("c", sp, et, ch, pH=10.0)
    assert proton_warnings(et, 10.0) == ["H⁺ empty in ET1 is taken as 0: no pH dependence"]
    assert spec.pH_range_warnings()[0].startswith("ET1: ")


def test_pka_bounds_are_written_to_mechanism_files_only_when_set():
    """`schema: 1`, a transfer's pKa range written only when set,
    so files without it read unchanged in any 1.x echem-lab; it round-trips."""
    body = mechanism_body(_couple(pKa_ox=4.0, pKa_red=9.0))
    assert body["transfers"][0]["pKa_ox"] == 4.0 and body["transfers"][0]["pKa_red"] == 9.0
    one = mechanism_body(_couple(pKa_ox=4.0))["transfers"][0]
    assert one["pKa_ox"] == 4.0 and "pKa_red" not in one
    plain = mechanism_body(_couple())["transfers"][0]
    assert "pKa_ox" not in plain and "pKa_red" not in plain
    text = mechanism_to_yaml(_couple(pKa_ox=4.0, pKa_red=9.0))
    assert "schema: 2" in text  # 2.0 writes schema 2
    back = mechanism_from_yaml(text).transfers[0]
    assert (back.pKa_ox, back.pKa_red) == (4.0, 9.0)


def test_the_example_files_are_the_templates_and_ee_is_generic():
    """examples/mechanisms/ holds TEMPLATES as the legacy writer wrote them (kept: old
    files must load; the current writer writes their network, which reads back to the template);
    EE is a generic scheme (the mediator example is a mixed system, not an EE)."""
    files = {"ECE": "ece_template.yaml", "EE": "ee_template.yaml",
             "Dopamine (2e⁻/2H⁺, cyclization)": "dopamine_template.yaml"}  # fmt: skip
    for name, file in files.items():
        assert (EXAMPLES / file).read_text(encoding="utf-8") == legacy_mechanism_to_yaml(
            TEMPLATES[name]()
        ), file
        assert "network:" in mechanism_to_yaml(TEMPLATES[name]()), file
    assert [s.name for s in TEMPLATES["EE"]().species] == ["A", "B", "C"]  # no compound's
