"""
test_second_order_forms.py — the second-order step forms (a reverse rate k_b on a
second-order step, two products on `second_order`) in the model notation, the builder's
tables and the saved files.

The native core runs them from library models. Here: the text writes and
reads them (`A + C = 2 B [reversible]`, `A + B = C + D`; a second-order step stays one-way
unless marked, as in 1.x), the builder reads a k_b cell on a second-order step as its
reverse rate (empty: one-way) with its unit M^(1−p) s⁻¹ per row, and the legacy saved
formats (mechanism file, fit.yaml) and the network file keep them through save → reload,
the same curve after reloading (old file → save → reload = same object, the earlier rule
for a kind still written in the legacy format).
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from echemlab import config, model_file, notation, solution, tables
from echemlab.mechanism import ChemicalStep, ElectronTransfer, MechanismSpec, SpeciesSpec
from echemlab.params import Electrode, Numerics, Waveform

K_COMPRO = math.exp(solution.F_RT * 0.4)  # A + C ⇌ 2 B at E₁⁰ − E₂⁰ = 0.4 V (Wegscheider)


def ee(step: ChemicalStep) -> MechanismSpec:
    """A + e ⇌ B (0.2 V), B + e ⇌ C (−0.2 V) at k⁰ 1 cm/s, with one chemical step; its
    other species (D of B + C → A + D) dissolved at zero bulk."""
    names = ["A", "B", "C"]
    names += [n for n in (*step.reactants, *step.products) if n not in names]
    species = tuple(SpeciesSpec(n, 1e-5, 1.0 if n == "A" else 0.0) for n in names)
    transfers = (ElectronTransfer("A", "B", 0.2, k0_cm_s=1.0),
                 ElectronTransfer("B", "C", -0.2, k0_cm_s=1.0))  # fmt: skip
    return MechanismSpec("ee", species, transfers, (step,))


STEPS = {
    "comproportionation": ChemicalStep(
        "second_order", ("A", "C"), ("B", "B"), 1e6, kb=1e6 / K_COMPRO
    ),  # fmt: skip
    "two products": ChemicalStep("second_order", ("B", "C"), ("A", "D"), 1e6),
    "reversible dimerization": ChemicalStep("dimerization", ("B",), ("D",), 1e6, kb=10.0),
    "reversible disproportionation": ChemicalStep(
        "disproportionation", ("B",), ("A", "C"), 1e3, kb=1e3 * K_COMPRO
    ),
}


def _text_round_trip(model: MechanismSpec) -> MechanismSpec:
    """model → text → parse → build, with the values from_model gives."""
    rendered = notation.from_model(model)
    parsed = notation.parse(rendered.text)
    assert not parsed.errors, parsed.errors
    return notation.build(parsed.scheme, rendered.values, base=model).model


# ---------------------------------------------------------------- notation
@pytest.mark.parametrize("name", list(STEPS))
def test_text_writes_and_reads_the_new_forms(name):
    """from_model renders the step; parsing and building the text gives the same model."""
    model = ee(STEPS[name])
    assert _text_round_trip(model) == model


def test_text_spells_the_new_forms():
    """The lines as written: '2 B' on the right, [reversible] for a reverse rate, and the k_b
    asked in M^(1−p) s⁻¹ (p products); a second-order line without it stays one-way."""
    text = notation.from_model(ee(STEPS["comproportionation"])).text
    assert "A + C = 2 B  [reversible]" in text
    parsed = notation.parse(
        "A + e = B\nB + e = C\nA + C = 2 B [reversible]\nB + C = A + D\n2 B = P [reversible]\n"
        "X + B = Y\n"
    )
    assert not parsed.errors
    steps = parsed.scheme.steps
    assert [(s.kind, s.products, s.reversible) for s in steps] == [
        ("second_order", ("B", "B"), True),
        ("second_order", ("A", "D"), False),
        ("dimerization", ("P",), True),
        ("second_order", ("Y",), False),
    ]
    units = {v.key: (v.label, v.unit) for v in notation.variables(parsed.scheme)}
    assert units["C[A + C > B + B].k"] == ("k_f", "M⁻¹ s⁻¹")
    assert units["C[A + C > B + B].kb"] == ("k_b", "M⁻¹ s⁻¹")
    assert units["C[2 B > P].kb"] == ("k_b", "s⁻¹")
    assert "C[B + C > A + D].kb" not in units and "C[X + B > Y].kb" not in units
    one_way = notation.build(parsed.scheme, notation.defaults(parsed.scheme)).model
    assert one_way.chemistry[1].kb is None and one_way.chemistry[3].kb is None


def test_a_step_keeps_its_k_across_reversible():
    """Values are keyed by the reaction, not by its reversibility (as A = B across
    [irreversible]): marking a step [reversible] keeps its k."""
    one = notation.parse("A + e = B\nB + e = C\nA + C = 2 B\n").scheme
    two = notation.parse("A + e = B\nB + e = C\nA + C = 2 B [reversible]\n").scheme
    assert {v.key for v in notation.variables(one)} < {v.key for v in notation.variables(two)}


@pytest.mark.parametrize(
    "line, words",
    [
        ("A = B [reversible]", "[reversible] is for second-order steps"),
        ("B = [reversible]", "[reversible] is for second-order steps"),
        ("B + C = [reversible]", "needs its products"),
        ("A + C = 2 B [reversible, irreversible]", "[reversible] is for second-order steps"),
        ("A + C = 2 B [reversible, fast]", "can be [fast]"),
        ("A + C = 3 B", "not a supported step"),
        ("A + C = B + C + D", "not a supported step"),
    ],
)
def test_text_refuses_what_the_forms_do_not_cover(line, words):
    """[reversible] only on second-order steps with products; a fast second-order step stays
    library-only (it runs as algebraic rows, which the text's lumped safety net does not
    check); at most two products."""
    parsed = notation.parse(f"A + e = B\nB + e = C\n{line}\n")
    assert parsed.errors and any(words in e.message for e in parsed.errors), parsed.errors


# ---------------------------------------------------------------- builder
@pytest.mark.parametrize("name", list(STEPS))
def test_builder_tables_keep_the_new_forms(name):
    """spec → tables → spec is the same model; the units table names the row's k_b unit."""
    model = ee(STEPS[name])
    species, transfers, chemistry = tables.spec_to_tables(model)
    back, problems = tables.tables_to_spec(model.name, species, transfers, chemistry)
    assert not problems and back == model
    (row,) = tables.units_table(chemistry).itertuples()
    unit = "M⁻¹ s⁻¹" if len(model.chemistry[0].products) == 2 else "s⁻¹"
    assert row.k_b == f"k_b: {unit}, or empty (one-way)"
    line = tables.describe(model)[-1]
    assert ("⇌" in line) == (model.chemistry[0].kb is not None)


def test_builder_reads_an_empty_k_b_on_a_second_order_step_as_one_way():
    """1.x tables (k_b empty on a second-order row) load as before: one-way, no k_b."""
    model = ee(replace(STEPS["comproportionation"], kb=None))
    species, transfers, chemistry = tables.spec_to_tables(model)
    assert chemistry["k_b (s⁻¹)"].isna().all() or (chemistry["k_b (s⁻¹)"] == "").all()
    back, problems = tables.tables_to_spec(model.name, species, transfers, chemistry)
    assert not problems and back.chemistry[0].kb is None


# ---------------------------------------------------------------- saved files
@pytest.mark.parametrize("name", list(STEPS))
def test_saved_files_keep_the_new_forms(name):
    """Mechanism file and fit.yaml: save → reload = the same model; the network file:
    translate → write → read = the same network and values for these forms."""
    model = ee(STEPS[name])
    assert config.mechanism_from_yaml(config.mechanism_to_yaml(model)) == model
    cfg = config.FitConfig(chemistry=model, electrode=Electrode(), waveform=Waveform(),
                           fit=["ET1.k0"])  # fmt: skip
    assert config.from_yaml(config.to_yaml(cfg)).chemistry == model
    nf = model_file.translate(model)
    back = model_file.network_from_yaml(model_file.network_to_yaml(nf))
    assert repr(back.network) == repr(nf.network) and repr(back.values) == repr(nf.values)


def test_a_reloaded_file_runs_the_same_curve():
    """A comproportionation model saved and reloaded runs bit for bit the same CV."""
    model = ee(STEPS["comproportionation"])
    back = config.mechanism_from_yaml(config.mechanism_to_yaml(model))
    wave = Waveform("CV", 0.5, -0.5, 1.0)
    runs = [solution.simulate(m, Electrode(), wave, numerics=Numerics(engine="native")).current
            for m in (model, back)]  # fmt: skip
    assert np.array_equal(runs[0], runs[1])


def test_builder_keeps_a_reversible_second_order_step_whose_k_b_is_missing():
    """A file's kb .nan (to fill in) shows as '?' in the k_b cell and reads back missing, not
    one-way; the checklist asks for it and never calls a second-order row's k_b unused."""
    model = ee(replace(STEPS["comproportionation"], kb=math.nan))
    species, transfers, chemistry = tables.spec_to_tables(model)
    assert chemistry["k_b (s⁻¹)"].iloc[0] == tables.KB_TO_FILL
    back, problems = tables.tables_to_spec(model.name, species, transfers, chemistry)
    assert not problems and math.isnan(back.chemistry[0].kb)
    assert "C1.kb" in back.missing()
    done = ee(STEPS["comproportionation"])
    species, transfers, chemistry = tables.spec_to_tables(done)
    report = tables.checklist(done, transfers, chemistry)
    assert not report[tables.UNUSED].get(tables.TABLE_CHEMISTRY)
