"""Tests for notation.py: mechanisms written as text, one reaction per line, and back."""

from __future__ import annotations

import math
import random

import pytest

from echemlab import mixed, notation
from echemlab.mechanism import TEMPLATES, ElectronTransfer, MechanismSpec, SpeciesSpec
from echemlab.mixed import MixedModel
from echemlab.notation import (
    MIXED,
    SOLUTION,
    SURFACE,
    apply_rename,
    build,
    carry_over,
    defaults,
    from_model,
    inactive,
    parse,
    render,
    values_of,
    variables,
)
from echemlab.surface import SurfaceCouple, SurfaceModel, SurfaceSquare
from echemlab.tables import BV, MHC, spec_to_tables

MED_TEXT = """\
# Med on carbon: adsorbed couple, release, second oxidation in solution
Med(ads) = Med+(ads) + e
Med+(ads) = Med+(sol)
Med+(sol) = Med2+(sol) + e
"""


def same(a, b) -> bool:
    """Dataclass equality with NaN equal to NaN (a draft holds NaN where values are empty)."""
    return repr(a) == repr(b)


def tables_equal(a: MechanismSpec, b: MechanismSpec) -> bool:
    """The builder's three tables of two specs are identical (NaN equal to NaN)."""
    return all(x.equals(y) for x, y in zip(spec_to_tables(a), spec_to_tables(b)))


def parsed(text: str):
    """The scheme of a text that must parse."""
    p = parse(text)
    assert p.ok, [str(e) for e in p.errors]
    return p.scheme


def errors(text: str) -> list[str]:
    """The error messages of a text that must not parse."""
    p = parse(text)
    assert not p.ok and p.scheme is None
    return [str(e) for e in p.errors]


# ------------------------------------------------------------------- templates
@pytest.mark.parametrize(
    "name, text",
    [
        ("ECE", "A + e = B\nB = C  [irreversible]\nC + e = D\n"),
        ("EE", "A = B + e\nB = C + e\n"),
        ("Square scheme (1e⁻/1H⁺)",
         "Ox + e = Red\nOx + H+ = HOx\nHOx + e = HRed\nRed + H+ = HRed  [cycle]\n"),
    ],
)  # fmt: skip
def test_template_text_gives_exactly_the_template_tables(name, text):
    """The text of ECE, EE and the square scheme gives the tables of their templates."""
    tpl = TEMPLATES[name]()
    scheme = parsed(text)
    assert scheme.kind == SOLUTION
    # structure alone: the defaults (empty values) give the template's tables except the
    # bulk of the first species, which is the template's only filled-in value
    empty = build(scheme, defaults(scheme), base=tpl).model
    assert [s.name for s in empty.species] == [s.name for s in tpl.species]
    assert [s.c_mM for s in empty.species] == [0.0] * len(tpl.species)
    full = build(scheme, values_of(tpl, scheme), base=tpl)
    assert full.problems == ()
    assert same(full.model, tpl)
    assert tables_equal(full.model, tpl)
    # and rendering the template gives this text back, character for character
    assert from_model(tpl).text == text


def test_every_template_round_trips():
    """tables -> text -> tables keeps structure and values for every template."""
    for name, make in TEMPLATES.items():
        tpl = make()
        r = from_model(tpl)
        assert r.notes == ()
        back = build(parsed(r.text), r.values, base=tpl)
        assert same(back.model, tpl), name


def test_dimerization_and_second_order_kinds():
    """The stoichiometry decides the kind; k units follow it."""
    scheme = parsed(
        "A + e = B\n2 B = B2\n2B =\nB + A = C\n2 B = A + C\nB =\nB = C\n"
    )  # fmt: skip
    kinds = [s.kind for s in scheme.steps]
    assert kinds == ["dimerization", "dimerization", "second_order", "disproportionation",
                     "first_order", "reversible"]  # fmt: skip
    units = {v.key: v.unit for v in variables(scheme)}
    assert units["C[2 B > B2].k"] == "M⁻¹ s⁻¹"
    assert units["C[B > ∅].k"] == "s⁻¹"
    assert "C[B > C].kb" in units and "C[B > ∅].kb" not in units


def test_pka_bounds_are_optional_variables_of_each_transfer():
    """pKa Ox / pKa Red are optional per-transfer variables, empty = no bound."""
    scheme = parsed("Ox + H+ + e = Red\n")
    rows = {v.key: v for v in variables(scheme)}
    assert rows["ET[Ox/Red].pKa_ox"].optional and rows["ET[Ox/Red].pKa_red"].optional
    values = defaults(scheme) | {"ET[Ox/Red].pKa_ox": 4.0, "c[Ox]": 1.0}
    spec = build(scheme, values).model
    assert spec.transfers[0].pKa_ox == 4.0 and spec.transfers[0].pKa_red is None
    assert spec.transfers[0].protons == 1
    assert values_of(spec, scheme)["ET[Ox/Red].pKa_ox"] == 4.0


def test_oxidation_either_way_and_protons_with_the_electrons():
    """A = B + e and B + e = A are the same transfer; H⁺ sits with the electrons."""
    a, b = parsed("A = B + 2 H+ + 2 e\n"), parsed("B + 2 H+ + 2e = A\n")
    assert a.transfers[0].ox == b.transfers[0].ox == "B"
    assert a.transfers[0].n == b.transfers[0].n == 2
    assert a.transfers[0].protons == b.transfers[0].protons == 2
    assert a.species == ("A", "B") and b.species == ("B", "A")  # order as written
    assert "H⁺ goes on the side of the electrons" in errors("A + e = B + H+")[0]


# ------------------------------------------------------------------- surface, film, mixed
def test_all_ads_text_gives_a_surface_layer():
    """All (ads): a Langmuir chain, couple j oxidising S(j-1), whatever the line order."""
    scheme = parsed("B(ads) = C(ads) + e\nA(ads) = B(ads) + e\n")
    assert (scheme.kind, scheme.regime) == (SURFACE, "layer")
    assert scheme.states == ("A", "B", "C")
    values = defaults(scheme) | {"S.Gamma": 1e-10, "SC[B/A].E0": 0.1, "SC[C/B].E0": 0.3}
    model = build(scheme, values).model
    assert isinstance(model, SurfaceModel) and model.tau_film_s is None
    assert [c.E0 for c in model.couples] == [0.1, 0.3]
    model.validate()


def test_film_text_gives_the_finite_film():
    """(film): the finite film (τ = d²/D_ct), Γ_T and τ as its variables; Nernstian by
    default, and a Butler–Volmer or Marcus boundary (k_s = k⁰/d, s⁻¹)."""
    scheme = parsed("A(film) = B(film) + e\n")
    assert scheme.regime == "film"
    keys = [v.key for v in variables(scheme)]
    assert keys == ["S.Gamma", "S.tau_film", "SC[B/A].E0", "SC[B/A].kinetics", "SC[B/A].ks",
                    "SC[B/A].alpha", "SC[B/A].lambda_eV"]  # fmt: skip
    model = build(scheme, {"S.Gamma": 2e-9, "S.tau_film": 0.5, "SC[B/A].E0": 0.2}).model
    assert model.tau_film_s == 0.5 and model.couples[0].reversible
    model.validate()
    values = {"S.Gamma": 2e-9, "S.tau_film": 0.5, "SC[B/A].E0": 0.2,
              "SC[B/A].kinetics": BV, "SC[B/A].ks": 3.0, "SC[B/A].alpha": 0.4}  # fmt: skip
    kinetic = build(scheme, values).model
    assert kinetic.couples[0].ks_s == 3.0 and kinetic.couples[0].alpha == 0.4
    kinetic.validate()
    assert values_of(kinetic, scheme)["SC[B/A].kinetics"] == BV
    no_alpha = {k: v for k, v in values.items() if k != "SC[B/A].alpha"}
    # α is inactive for Marcus: left empty it must not block the build
    marcus = build(scheme, no_alpha | {"SC[B/A].kinetics": MHC, "SC[B/A].lambda_eV": 0.6}).model
    assert marcus.couples[0].lambda_eV == 0.6
    marcus.validate()
    assert inactive(scheme, values) == {"SC[B/A].lambda_eV"}


def test_surface_square_text():
    """The 1e⁻/1H⁺ square on the surface: both pKa given, E0' of HOx/HRed derived."""
    text = ("Red(ads) = Ox(ads) + e\nHRed(ads) = HOx(ads) + e\nOx(ads) + H+ = HOx(ads)\n"
            "Red(ads) + H+ = HRed(ads)\n")  # fmt: skip
    scheme = parsed(text)
    assert scheme.regime == "square"
    target = SurfaceModel(
        couples=(SurfaceCouple(E0=0.2, ks_s=50.0, alpha=0.4),), Gamma_mol_cm2=1e-10,
        square=SurfaceSquare(pH=6.0, pKa_ox=4.0, pKa_red=8.0, ks_s=20.0, alpha=0.6,
                             kH_ox=1e9, kH_red=2e9),
    )  # fmt: skip
    values = values_of(target, scheme)
    assert values["SP[Ox + H+ > HOx].pKa"] == 4.0
    assert values["SC[HOx/HRed].ks"] == 20.0
    model = build(scheme, values, base=target).model
    assert same(model, target)
    model.validate()
    assert from_model(target, previous=text).text == text
    assert parse(from_model(target).text).ok


def test_med_mixed_text_gives_the_mixed_model_of_the_forms():
    """The Med text is a mixed model equal to the one the forms build (mixed.med_model)."""
    scheme = parsed(MED_TEXT)
    assert scheme.kind == MIXED
    assert scheme.states == ("Med", "Med+") and scheme.species == ("Med+", "Med2+")
    target = mixed.med_model(E0_1=0.32, Gamma0_mol_cm2=1e-10, Gamma_max_mol_cm2=2e-10)
    r = from_model(target, previous=MED_TEXT)
    assert r.text == MED_TEXT  # same structure: the user's text, comment and names kept
    model = build(scheme, r.values, base=target).model
    assert isinstance(model, MixedModel)
    assert same(model, target)
    model.validate()
    # the generated list by phase: dissolved Med+ and Med2+, the layer, the exchange
    phases = {v.key: v.phase for v in variables(scheme)}
    assert phases["D[Med+]"] == "sol" and phases["S.Gamma_max"] == "ads"
    assert "X[Med+/Med+].k_des" in phases


def test_med_is_never_written_as_an_ee():
    """Med on the electrode is a mixed model; the EE template is generic."""
    assert parsed(MED_TEXT).kind == MIXED
    assert "Med" not in from_model(TEMPLATES["EE"]()).text


def test_mixed_model_rendered_without_previous_text_parses_back():
    """Canonical text of a mixed model: deterministic, and it parses to the same model."""
    target = mixed.med_model(E0_1=0.32, Gamma0_mol_cm2=1e-10, Gamma_max_mol_cm2=2e-10)
    r = from_model(target)
    assert r.text == from_model(target).text
    assert same(build(parsed(r.text), r.values, base=target).model, target)


@pytest.mark.parametrize(
    "law",
    [
        dict(beta=1.5, lam=0.4, mu=0.2),  # Frumkin, coefficients the text cannot show
        dict(sigma_E0_V=0.03),  # E0' dispersion
        dict(lambda_eV=0.8),  # Marcus: a kinetics choice the mixed text now offers
    ],
    ids=["frumkin", "dispersion", "marcus"],
)
def test_mixed_laws_survive_the_text_round_trip(law):
    """A mixed model through Text keeps its layer's interactions and
    E0' dispersion from the base (they were rebuilt with base None and dropped silently),
    and a Marcus couple reads back as Marcus."""
    target = mixed.med_model(E0_1=0.32, Gamma0_mol_cm2=1e-10, Gamma_max_mol_cm2=2e-10)
    law = dict(law)  # never mutate the parametrization
    lam_eV = law.pop("lambda_eV", None)
    c = target.surface.couples[0]
    if lam_eV is not None:
        c = SurfaceCouple(E0=c.E0, n=c.n, ks_s=c.ks_s, alpha=c.alpha, lambda_eV=lam_eV)
    lay = SurfaceModel((c,), target.surface.Gamma_mol_cm2, **law)
    target = MixedModel(target.solution, lay, target.exchanges, target.Gamma_max_mol_cm2)
    for previous in (MED_TEXT, None):
        r = from_model(target, previous=previous)
        assert not r.problems
        built = build(parsed(r.text), r.values, base=target)
        assert not built.problems, built.problems
        assert same(built.model, target)


def test_mixed_chain_note_names_the_dropped_interactions():
    """A mixed text edited into a chain cannot keep the old layer's Frumkin coefficients:
    Built.notes says so (never a silent drop)."""
    target = mixed.med_model(E0_1=0.32, Gamma0_mol_cm2=1e-10, Gamma_max_mol_cm2=2e-10)
    target = MixedModel(target.solution, SurfaceModel(target.surface.couples, 1e-10, beta=1.0),
                        target.exchanges, target.Gamma_max_mol_cm2)  # fmt: skip
    chain = MED_TEXT + "Med+(ads) = Med2+(ads) + e\n"
    scheme = parsed(chain)
    built = build(scheme, defaults(scheme), base=target)
    assert any("Frumkin interactions dropped" in n for n in built.notes)
    assert not built.model.surface.has_interactions


def test_mixed_square_is_refused_by_the_text():
    """The text takes no square on a mixed layer, so Tables → Text
    refuses it by name instead of rendering a 2-state chain that drops the square."""
    sq = SurfaceSquare(pH=7.0, pKa_ox=5.0, pKa_red=9.0, ks_s=20.0, kH_ox=1e9, kH_red=1e10)
    sol = MechanismSpec("P", (SpeciesSpec("P", 1e-5, 0.0), SpeciesSpec("Q", 1e-5, 0.0)),
                        (ElectronTransfer("Q", "P", 2.5, 1, None),))  # fmt: skip
    m = MixedModel(sol, SurfaceModel((SurfaceCouple(E0=0.0, ks_s=50.0),), 1e-10, square=sq),
                   (mixed.Exchange(3, "P", 0.0, 1.0),))  # fmt: skip
    m.validate()
    for previous in (None, MED_TEXT):
        r = from_model(m, previous=previous)
        assert r.problems and "square" in r.problems[0]


# ------------------------------------------------------- dissolution
SOLID_TEXT = """\
Med(ads) = Med+(ads) + e
Med+(ads) = Med+(sol)
Med+(sol) = Med2+(sol) + e
Med(ads) = Med(sol)  [solubility]  # the solid's own solubility, S0
"""


def _med_solid(law: str = "solubility", reprecipitate: bool = False) -> MixedModel:
    """Med⁰(s) ⇌ Med⁺(ads) + e⁻, Med⁺ released, Med⁰ dissolving at its solubility (or a
    salt's Ksp) to Med(aq) (test_mixed's _med_solid without the Med(aq) oxidation)."""
    sol = MechanismSpec(
        "Med(aq)",
        (SpeciesSpec("Med+", 6.6e-6, 0.0), SpeciesSpec("Med2+", 6.6e-6, 0.0),
         SpeciesSpec("Med", 6.9e-6, 0.0)),
        (ElectronTransfer("Med2+", "Med+", 0.415, 1, 5e-3),),
    )  # fmt: skip
    lay = SurfaceModel(couples=(SurfaceCouple(E0=0.17, ks_s=5.0),), Gamma_mol_cm2=1e-9)
    if law == "ksp":
        dis = mixed.Dissolution(0, "Med", 1e-2, None, "ksp", 5e-7, 100.0, 2, reprecipitate)
    else:
        dis = mixed.Dissolution(0, "Med", 1e-2, 5e-3, reprecipitate=reprecipitate)
    return MixedModel(sol, lay, (mixed.Exchange(1, "Med+", 0.0, 0.05), dis))


@pytest.mark.parametrize("law, rep", [("solubility", False), ("solubility", True),
                                      ("ksp", False)])  # fmt: skip
def test_dissolution_round_trips_through_the_text(law, rep):
    """A model with a Dissolution renders as X(ads) = Y(sol) [law], parses back to the same
    structure, and builds the same model from its values (both laws, reprecipitation)."""
    target = _med_solid(law, rep)
    r = from_model(target)
    assert not r.problems, r.problems
    assert f"Med(ads) = Med(sol)  [{law}]" in r.text
    assert "Med+(ads) = Med+(sol)\n" in r.text  # the Langmuir exchange stays bare
    scheme = parsed(r.text)
    assert [x.law for x in scheme.exchanges] == [notation.LANGMUIR, law]
    model = build(scheme, r.values, base=target).model
    assert same(model, target)
    model.validate()
    assert r.values["X[Med/Med].reprecipitate"] == ("yes" if rep else "no")


def test_dissolution_text_variables_and_defaults():
    """[solubility] asks for k_dis and S₀, [ksp] for k_dis, Ksp, the counter-ion and ν (1 by
    default); both offer reprecipitation as a choice, 'no' by default. Values typed in the
    text build the model; the user's text is kept when the structure matches."""
    scheme = parsed(SOLID_TEXT)
    keys = {v.key: v for v in variables(scheme)}
    assert {"X[Med/Med].k_dis", "X[Med/Med].S0", "X[Med/Med].reprecipitate"} <= set(keys)
    assert "X[Med/Med].k_des" not in keys and "X[Med/Med].Ksp" not in keys
    assert keys["X[Med/Med].reprecipitate"].choices == ("no", "yes")
    assert defaults(scheme)["X[Med/Med].reprecipitate"] == "no"
    ksp = parsed(SOLID_TEXT.replace("[solubility]", "[ksp]"))
    kk = {v.key: v for v in variables(ksp)}
    assert {"X[Med/Med].Ksp", "X[Med/Med].counter_mM", "X[Med/Med].nu"} <= set(kk)
    assert "X[Med/Med].S0" not in kk and kk["X[Med/Med].nu"].default == 1.0
    target = _med_solid()
    assert from_model(target, previous=SOLID_TEXT).text == SOLID_TEXT
    values = values_of(target, scheme)
    values["X[Med/Med].S0"] = "junk"
    assert any("S₀" in p for p in build(scheme, values, base=target).problems)
    vk = values_of(_med_solid("ksp"), ksp)
    vk["X[Med/Med].nu"] = 1.5
    assert any("whole number" in p for p in build(ksp, vk).problems)


def test_dissolution_law_change_keeps_k_dis():
    """Switching [solubility] to [ksp] keeps k_dis (keyed by the exchange, not the law)
    and drops S₀; dropping the attribute makes it a Langmuir exchange again."""
    old = parsed(SOLID_TEXT)
    new = parsed(SOLID_TEXT.replace("[solubility]", "[ksp]"))
    values = values_of(_med_solid(), old)
    carry = carry_over(values, old, new)
    assert carry.values["X[Med/Med].k_dis"] == 1e-2
    assert "X[Med/Med].S0" in carry.removed
    plain = parsed(SOLID_TEXT.replace("  [solubility]", ""))
    assert [x.law for x in plain.exchanges] == [notation.LANGMUIR] * 2


def test_dissolution_text_round_trip_never_rounds_nu():
    """A Langmuir exchange and a dissolution of the same pair round-trip; ν is never
    rounded or replaced (1.5, True, np.bool_ are problems and leave ν NaN, so the model
    is refused), an empty cell (None, pd.NA) is 1, an integer stays exact."""
    import numpy as np
    import pandas as pd

    sol = MechanismSpec("A", (SpeciesSpec("A", 1e-5, 0.0), SpeciesSpec("C", 1e-5, 0.0)),
                        (ElectronTransfer("C", "A", 0.3, 1, 1e-2),))  # fmt: skip
    lay = SurfaceModel(couples=(SurfaceCouple(E0=0.1, ks_s=5.0),), Gamma_mol_cm2=1e-9)
    both = MixedModel(sol, lay, (mixed.Exchange(0, "A", 0.0, 2.0),
                                 mixed.Dissolution(0, "A", 1e-2, 5e-3)))  # fmt: skip
    both.validate()
    r = from_model(both)
    assert not r.problems, r.problems
    assert same(build(parsed(r.text), r.values, base=both).model, both)
    ksp = parsed(SOLID_TEXT.replace("[solubility]", "[ksp]"))
    values = values_of(_med_solid("ksp"), ksp)
    for bad in (1.5, True, np.bool_(True), 0, "junk"):
        built = build(ksp, {**values, "X[Med/Med].nu": bad})
        assert any("whole number" in p or "must be a number" in p for p in built.problems)
        assert math.isnan(built.model.exchanges[1].nu)
        with pytest.raises(ValueError, match="nu must be an integer"):
            built.model.validate()
    for empty in (None, pd.NA, math.nan, ""):
        built = build(ksp, {**values, "X[Med/Med].nu": empty})
        assert not built.problems and built.model.exchanges[1].nu == 1
    for key in ("k_dis", "Ksp", "counter_mM"):  # np.bool_ is not 1.0
        built = build(ksp, {**values, f"X[Med/Med].{key}": np.bool_(True)})
        assert any("must be a number" in p for p in built.problems), key
    big = np.int64(9007199254740993)
    assert build(ksp, {**values, "X[Med/Med].nu": big}).model.exchanges[1].nu == int(big)


@pytest.mark.parametrize(
    "text, fragment",
    [
        ("A + e = B\nB = C  [solubility]", "is for an exchange"),
        ("A + e = B\nB = C  [ksp, irreversible]", "is for an exchange"),
        ("A + e = B  [ksp]", "takes no attribute"),
        ("A(ads) = B(ads) + e\nA(ads) = A  [solubility, ksp]\nA = C + e", "[solubility] or [ksp]"),
        ("A(ads) = B(ads) + e\nA(ads) = A  [solubility, fast]\nA = C + e", "without attributes"),
        (
            "A(ads) = B(ads) + e\nA(ads) = A  [solubility]\nA(ads) = C  [ksp]\nA = C + e",
            "already dissolves",
        ),
    ],
)
def test_dissolution_text_refusals(text, fragment):
    """[solubility]/[ksp] only on an exchange, one law per line; the model's own limits
    still apply (one dissolution per solid state)."""
    msgs = errors(text)
    assert any(fragment in m for m in msgs), msgs


# ------------------------------------------------------- film losing material
FILM_TEXT = """\
Med(film) = Med+(film) + e
Med+(film) = Med2+(film) + e
P(sol) + e = Q(sol)
Med2+(film) = P(sol)  # released through the outer face
Med(film) = P(sol)  [solubility]
"""


def _film_model() -> MixedModel:
    """A Med chain film releasing S2 and dissolving S0 (fraction law) into P."""
    sol = MechanismSpec("P", (SpeciesSpec("P", 1e-5, 0.0), SpeciesSpec("Q", 1e-5, 0.0)),
                        (ElectronTransfer("P", "Q", 1.5, 1, None),))  # fmt: skip
    lay = SurfaceModel(couples=(SurfaceCouple(E0=0.2), SurfaceCouple(E0=0.55)),
                       Gamma_mol_cm2=3e-10, tau_film_s=2.0)  # fmt: skip
    ex = (mixed.Exchange(2, "P", 0.0, 0.5), mixed.Dissolution(0, "P", 1e-3, 1e-3))
    return MixedModel(sol, lay, ex)


def test_film_text_is_a_mixed_film():
    """(film) with (sol) is a mixed model whose surface side is the finite film: τ asked
    for, no Γ_max, no k_ads and no reprecipitation; kinetics Nernstian or
    Butler–Volmer only. It builds the model the forms would."""
    scheme = parsed(FILM_TEXT)
    assert scheme.kind == MIXED and scheme.regime == "film"
    assert [x.phase for x in scheme.exchanges] == ["film", "film"]
    var = {v.key: v for v in variables(scheme)}
    assert "S.tau_film" in var and var["S.tau_film"].phase == "film"
    assert "S.Gamma_max" not in var
    assert "X[Med2+/P].k_ads" not in var and "X[Med2+/P].k_des" in var
    assert "X[Med/P].reprecipitate" not in var and "X[Med/P].S0" in var
    assert var["SC[Med+/Med].kinetics"].choices == notation.MIXED_KINETICS
    target = _film_model()
    r = from_model(target, previous=FILM_TEXT)
    assert r.text == FILM_TEXT  # same structure: the user's text and comment kept
    model = build(scheme, r.values, base=target).model
    assert same(model, target)
    model.validate()


def test_film_model_renders_as_film_lines_and_parses_back():
    """The canonical text of a mixed film writes X(film) = Y(sol) and reads back as the
    same model; a mixed layer still writes (ads) (unchanged)."""
    target = _film_model()
    r = from_model(target)
    assert not r.problems, r.problems
    assert "(film) = P(sol)\n" in r.text and "(film) = P(sol)  [solubility]" in r.text
    assert "(ads)" not in r.text
    assert same(build(parsed(r.text), r.values, base=target).model, target)
    layer = mixed.med_model(E0_1=0.32, Gamma0_mol_cm2=1e-10, Gamma_max_mol_cm2=2e-10)
    assert "Med+(ads) = Med+(sol)" in from_model(layer).text


def test_film_text_without_exchange_is_a_film_beside_a_solution():
    """A film and a solution transfer without exchange: parallel channels (valid)."""
    scheme = parsed("A(film) = B(film) + e\nC + e = D\n")
    assert scheme.kind == MIXED and scheme.regime == "film" and not scheme.exchanges
    values = {**defaults(scheme), "S.Gamma": 1e-10, "S.tau_film": 0.5, "SC[B/A].E0": 0.1,
              "D[C]": 1e-5, "D[D]": 1e-5, "c[C]": 1.0, "ET[C/D].E0": 0.3}  # fmt: skip
    model = build(scheme, values).model
    assert model.surface.tau_film_s == 0.5
    model.validate()


# ------------------------------------------------------------------- refusals
@pytest.mark.parametrize(
    "text, line, fragment",
    [
        ("A(solid) = B + e", 1, "(solid) is reserved"),
        ("A + e = B\nMed(s) = Med+(s) + e", 2, "(s) is ambiguous"),
        ("A(xyz) + e = B", 1, "unknown phase"),
        ("A + e = B(ads)", 1, "stays in one phase"),
        ("A(film) = B(film) + e\nC(ads) = D(ads) + e", 1, "either an (ads) monolayer or a (film)"),
        # a film with dissolved species is a mixed model; (film) with (ads) is not
        ("A(film) = B(film) + e\nC + e = D\nB(ads) = C", 1, "either an (ads) monolayer or a"),
        ("A(film) = B(film) + e\nB(film) = B", 2, "at least one electron transfer in solution"),
        ("A(film) = B(film) + e\nC + e = D\nB(film) = 2 C", 3, "an exchange is one surface"),
        ("A(ads) = B(ads)", 1, "chemical steps between surface species"),
        ("A(ads) + H+ + e = B(ads)", 1, "surface couples take no H⁺"),
        ("A(ads) = B(ads) + e\nB(ads) = B\nB + H+ = HB\nB = C + e", 3, "no pH dependence"),
        ("A(ads) = B(ads) + e\nB(ads) = B\nB = C + e\nC + H+ + e = D", 4, "no pH dependence"),
        ("A(ads) = B(ads) + e\nB(ads) = B\nB = C + e\n2 C = D", 4, "first-order and reversible"),
        ("A(ads) = B(ads) + e\nB(ads) = B\nB = C + e\nC = D  [fast]", 4, "fast (lumped)"),
        ("A(ads) = B(ads) + e\nB(ads) = B", 2, "at least one electron transfer in solution"),
        ("A(ads) = B(ads) + e\nX(ads) = B\nB = C + e", 2, "X(ads) is in no surface couple"),
        ("A(ads) = B(ads) + e\nA(ads) = C(ads) + e", 1, "without branches"),
        ("A(ads) = B(ads) + e\nB(ads) = C(ads) + e\nC(ads) = A(ads) + e", 1, "one chain"),
        ("A = B", 1, "at least one electron transfer"),
        ("A + e = B\nA + e = B", 1, "the same electron transfer twice"),
        ("A + e = B\nB = C + D", 2, "not a supported step"),
        ("A + e = B\nB -> C", 2, "write every step with '='"),
        ("A + e = B\nB = C  [slow]", 2, "unknown attribute"),
        ("A + e = B\nB + C = D  [fast]", 2, "can be [fast]"),
        ("A + e = B\nB = C  [cycle]", 2, "[cycle] is for protonation"),
        ("A + e = B + e", 1, "electrons on both sides"),
        ("A + A + e = B", 1, "write 2 A"),
        ("A+B + e = C", 1, "is not a species name"),
        ("A + + e = B", 1, "a '+' with nothing"),
        ("= A + e", 1, "nothing on the left"),
        ("2 A + e = B", 1, "no stoichiometry on the species of a transfer"),
        ("A + e(ads) = B", 1, "takes no phase"),
        ("HA = A + H+", 1, "write the protonation forwards"),
    ],
)  # fmt: skip
def test_refusals_name_the_line_and_the_reason(text, line, fragment):
    """What the models cannot do is refused with its line and a reason, never built."""
    msgs = errors(text)
    hit = [m for m in msgs if fragment in m]
    assert hit, msgs
    assert hit[0].startswith(f"line {line}") or hit[0].startswith(f"lines {line}")


def test_errors_count_lines_through_comments_and_blanks():
    """Line numbers are the editor's: comments and blank lines count."""
    text = "# header\n\nA + e = B   # first\n\nB = C = D\nC + e\n"
    assert errors(text) == ["line 5: more than one '='", "line 6: no '='"]


def test_empty_text_and_only_comments():
    """No reaction is an error without a line, never a crash."""
    assert errors("") == ["write at least one reaction"]
    assert errors("# nothing yet\n   \n") == ["write at least one reaction"]


def test_safety_net_refuses_what_only_the_model_knows():
    """A structure the line checks pass but the model refuses (a protonation loop)."""
    msgs = errors("A + e = B\nA + H+ = HA\nHA + H+ = A\n")
    assert any("not supported by the model" in m and "closed loop" in m for m in msgs), msgs


def test_malformed_lines_never_crash():
    """Random junk returns errors (or a scheme), never an exception."""
    rng = random.Random(39)
    alphabet = list("AB e+=()[]#2 H\n") + ["(ads)", "(sol)", "(film)", "(solid)", "[fast]", " + "]
    for _ in range(2000):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 30)))
        p = parse(text)
        assert p.ok or p.errors
        if p.ok:  # whatever parses renders and parses back to the same shape
            again = parsed(render(p.scheme))
            assert notation._shape(again) == notation._shape(p.scheme)
            variables(p.scheme)


# ------------------------------------------------------------------- values, carry-over
def test_round_trip_keeps_structure_and_values():
    """text -> model -> text: same shape, same values; render is deterministic."""
    text = "A + e = B\nB = C  [irreversible, base]\nC + 2 H+ + 2 e = D\n"
    scheme = parsed(text)
    values = defaults(scheme)
    for i, key in enumerate(sorted(k for k in values if not k.endswith(".kinetics"))):
        values[key] = 0.1 * (i + 1)
    values["ET[A/B].kinetics"] = BV
    values["ET[C/D].kinetics"] = MHC
    spec = build(scheme, values).model
    r = from_model(spec)
    assert r.text == text
    assert r.text == render(parsed(r.text))
    back = build(parsed(r.text), r.values).model
    assert same(back, spec)
    # what the choices leave unused is not carried as data by the model
    unused = inactive(scheme, values)
    assert "ET[A/B].lambda_eV" in unused and "ET[C/D].alpha" in unused


def test_values_survive_editing_the_text():
    """Inserting a line keeps every value; new variables start empty; removed ones go."""
    old = parsed("A + e = B\nB = C  [irreversible]\n")
    values = defaults(old) | {"D[A]": 1e-5, "ET[A/B].E0": 0.2, "C[B > C].k": 3.0}
    new = parsed("A + e = B\nB = C\nC + e = D\n")  # reversible now, one more transfer
    co = carry_over(values, old, new)
    assert co.values["D[A]"] == 1e-5 and co.values["ET[A/B].E0"] == 0.2
    assert co.values["C[B > C].k"] == 3.0  # k kept when [irreversible] is removed
    assert math.isnan(co.values["C[B > C].kb"]) and "C[B > C].kb" in co.new
    assert math.isnan(co.values["ET[C/D].E0"])
    assert co.renames == ()
    gone = carry_over(co.values, new, parsed("A + e = B\n"))
    assert "ET[C/D].E0" in gone.removed and "C[B > C].k" in gone.removed


def test_a_renamed_species_is_flagged_not_moved():
    """Renaming B to X keeps nothing silently: the rename is offered, then applied."""
    old = parsed("A + e = B\nB = C  [irreversible]\n")
    values = defaults(old) | {"D[B]": 7e-6, "ET[A/B].E0": 0.2, "C[B > C].k": 3.0}
    new = parsed("A + e = X\nX = C  [irreversible]\n")
    co = carry_over(values, old, new)
    assert math.isnan(co.values["D[X]"]) and math.isnan(co.values["ET[A/X].E0"])
    assert co.removed["D[B]"] == 7e-6
    assert co.renames == (notation.Rename("B", "X", "sol", True),)
    moved = apply_rename(co, old, new, co.renames[0])
    assert moved["D[X]"] == 7e-6 and moved["ET[A/X].E0"] == 0.2
    assert moved["C[X > C].k"] == 3.0
    kin = parsed("A + e = B\n")
    co = carry_over(defaults(kin) | {"ET[A/B].kinetics": BV}, kin, parsed("A + e = X\n"))
    assert apply_rename(co, kin, parsed("A + e = X\n"), co.renames[0])["ET[A/X].kinetics"] == BV


def test_rename_of_a_surface_state_is_flagged():
    """Surface states are renamed by phase too; their couple values follow on request."""
    old = parsed(MED_TEXT)
    values = defaults(old) | {"SC[Med+/Med].E0": 0.32}
    new = parsed(MED_TEXT.replace("Med(ads)", "T0(ads)"))
    co = carry_over(values, old, new)
    assert co.renames == (notation.Rename("Med", "T0", "ads", True),)
    assert apply_rename(co, old, new, co.renames[0])["SC[Med+/T0].E0"] == 0.32


def test_rename_never_overwrites_a_value_already_typed():
    """apply_rename fills only empty targets."""
    old, new = parsed("A + e = B\n"), parsed("A + e = X\n")
    co = carry_over(defaults(old) | {"D[B]": 1e-5}, old, new)
    typed = notation.CarryOver(co.values | {"D[X]": 2e-5}, co.kept, co.new, co.removed,
                               co.renames)  # fmt: skip
    assert apply_rename(typed, old, new, co.renames[0])["D[X]"] == 2e-5


def test_junk_values_are_problems_not_crashes():
    """A value that is not a number, or a choice not offered, is a problem of the build."""
    scheme = parsed(MED_TEXT)
    values = defaults(scheme) | {"D[Med+]": "fast", "SC[Med+/Med].kinetics": "instant"}
    built = build(scheme, values)
    assert any("must be a number" in p for p in built.problems)
    assert any("must be one of" in p for p in built.problems)  # a kinetics not offered
    film = parsed(FILM_TEXT)  # a mixed film takes no Marcus (a layer does)
    built = build(film, defaults(film) | {"SC[Med+/Med].kinetics": MHC})
    assert any("must be one of" in p for p in built.problems)
    assert built.model is not None


def test_base_settings_are_kept_or_named():
    """Settings with no place in the text come from the previous model, or are named."""
    frumkin = SurfaceModel(couples=(SurfaceCouple(E0=0.1),), lam=0.5, T_K=300.0, Ru_ohm=20.0)
    layer = parsed("A(ads) = B(ads) + e\n")
    kept = build(layer, values_of(frumkin, layer), base=frumkin)
    assert kept.model.lam == 0.5 and kept.model.T_K == 300.0 and kept.notes == ()
    film = parsed("A(film) = B(film) + e\n")
    dropped = build(film, defaults(film), base=frumkin)
    assert dropped.model.lam == 0.0 and dropped.model.Ru_ohm == 20.0
    assert any("Frumkin" in n for n in dropped.notes)
    spec = TEMPLATES["Square scheme (1e⁻/1H⁺)"]()
    sol = build(parsed("Ox + e = Red\n"), {"c[Ox]": 1.0}, base=spec).model
    assert sol.pH == spec.pH and sol.name == spec.name


def test_species_in_no_reaction_are_noted_when_rendering():
    """The text cannot hold an inert species: rendering says so instead of hiding it."""
    tpl = TEMPLATES["ECE"]()
    spec = MechanismSpec(tpl.name, tpl.species, tpl.transfers[:1], ())
    r = from_model(spec)
    assert r.text == "A + e = B\n"
    assert any("C takes part in no reaction" in n for n in r.notes)


def test_previous_text_kept_only_for_the_same_structure():
    """from_model returns the previous text unchanged only when it is the same scheme."""
    tpl = TEMPLATES["ECE"]()
    mine = "# my ECE\nC + e = D\nA + e = B   # first wave\nB = C [irreversible]\n"
    # transfer order differs from the template's (ET1 = C/D): not the same scheme
    assert from_model(tpl, previous=mine).text == from_model(tpl).text
    mine = "# my ECE\nA + e = B   # first wave\nB = C [irreversible]\nC + e = D\n"
    assert from_model(tpl, previous=mine).text == mine
    assert from_model(tpl, previous="A = B = C").text == from_model(tpl).text


# ------------------------------------------------------------------- malformed cells and names
def test_huge_numbers_are_errors_not_crashes():
    """A coefficient of thousands of digits, or 10**400 as a value, raised."""
    assert "too large" in errors("A + " + "9" * 4400 + " e = B")[0]
    built = build(parsed("A + e = B\n"), {"D[A]": 10**400})
    assert any("must be a number" in p for p in built.problems)


def test_junk_choice_cells_are_problems_not_crashes():
    """pd.NA or an array in a kinetics cell raised on comparison."""
    import numpy as np
    import pandas as pd

    scheme = parsed("A + e = B\n")
    assert build(scheme, {"ET[A/B].kinetics": pd.NA}).problems == ()
    bad = build(scheme, {"ET[A/B].kinetics": np.array([1, 2])})
    assert any("must be one of" in p for p in bad.problems)


def test_square_needs_four_different_species():
    """A square naming one species twice became four independent states."""
    text = ("Ox(ads) + e = Red(ads)\nX(ads) + e = Ox(ads)\nOx(ads) + H+ = X(ads)\n"
            "Red(ads) + H+ = Ox(ads)\n")  # fmt: skip
    assert any("four different species" in m or "square" in m for m in errors(text))


def test_fast_equilibrium_that_cannot_be_lumped_is_refused():
    """The safety net now runs lumping (complete placeholders)."""
    msgs = errors("A + e = B\nA = B [fast]\n")
    assert any("fast equilibrium" in m for m in msgs), msgs
    assert parse("A + e = B\nB = C [fast]\n").ok


def test_cycle_without_a_square_is_refused():
    """[cycle] on a protonation that closes no square has nothing to derive its pKa from."""
    msgs = errors("A + e = B\nA + H+ = HA  [cycle]\n")
    assert msgs and msgs[0].startswith("line 2") and "[cycle]" in msgs[0]


def test_models_the_text_cannot_express_are_flagged():
    """Names with '/' or spaces collided in keys and rendered unparseable text."""
    spec = MechanismSpec(
        "odd",
        (SpeciesSpec("A/B", 1e-5, 1.0), SpeciesSpec("C", 1e-5), SpeciesSpec("A", 1e-5),
         SpeciesSpec("B/C", 1e-5)),
        (ElectronTransfer("A/B", "C", 0.1), ElectronTransfer("A", "B/C", 0.7)),
    )  # fmt: skip
    r = from_model(spec)
    assert r.problems and all("cannot be written as text" in p for p in r.problems)
    assert from_model(TEMPLATES["ECE"]()).problems == ()


def test_changing_n_or_protons_keeps_values_but_says_so():
    """A transfer's n or H⁺ edit kept its values silently; now it is named."""
    old = parsed("A + e = B\n")
    co = carry_over(defaults(old) | {"ET[A/B].E0": 0.2}, old, parsed("A + H+ + 2 e = B\n"))
    assert co.values["ET[A/B].E0"] == 0.2
    assert co.changed and "n 1 → 2" in co.changed[0] and "H⁺ 0 → 1" in co.changed[0]
    assert carry_over(co.values, old, old).changed == ()


def test_lumpable_square_of_fast_steps_with_a_proton_coupled_couple():
    """Placeholders at pH 7 on pH_ref 0 refused this lumpable structure."""
    assert parse("A + e = B\nC + H+ + e = D\nA = C [fast]\nB = D [fast]\n").ok


def test_inactive_and_huge_ints_never_raise():
    """inactive() on pd.NA / arrays, and a 5000-digit int in a message."""
    import numpy as np
    import pandas as pd

    scheme = parsed("A + e = B\n")
    assert "ET[A/B].k0" in inactive(scheme, {"ET[A/B].kinetics": pd.NA})
    inactive(scheme, {"ET[A/B].kinetics": np.array([1, 2])})
    built = build(scheme, {"D[A]": 10**5000})
    assert any("too large to show" in p for p in built.problems)
