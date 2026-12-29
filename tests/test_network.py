"""
test_network.py — the compiled reaction network.

Closed forms and identities only:
- K_lin equals echem-lab 1.x's hand-written `_chemistry_matrix` bit for bit, and the volume source
  equals 1.x's chemistry closure bit for bit, on every template and test mechanism;
- the equilibrated bulk: A ⇌ B and A + B ⇌ C against their closed forms, totals kept,
  a zero-total conserved group, a frozen protonation (k = 0) keeping its K;
- Wegscheider: a square's missing E⁰ (or pKa, or K of a chemical triangle) derived to
  round-off, an inconsistent one refused, two empty constants in one cycle named as
  underivable, overlapping cycles derived when their matrix has full column rank;
- compiler warnings: a non-conservative EC (`B →`), duplicates, a non-stationary bulk;
  illegal loops (Bieniasz 1996a §3.1, eqs. 27–28 warned, a legal loop and EC′ not, no
  repository model warned); the e⁻ row kept out of the conservation test;
- the second-order volume Jacobian against finite differences on its fixed pattern;
- regressions: shared empty keys, huge or infinite rate
  constants, an accepted near-closed loop's bulk, acyclic empty constants, small totals.
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from echemlab import engine, solution
from echemlab.mechanism import (
    SECOND_ORDER_KINDS,
    TEMPLATES,
    ChemicalStep,
    ElectronTransfer,
    MechanismSpec,
    SpeciesSpec,
    from_chemistry,
)
from echemlab.network import (
    F_RT,
    LN10,
    Network,
    Reaction,
    Species,
    _positive_conservation,
    compile_network,
    from_mechanism,
    illegal_loops,
    nullspace,
    wegscheider,
)
from echemlab.params import Chemistry, Electrode, Waveform

D = 1e-5


def _old_chemistry_matrix(spec, index):
    """1.x's solution._chemistry_matrix, kept here as the reference for K_lin."""
    K = np.zeros((len(index), len(index)))
    for c in spec.chemistry:
        a = index[c.reactants[0]]
        K[a, a] -= c.k
        if c.products:
            K[index[c.products[0]], a] += c.k
        if c.kind == "reversible":
            b = index[c.products[0]]
            K[b, b] -= c.kb
            K[a, b] += c.kb
    return K


def _old_chemistry(spec, index, c):
    """1.x's chemistry() closure in solution.simulate."""
    steps = [(index[s.reactants[0]], index[s.products[0]] if s.products else None, s.k,
              s.kb if s.kind == "reversible" else 0.0) for s in spec.chemistry]  # fmt: skip
    dc = np.zeros_like(c)
    for a, b, kf, kb in steps:
        rate = kf * c[..., a]
        if kb:
            rate = rate - kb * c[..., b]
        dc[..., a] -= rate
        if b is not None:
            dc[..., b] += rate
    return dc


def _filled(spec: MechanismSpec, rng) -> MechanismSpec:
    """A template with numbers in every NaN (structure kept), pH-resolved, lumped."""
    species = tuple(replace(s, D_cm2_s=D) for s in spec.species)
    transfers = tuple(replace(t, E0=0.1 * i) for i, t in enumerate(spec.transfers))
    chemistry = tuple(
        replace(
            c,
            k=float(rng.uniform(1, 1e3)),
            kb=None if c.kb is None and c.kind != "reversible" else float(rng.uniform(1, 9)),
            pKa=None if c.pKa is None else 6.5,
        )  # fmt: skip
        for c in spec.chemistry
    )
    return engine.as_spec(replace(spec, species=species, transfers=transfers, chemistry=chemistry))


def _ec(k=10.0, product=True):
    """A + e ⇌ B, B → C (or B → inactive)."""
    names = ("A", "B", "C") if product else ("A", "B")
    return MechanismSpec(
        "EC", tuple(SpeciesSpec(n, D, 1.0 if n == "A" else 0.0) for n in names),
        (ElectronTransfer("A", "B", 0.0),),
        (ChemicalStep("first_order", ("B",), ("C",) if product else (), k),),
    )  # fmt: skip


def _ce(kf=25.0, kb=100.0, bulk=(1.0, 0.0)):
    """A ⇌ B, B + e ⇌ R."""
    return MechanismSpec(
        "CE", (SpeciesSpec("A", D, bulk[0]), SpeciesSpec("B", D, bulk[1]), SpeciesSpec("R", D)),
        (ElectronTransfer("B", "R", 0.0),),
        (ChemicalStep("reversible", ("A",), ("B",), kf, kb=kb),),
    )  # fmt: skip


def _square_spec(pKa_red=None, pH=7.0, E2=0.2, k=1e9):
    """Ox/Red, HOx/HRed joined by two protonations (pKa of HOx 6)."""
    return MechanismSpec(
        "sq", tuple(SpeciesSpec(n, D, 1.0 if n == "Ox" else 0.0)
                    for n in ("Ox", "Red", "HOx", "HRed")),
        (ElectronTransfer("Ox", "Red", 0.0), ElectronTransfer("HOx", "HRed", E2)),
        (ChemicalStep("protonation", ("Ox",), ("HOx",), k, pKa=6.0),
         ChemicalStep("protonation", ("Red",), ("HRed",), k, pKa=pKa_red)),
        pH=pH,
    )  # fmt: skip


def _models():
    """Every template (filled), the simple modes, and the test mechanisms of this file."""
    rng = np.random.default_rng(26)
    out = {name: _filled(make(), rng) for name, make in TEMPLATES.items()}
    for mech in ("E", "EC", "EC'"):
        out[f"simple {mech}"] = from_chemistry(Chemistry(mechanism=mech, k_chem_s=3.0))
    out["EC inactive"] = _ec(product=False)
    out["CE"] = engine.as_spec(_ce())
    out["square pH 7"] = engine.as_spec(_square_spec())
    return out


# ---------------------------------------------------------------------- K_lin against 1.x
# 1.x's chemistry matrix is linear: the second-order templates (EC₂, DISP) have no K_lin
# to compare and are covered by test_second_order_native and test_literature_cases.
LINEAR_MODELS = [n for n, m in _models().items()
                 if not any(c.kind in SECOND_ORDER_KINDS for c in m.chemistry)]  # fmt: skip


@pytest.mark.parametrize("name", LINEAR_MODELS)
def test_j1_K_lin_and_volume_source_equal_1x_bit_for_bit(name):
    """The compiled K_lin and volume source are 1.x's, to 0.0 (not to round-off)."""
    spec = _models()[name]
    index = {s.name: i for i, s in enumerate(spec.species)}
    comp = compile_network(*from_mechanism(spec), check_cycles=False)
    old = _old_chemistry_matrix(spec, index)
    assert comp.K_lin is not None
    assert np.array_equal(comp.K_lin, old)
    c = np.random.default_rng(1).uniform(0, 2, (7, len(index)))
    assert np.array_equal(comp.volume_source(c), _old_chemistry(spec, index, c))


def test_j1_unresolved_square_compiles_at_its_pH_to_the_resolved_K_lin():
    """Compiling the protonations at the pH (H⁺ reservoir, k_b = k·Ka) gives at_pH's K."""
    spec = _square_spec(pKa_red=None)
    report = wegscheider(*from_mechanism(spec))
    net, values = from_mechanism(spec)
    direct = compile_network(net, values)
    resolved = compile_network(*from_mechanism(spec.at_pH()), check_cycles=False)
    assert np.array_equal(direct.K_lin, resolved.K_lin)
    assert "C2.pKa" in report.derived


def test_j1_run_is_unchanged_on_a_first_order_ec():
    """Same mechanism through the core twice: the compiled path is deterministic and
    reproduces the 1.x chemistry."""
    wave = Waveform("CV", E_start=0.4, E_vertex=-0.5, scan_rate_V_s=0.1)
    sim = solution.simulate(_ec(), Electrode(), wave)
    again = solution.simulate(_ec(), Electrode(), wave)
    assert np.array_equal(sim.current, again.current)


def test_lengths_equal_mesh_lengths():
    """The compiled characteristic lengths are solution.mesh_lengths' (planar)."""
    for name, spec in _models().items():
        comp = compile_network(*from_mechanism(spec), check_cycles=False)
        d_min = min(s.D_cm2_s for s in spec.species) * 1e-4
        c_max = max(s.c_mM for s in spec.species)
        assert comp.lengths(d_min, c_max) == solution.mesh_lengths(spec, Electrode()), name


# ---------------------------------------------------------------------- initial conditions
def test_equilibrated_bulk_of_a_reversible_step_is_the_closed_form():
    """A ⇌ B, K = k_f/k_b = 4, 1 mM of A typed: (0.2, 0.8) mM, total kept."""
    spec = _ce(kf=400.0, kb=100.0)
    eq = spec.at_pH()
    conc = [s.c_mM for s in eq.species]
    assert conc[0] == pytest.approx(0.2, rel=1e-13)
    assert conc[1] == pytest.approx(0.8, rel=1e-13)
    assert conc[2] == 0.0
    # The core starts from the same bulk whether or not at_pH ran first.
    comp = compile_network(*from_mechanism(spec), check_cycles=False)
    assert comp.equilibrium_bulk(np.array([1.0, 0.0, 0.0])) == pytest.approx(conc, rel=1e-13)
    # A bulk already at equilibrium is returned untouched (no round-off move).
    assert eq.at_pH() is eq


def test_equilibrated_bulk_of_a_second_order_step_and_its_zero_group():
    """A + B ⇌ C at K (mol/m³ units): a = 1 − x, b = 0.5 − x, x = K·a·b (quadratic); with
    B absent, B and C stay zero (a conserved group with zero total) and A is kept."""
    K_M = 2e3  # M⁻¹, so K = 2 (mol/m³)⁻¹
    net = Network(
        (Species("A", amount=1.0), Species("B", amount=0.5), Species("C")),
        (Reaction((("A", 1), ("B", 1)), (("C", 1),), params=(("kf", "k"), ("K", "K")),
                  label="C1"),),
    )  # fmt: skip
    comp = compile_network(net, {"k": 1e6, "K": K_M})
    c = comp.equilibrium_bulk(np.array([1.0, 0.5, 0.0]))
    K = K_M / 1e3
    # K x² − (1.5K + 1)x + 0.5K = 0, smaller root
    a, b, cc = K, -(1.5 * K + 1), 0.5 * K
    x = (-b - math.sqrt(b * b - 4 * a * cc)) / (2 * a)
    assert c == pytest.approx([1 - x, 0.5 - x, x], rel=1e-12)
    assert c[2] / (c[0] * c[1]) == pytest.approx(K, rel=1e-12)
    zero = comp.equilibrium_bulk(np.array([1.0, 0.0, 0.0]))
    assert list(zero) == [1.0, 0.0, 0.0]


def test_zero_total_group_of_products_gets_a_valid_equilibrated_bulk():
    """A + e ⇌ B, B ⇌ C: B and C absent from the bulk (a zero-total group) stay 0, no NaN,
    and the run starts."""
    spec = MechanismSpec(
        "EC rev", (SpeciesSpec("A", D, 1.0), SpeciesSpec("B", D), SpeciesSpec("C", D)),
        (ElectronTransfer("A", "B", 0.0),),
        (ChemicalStep("reversible", ("B",), ("C",), 10.0, kb=1.0),),
    )  # fmt: skip
    assert [s.c_mM for s in spec.at_pH().species] == [1.0, 0.0, 0.0]
    sim = solution.simulate(spec, Electrode(), Waveform("LSV", E_start=0.3, E_vertex=-0.3))
    assert np.all(np.isfinite(sim.current))


def test_square_bulk_split_equals_henderson_hasselbalch():
    """The general Newton reproduces 1.x's protonation-family split at any pH."""
    for pH in (2.0, 6.0, 7.0, 12.0):
        res = _square_spec(pKa_red=None, pH=pH).at_pH()
        conc = {s.name: s.c_mM for s in res.species}
        assert conc["Ox"] == pytest.approx(1 / (1 + 10 ** (6.0 - pH)), rel=1e-12)
        assert conc["Ox"] + conc["HOx"] == pytest.approx(1.0, rel=1e-14)


def test_frozen_protonation_keeps_its_K():
    """k = 0: the protonation is frozen but its pKa still splits the bulk (1.x behaviour)."""
    res = _square_spec(pKa_red=None, pH=6.0, k=0.0).at_pH()
    conc = {s.name: s.c_mM for s in res.species}
    assert conc["Ox"] == pytest.approx(0.5, rel=1e-12)


def test_equilibrated_bulk_changes_a_non_equilibrium_typed_bulk():
    """A CE typed with only A starts at A:B = k_b:k_f, in both engines' input."""
    spec = _ce(kf=25.0, kb=100.0)
    conc = [s.c_mM for s in engine.as_spec(spec).species]
    assert conc[:2] == pytest.approx([0.8, 0.2], rel=1e-13)


def test_a_protonation_loop_has_no_equilibrium():
    """A + H⁺ ⇌ HA and HA + H⁺ ⇌ A take up two H⁺ per turn: refused by name."""
    spec = MechanismSpec(
        "loop", (SpeciesSpec("A", D, 1.0), SpeciesSpec("B", D), SpeciesSpec("HA", D)),
        (ElectronTransfer("A", "B", 0.0),),
        (ChemicalStep("protonation", ("A",), ("HA",), 1e9, pKa=5.0),
         ChemicalStep("protonation", ("HA",), ("A",), 1e9, pKa=5.0)),
        pH=7.0,
    )  # fmt: skip
    with pytest.raises(ValueError, match="closed loop"):
        spec.validate()


# ---------------------------------------------------------------------- Wegscheider
def test_wegscheider_derives_a_square_e0_to_round_off():
    """Leave E⁰ of HOx/HRed empty: E⁰₂ − E⁰₁ = (ln10/F_RT)(pKa_red − pKa_ox) (Laviron 1980
    eq. 30), from the network's cycle with e⁻ and H⁺ counted."""
    net, values = from_mechanism(_square_spec(pKa_red=8.0))
    values["ET2.E0"] = None
    report = wegscheider(net, values)
    expected = 0.0 + LN10 / F_RT * (8.0 - 6.0)
    assert report.derived["ET2.E0"] == pytest.approx(expected, abs=1e-15)
    assert not report.problems and not report.underivable


def test_wegscheider_derives_a_pka_and_refuses_an_inconsistent_one():
    """The empty pKa of the square; four given values 50 mV apart are refused."""
    spec = _square_spec(pKa_red=None)
    pk = spec.cycle_pKa(1)
    assert pk == pytest.approx(6.0 + 0.2 * F_RT / LN10, abs=1e-12)
    closed = replace(spec, chemistry=(spec.chemistry[0], replace(spec.chemistry[1], pKa=pk)))
    closed.validate()
    open_ = closed.with_value("ET2.E0", 0.25)
    with pytest.raises(ValueError, match=r"does not close .*50\.00 mV"):
        open_.validate()


def test_wegscheider_derives_K_of_a_chemical_triangle():
    """A ⇌ B ⇌ C ⇌ A: K₃ = 1/(K₁K₂) (Bieniasz, 1996a, eq. 25, p. 37)."""
    net = Network(
        (Species("A", amount=1.0), Species("B"), Species("C")),
        (Reaction((("A", 1),), (("B", 1),), params=(("kf", "k1"), ("K", "K1")), label="C1"),
         Reaction((("B", 1),), (("C", 1),), params=(("kf", "k2"), ("K", "K2")), label="C2"),
         Reaction((("C", 1),), (("A", 1),), params=(("kf", "k3"), ("K", "K3")), label="C3")),
    )  # fmt: skip
    values = {"k1": 1.0, "k2": 1.0, "k3": 1.0, "K1": 4.0, "K2": 0.5, "K3": None}
    report = wegscheider(net, values)
    assert report.derived["K3"] == pytest.approx(0.5, rel=1e-14)
    values["K3"] = 0.6
    with pytest.raises(ValueError, match="does not close"):
        compile_network(net, values)


def test_two_empty_constants_of_one_cycle_are_named_underivable():
    """One cycle, two empties: the cycle matrix restricted to them has rank 1 < 2:
    neither is derived; compile names both, and the mechanism lists them missing."""
    net, values = from_mechanism(_square_spec(pKa_red=None))
    values["C1.pKa"] = None
    report = wegscheider(net, values)
    assert sorted(report.underivable) == ["C1.pKa", "C2.pKa"]
    with pytest.raises(ValueError, match=r"C1\.pKa, C2\.pKa"):
        compile_network(net, values)
    spec = _square_spec(pKa_red=None)
    both = replace(spec, chemistry=(replace(spec.chemistry[0], pKa=None), spec.chemistry[1]))
    assert {"C1.pKa", "C2.pKa"} <= set(both.missing())


def test_overlapping_cycles_derive_their_empties_when_the_rank_is_full():
    """Two squares sharing the Red ⇌ HRed edge (three couples, three protonations), with
    two empty pKa: two cycles, full column rank on the empties, both derived; the shared
    pKa then follows from either square alike."""
    names = ("Ox", "Red", "HOx", "HRed", "Ox2", "HOx2")
    E = {"ET1": 0.0, "ET2": 0.15, "ET3": 0.05}
    net = Network(
        tuple(Species(n, amount=1.0 if n == "Ox" else 0.0) for n in names),
        (Reaction((("Ox", 1),), (("Red", 1),), 1, law="bv", params=(("E0", "ET1"),), label="ET1"),
         Reaction((("HOx", 1),), (("HRed", 1),), 1, law="bv", params=(("E0", "ET2"),),
                  label="ET2"),
         Reaction((("Ox2", 1),), (("Red", 1),), 1, law="bv", params=(("E0", "ET3"),),
                  label="ET3"),
         Reaction((("Ox", 1),), (("HOx", 1),), 0, 1, params=(("kf", "k"), ("pKa", "pK1")),
                  label="C1"),
         Reaction((("Red", 1),), (("HRed", 1),), 0, 1, params=(("kf", "k"), ("pKa", "pK2")),
                  label="C2"),
         Reaction((("Ox2", 1),), (("HOx2", 1),), 0, 1, params=(("kf", "k"), ("pKa", "pK3")),
                  label="C3"),
         Reaction((("HOx2", 1),), (("HRed", 1),), 1, law="bv", params=(("E0", "ET4"),),
                  label="ET4")),
        pH=7.0,
    )  # fmt: skip
    values = {**E, "ET4": 0.12, "k": 1e9, "pK1": 5.0, "pK2": None, "pK3": None}
    report = wegscheider(net, values)
    assert report.cycles.shape[0] == 2
    pk2 = 5.0 + (E["ET2"] - E["ET1"]) * F_RT / LN10
    assert report.derived["pK2"] == pytest.approx(pk2, abs=1e-12)
    assert report.derived["pK3"] == pytest.approx(pk2 + (E["ET3"] - 0.12) * F_RT / LN10, abs=1e-12)
    compile_network(net, {**values, **report.derived})  # closes


def test_locked_keys_follow_the_cycle_rank():
    """All four constants given: each moves the cycle alone, so none is a fit key; one
    left empty absorbs any move."""
    derived = _square_spec(pKa_red=None)
    closing = replace(derived.chemistry[1], pKa=derived.cycle_pKa(1))
    full = replace(derived, chemistry=(derived.chemistry[0], closing))
    assert not {"ET1.E0", "ET2.E0", "C1.pKa", "C2.pKa"} & set(full.param_keys())
    assert {"ET1.E0", "ET2.E0", "C1.pKa", "C1.k", "C2.k"} <= set(derived.param_keys())


def test_irreversible_member_carries_no_constraint():
    """EC′ (B → A, irreversible) is no cycle with e⁻ counted (A + e⁻ ⇌ B, B → A leaves
    an electron over), so the cycle check has nothing to constrain."""
    spec = from_chemistry(Chemistry(mechanism="EC'", k_chem_s=3.0))
    net, values = from_mechanism(spec)
    assert wegscheider(net, values).cycles.size == 0
    spec.validate()


# ---------------------------------------------------------------------- compiler checks
def test_non_conservative_ec_compiles_with_a_warning():
    """`B →` (inactive product) is non-conservative by design: a warning, never a refusal;
    with a product species there is no warning."""
    comp = compile_network(*from_mechanism(_ec(product=False)))
    assert any("conservation" in w for w in comp.warnings)
    assert not compile_network(*from_mechanism(_ec())).warnings


def test_duplicates_and_a_non_stationary_bulk_are_warned():
    """A duplicated couple, and an irreversible step whose reactant is in the bulk."""
    spec = MechanismSpec(
        "w", (SpeciesSpec("A", D, 1.0), SpeciesSpec("B", D), SpeciesSpec("C", D)),
        (ElectronTransfer("A", "B", 0.0), ElectronTransfer("A", "B", 0.0)),
        (ChemicalStep("first_order", ("A",), ("C",), 1.0),),
    )  # fmt: skip
    warnings = compile_network(*from_mechanism(spec)).warnings
    assert any("ET2 duplicates ET1" in w for w in warnings)
    assert any("C1: irreversible" in w for w in warnings)


def _loop_network(steps, bulk="A1"):
    """Species A1…/A…, first-order steps (lhs, rhs, reversible) labelled r1, r2, …"""
    names = sorted({n for lhs, rhs, _ in steps for n in (lhs, rhs)})
    reactions = tuple(
        Reaction(((lhs, 1),), ((rhs, 1),),
                 params=(("kf", f"k{i}"), ("kb", f"kb{i}")) if rev else (("kf", f"k{i}"),),
                 label=f"r{i}")
        for i, (lhs, rhs, rev) in enumerate(steps, 1)
    )  # fmt: skip
    values = {k: 1.0 for rx in reactions for _, k in rx.params}
    species = tuple(Species(n, amount=1.0 if n == bulk else 0.0) for n in names)
    return Network(species, reactions), values


def test_illegal_loops_of_bieniasz_eqs_27_and_28_are_warned():
    """Bieniasz 1996a §3.1 (p. 38): A₁ → A₂ → A₃ → A₁ (eq. 27) and A₁ ⇌ A₂ → A₃ ⇌ A₁
    (eq. 28) are illegal loops: a warning naming the loop and its one-way steps, never a
    refusal."""
    eq27 = _loop_network([("A1", "A2", False), ("A2", "A3", False), ("A3", "A1", False)])
    assert illegal_loops(*eq27) == [
        "r1/r2/r3: illegal loop (Bieniasz 1996a §3.1): the one-way step(s) r1, r2, r3 all "
        "run the same way round a loop whose other steps have finite equilibrium constants, "
        "which breaks detailed balance; if a one-way step is meant as a kinetic "
        "approximation (e.g. a step between couples whose E⁰ are far apart), the warning "
        "can be ignored; allowed"
    ]
    eq28 = _loop_network([("A1", "A2", True), ("A2", "A3", False), ("A3", "A1", True)])
    warnings = compile_network(*eq28).warnings  # compiles: a warning only
    loops = [w for w in warnings if "illegal loop" in w]
    assert len(loops) == 1 and loops[0].startswith("r1/r2/r3: ")
    assert "one-way step(s) r2 all run" in loops[0]


def test_one_way_is_judged_on_the_values_compiled_with():
    """k_b = 0 makes a reversible-looking step one-way (the DISP template's notes), k_f = 0
    one-way reversed, NaN (to fill in) leaves it out: eqs. 27 and 28 written with k_b = 0
    warn through compile; A ⇌ B, B ⇌ C (k_b = 0), A → C stays legal; B ⇌ C with k_f = 0
    runs C → B, which closes A ⇌ B and A → C into an illegal loop."""
    eq28 = _loop_network([("A1", "A2", True), ("A2", "A3", True), ("A3", "A1", True)])
    net, values = eq28[0], {**eq28[1], "kb2": 0.0}
    assert illegal_loops(net) == []  # by structure alone: three reversible steps
    (loop,) = [w for w in compile_network(net, values).warnings if "illegal loop" in w]
    assert "one-way step(s) r2 all run" in loop
    eq27 = _loop_network([("A1", "A2", True), ("A2", "A3", True), ("A3", "A1", True)])
    values = {**eq27[1], "kb1": 0.0, "kb2": 0.0, "kb3": 0.0}
    (loop,) = [w for w in compile_network(eq27[0], values).warnings if "illegal loop" in w]
    assert "one-way step(s) r1, r2, r3 all run" in loop
    legal = _loop_network([("A", "B", True), ("B", "C", True), ("A", "C", False)], bulk="A")
    assert illegal_loops(legal[0], {**legal[1], "kb2": 0.0}) == []
    assert illegal_loops(legal[0], {**legal[1], "k2": 0.0}) != []  # C → B, A → C: one way
    assert illegal_loops(legal[0], {**legal[1], "kb2": math.nan}) == []  # to fill in
    assert illegal_loops(legal[0], {**legal[1], "k2": 0.0, "kb2": 0.0}) == []  # no step


def test_the_disp_template_is_judged_per_the_rule():
    """DISP (A + e⁻ ⇌ B, B ⇌ C, B + C → A + D) has no loop, with B ⇌ C reversible or made
    one-way by k_b = 0; with C reduced at the electrode too (C + e⁻ ⇌ D), the one-way
    B + C → A + D closes a loop of two couples and is warned (no E⁰ groups)."""
    spec = TEMPLATES["DISP"]()
    net, values = from_mechanism(spec)
    assert illegal_loops(net, values) == []
    kb = next(k for rx in net.reactions for p, k in rx.params if p == "kb")
    assert illegal_loops(net, {**values, kb: 0.0}) == []
    both = replace(spec, transfers=(*spec.transfers, ElectronTransfer("C", "D", math.nan)))
    (warning,) = illegal_loops(*from_mechanism(both))
    assert "illegal loop" in warning


def test_legal_loops_through_irreversible_steps_are_not_warned():
    """A ⇌ B, B → C, A → C is legal (the dependent A → C = r1 + r2 has ln K = +∞ with a +∞
    contribution: B → C and A → C run opposite ways round the loop); so are two parallel
    one-way steps A → B. EC′ (A + e⁻ ⇌ B, B → A) is no loop with e⁻ counted."""
    legal = _loop_network([("A", "B", True), ("B", "C", False), ("A", "C", False)], bulk="A")
    assert illegal_loops(*legal) == []
    assert not [w for w in compile_network(*legal).warnings if "illegal loop" in w]
    parallel = _loop_network([("A", "B", False), ("A", "B", False)], bulk="A")
    assert illegal_loops(*parallel) == []
    ec_prime = from_mechanism(from_chemistry(Chemistry(mechanism="EC'", k_chem_s=3.0)))
    assert illegal_loops(*ec_prime) == []


def test_a_loop_closed_by_a_transfer_is_judged_with_its_finite_e0():
    """A transfer is a finite member (ln K = n f E⁰; no E⁰-vs-E_rest groups): DISP written
    with both couples, A + e⁻ ⇌ B, C + e⁻ ⇌ D, B + C → A + D one-way, is warned; with the
    disproportionation reversible it is a cycle the Wegscheider check judges instead."""
    species = tuple(Species(n) for n in "ABCD")

    def disp(rev):
        """The DISP loop with the second-order step one-way or reversible."""
        kd = (("kf", "kd"), ("kb", "kdb")) if rev else (("kf", "kd"),)
        return Network(species, (
            Reaction((("A", 1),), (("B", 1),), 1, law="bv", params=(("E0", "E1"),),
                     label="ET1"),
            Reaction((("C", 1),), (("D", 1),), 1, law="bv", params=(("E0", "E2"),),
                     label="ET2"),
            Reaction((("B", 1), ("C", 1)), (("A", 1), ("D", 1)), params=kd, label="C2"),
        ))  # fmt: skip

    (warning,) = illegal_loops(disp(False))
    assert warning.startswith("ET1/ET2/C2: ") and "step(s) C2 all run" in warning
    assert illegal_loops(disp(True)) == []


# Networks read by the repository scan: 57 model files (examples with the literature cases,
# tests/fixtures), the manual's 17 valid model blocks, 6 templates. A new file raises it.
# The two Miles & Compton cases (built on digitised figures) are kept out of the public
# repository; counts below drop what they add when their folders are absent.
SWV_ABSENT = sum(
    not (Path(__file__).resolve().parents[1] / "examples/literature" / key / "case.yaml").is_file()
    for key in ("miles_compton2000_swv_ec", "miles_compton2000_swv_ece")
)
REPO_NETWORKS = 80 - SWV_ABSENT


def test_no_repository_model_starts_warning_of_an_illegal_loop():
    """Every model file (examples, literature cases, fixtures), the manual's model blocks
    and every template, with their values: no illegal loop (the warning must not fire
    on a working model). No repository network has a loop through a one-way step, so this
    is a smoke test; the count catches a file that stops being read. The ECE template with
    a second, one-way route B → E → C beside B → C has one, legal, which goes through the
    linear programme and must stay unwarned."""
    from test_manual import yaml_blocks

    from echemlab import model_file as mf

    root = Path(__file__).resolve().parents[1]
    files = sorted([*root.glob("examples/**/*.yaml"), *(root / "tests/fixtures").rglob("*.yaml")])
    texts = [(p.name, p.read_text(encoding="utf-8")) for p in files]
    blocks = [(i, t) for i, t in yaml_blocks() if "error" not in t.splitlines()[0]]
    nets = [(i, mf.read_network(t)) for i, t in texts]  # a file that does not read fails
    for ident, text in blocks:
        try:
            nets.append((ident, mf.read_network(text)))
        except ValueError:
            continue  # a manual block that is not a model
    nets = [(i, (nf.network, nf.values)) for i, nf in nets]
    nets += [(name, from_mechanism(tpl())) for name, tpl in TEMPLATES.items()]
    assert len(nets) == REPO_NETWORKS
    assert [(i, w) for i, nv in nets for w in illegal_loops(*nv)] == []
    ece = TEMPLATES["ECE"]()
    detour = replace(
        ece, species=(*ece.species, SpeciesSpec("E", math.nan)),
        chemistry=(*ece.chemistry, ChemicalStep("first_order", ("B",), ("E",), math.nan),
                   ChemicalStep("first_order", ("E",), ("C",), math.nan)),
    )  # fmt: skip
    net, values = from_mechanism(detour)
    assert nullspace(net.matrix(reservoirs=True)).any()  # the LP runs
    assert illegal_loops(net, values) == []


def test_the_conservation_test_leaves_the_electron_row_out_by_design():
    """A + e⁻ ⇌ B with B ⇌ A conserves mass in echem-lab's test (no e⁻ row: the electrode is
    an electron reservoir, as the buffer is for H⁺) and would not with the
    e⁻ row of Bieniasz 1996a's N (p. 35; eq. 31, p. 38)."""
    net = Network(
        (Species("A", amount=1.0), Species("B")),
        (Reaction((("A", 1),), (("B", 1),), 1, law="bv", params=(("E0", "E1"),), label="ET1"),
         Reaction((("B", 1),), (("A", 1),), params=(("kf", "k"), ("kb", "kb")), label="C1")),
    )  # fmt: skip
    assert _positive_conservation(net.matrix())
    with_e = net.matrix(reservoirs=True)[:-1]  # species rows plus e⁻
    assert not _positive_conservation(with_e)
    warnings = compile_network(net, {"E1": 0.0, "k": 1.0, "kb": 1.0}).warnings
    assert not [w for w in warnings if "conservation" in w]


def test_network_structure_of_the_ec_ece_and_disp_cases():
    """Volume/boundary split and N of EC, ECE and DISP: DISP B + C → A + D
    is one second-order volume reaction, no K_lin; conservation laws are L·N = 0."""
    net = Network(
        tuple(Species(n, amount=1.0 if n == "A" else 0.0) for n in "ABCD"),
        (Reaction((("A", 1),), (("B", 1),), 1, law="bv", params=(("E0", "E1"),), label="ET1"),
         Reaction((("B", 1),), (("C", 1),), params=(("kf", "k1"),), label="C1"),
         Reaction((("C", 1),), (("D", 1),), 1, law="bv", params=(("E0", "E2"),), label="ET2"),
         Reaction((("B", 1), ("C", 1)), (("A", 1), ("D", 1)), params=(("kf", "kd"),),
                  label="C2")),
    )  # fmt: skip
    comp = compile_network(net, {"E1": 0.0, "E2": 0.4, "k1": 10.0, "kd": 1e4})
    assert list(comp.volume) == [False, True, False, True]
    assert comp.K_lin is None
    assert comp.kf[1] == pytest.approx(1e4 / 1e3)  # M⁻¹ s⁻¹ → m³ mol⁻¹ s⁻¹
    L = comp.conservation
    assert np.all(L @ comp.N.astype(int) == 0) and L.shape[0] == 1
    assert comp.boundary_groups() == [("transfer", [0, 2])]
    assert net.parameter_map()["kd"] == [(3, "kf")]


@pytest.mark.parametrize("kind", ["disp", "dimer"])
def test_second_order_volume_jacobian_matches_finite_differences(kind):
    """volume_jac_values on its fixed pattern = FD of volume_source; no entry outside it."""
    if kind == "disp":
        rx = Reaction((("B", 1), ("C", 1)), (("A", 1), ("D", 1)),
                      params=(("kf", "k"), ("kb", "kb")), label="C1")  # fmt: skip
    else:
        rx = Reaction((("B", 2),), (("D", 1),), params=(("kf", "k"), ("kb", "kb")), label="C1")
    net = Network(tuple(Species(n, amount=1.0) for n in "ABCD"), (rx,))
    comp = compile_network(net, {"k": 3e3, "kb": 7.0})
    c = np.array([0.3, 0.9, 0.4, 0.2])
    J = np.zeros((4, 4))
    np.add.at(J, (comp.jac_rows, comp.jac_cols), comp.volume_jac_values(c))
    h = 1e-7
    fd = np.column_stack([(comp.volume_source(c + h * e) - comp.volume_source(c - h * e)) / (2 * h)
                          for e in np.eye(4)])  # fmt: skip
    assert J == pytest.approx(fd, rel=1e-7, abs=1e-12)
    if kind == "dimer":  # IUPAC rate of reaction: dc_B/dt = −2k c_B² (+ 2 k_b c_D)
        k = 3e3 / 1e3
        assert comp.volume_source(c)[1] == pytest.approx(-2 * (k * 0.9**2 - 7.0 * 0.2))


def test_nullspace_is_exact_and_integer():
    """Rational RREF: the square's cycle is ±(1, −1, −1, 1) over ET1, ET2, C1, C2."""
    net, _ = from_mechanism(_square_spec(pKa_red=7.0))
    basis = nullspace(net.matrix(reservoirs=True))
    assert basis.shape == (1, 4)
    assert sorted(np.abs(basis[0])) == [1, 1, 1, 1]
    assert np.all(net.matrix(reservoirs=True) @ basis[0] == 0)


# ------------------------------------------------- shared keys, extreme constants
def _ab(*pairs, species="AB"):
    """Parallel mass-action steps between the first two species, one per (kf, kb) key pair."""
    return Network(
        tuple(Species(n, amount=1.0 if i == 0 else 0.0) for i, n in enumerate(species)),
        tuple(Reaction((("A", 1),), (("B", 1),), params=(("kf", f), ("kb", b)), label=f"C{i}")
              for i, (f, b) in enumerate(pairs, 1)),
    )  # fmt: skip


def _triangle(K1="K1", K2="K2", K3="K3"):
    """A ⇌ B, B ⇌ C, A ⇌ C, each typed by K (the given key names)."""
    return Network(
        (Species("A", amount=1.0), Species("B"), Species("C")),
        (Reaction((("A", 1),), (("B", 1),), params=(("kf", "k"), ("K", K1)), label="C1"),
         Reaction((("B", 1),), (("C", 1),), params=(("kf", "k"), ("K", K2)), label="C2"),
         Reaction((("A", 1),), (("C", 1),), params=(("kf", "k"), ("K", K3)), label="C3")),
    )  # fmt: skip


def test_shared_empty_key_is_one_unknown_a_cycle_can_fix():
    """A ⇌ B and B ⇌ C share the empty key K, A ⇌ C has K = 4: the one
    unknown is fixed, K² = 4 (it was named underivable, as two independent unknowns)."""
    report = wegscheider(_triangle("K", "K", "K3"), {"k": 1.0, "K": None, "K3": 4.0})
    assert report.underivable == []
    assert report.derived["K"] == pytest.approx(2.0, rel=1e-14)


@pytest.mark.parametrize("E_b", [0.0, 1.0])
def test_shared_empty_e0_fixed_twice_must_agree(E_b):
    """Two separate duplicate couples share one empty E⁰ key; one cycle
    fixes it at 0 V, the other at E_b. Equal: derived; 0 V vs 1 V: refused (the second
    derivation silently overwrote the first)."""
    sp = tuple(Species(n, amount=1.0) for n in ("O1", "R1", "O2", "R2"))
    rx = tuple(
        Reaction(((o, 1),), ((r, 1),), 1, law="bv", params=(("E0", key),), label=lab)
        for o, r, key, lab in (("O1", "R1", "E", "ET1"), ("O1", "R1", "Ea", "ET2"),
                               ("O2", "R2", "E", "ET3"), ("O2", "R2", "Eb", "ET4"))
    )  # fmt: skip
    values = {"E": None, "Ea": 0.0, "Eb": E_b}
    if E_b == 0.0:
        assert wegscheider(Network(sp, rx), values).derived["E"] == pytest.approx(0.0, abs=1e-15)
        compile_network(Network(sp, rx), values)
    else:
        with pytest.raises(ValueError, match="does not close"):
            compile_network(Network(sp, rx), values)


def test_huge_rate_constants_are_judged_in_logs():
    """kf/kb must not overflow to inf (two parallel A ⇌ B steps whose ln K differ by 115
    would be accepted with a NaN residual), nor (1e-200, 1e200) underflow to a math domain
    error although both steps agree."""
    with pytest.raises(ValueError, match="does not close"):
        compile_network(_ab(("f1", "b1"), ("f2", "b2")),
                        {"f1": 1e200, "b1": 1e-200, "f2": 1e250, "b2": 1e-200})  # fmt: skip
    tiny = {"f1": 1e-200, "b1": 1e200, "f2": 1e-200, "b2": 1e200}
    compile_network(_ab(("f1", "b1"), ("f2", "b2")), tiny)
    derived = wegscheider(_ab(("f1", "b1"), ("f2", "b2")), {**tiny, "b2": None}).derived
    assert derived["b2"] == pytest.approx(1e200, rel=1e-12)


def test_an_infinite_constant_is_refused_not_skipped():
    """An infinite rate constant gives an infinite ln K: the cycle cannot be judged and is
    refused, never skipped as a value still to fill in."""
    with pytest.raises(ValueError, match="infinite"):
        compile_network(_ab(("f1", "b1"), ("f2", "b2")),
                        {"f1": math.inf, "b1": 1.0, "f2": 1.0, "b2": 1.0})  # fmt: skip


def test_an_accepted_cycle_gives_a_converged_bulk():
    """K = 1, 1, e^1e-6 closes within the 1 µV tolerance (0.026 µV), so the
    bulk must converge too: the constants are projected onto a consistent set first."""
    comp = compile_network(_triangle(), {"k": 1.0, "K1": 1.0, "K2": 1.0, "K3": math.exp(1e-6)})
    c = comp.equilibrium_bulk(np.array([1.0, 0.0, 0.0]))
    assert c.sum() == pytest.approx(1.0, rel=1e-13)
    assert c == pytest.approx([1 / 3] * 3, rel=1e-6)


def test_an_acyclic_empty_constant_is_refused():
    """An isolated A ⇌ B with an empty K (or kb) is in no cycle, so nothing fixes it:
    refused (not compiled to a NaN bulk, nor an empty kb to a silent kb = 0)."""
    net = _triangle()
    iso = Network(net.species[:2], net.reactions[:1])
    with pytest.raises(ValueError, match=r"not fixed by any thermodynamic cycle.*K1"):
        compile_network(iso, {"k": 1.0, "K1": None})
    with pytest.raises(ValueError, match=r"not fixed by any thermodynamic cycle.*b1"):
        compile_network(_ab(("f1", "b1")), {"f1": 1.0, "b1": None})
    loose = compile_network(_ab(("f1", "b1")), {"f1": 1.0, "b1": None}, check_cycles=False)
    assert math.isnan(loose.kb[0])  # to fill in, never a frozen reverse direction


def test_a_small_conserved_total_is_kept():
    """A + B ⇌ C with B = 1e-13 mM: B + C is conserved at 1e-13, not
    zeroed by a cutoff relative to every total."""
    net = Network(
        (Species("A", amount=1.0), Species("B"), Species("C")),
        (Reaction((("A", 1), ("B", 1)), (("C", 1),), params=(("kf", "k"), ("K", "K")),
                  label="C1"),),
    )  # fmt: skip
    comp = compile_network(net, {"k": 1.0, "K": 1.0})
    c = comp.equilibrium_bulk(np.array([1.0, 1e-13, 0.0]))
    assert c[1] + c[2] == pytest.approx(1e-13, rel=1e-12, abs=0)
    assert c[0] + c[2] == pytest.approx(1.0, rel=1e-13)
    assert np.all(c > 0)
    assert c[2] / (c[0] * c[1]) == pytest.approx(1e-3, rel=1e-9, abs=0)  # K = 1 M⁻¹ = 1e-3 m³/mol


def test_a_derived_constant_out_of_range_is_refused():
    """A derived k_b or K that underflows to 0 is refused, never a frozen
    reverse step (k_b = 0) or a ZeroDivisionError (K = 0)."""
    with pytest.raises(ValueError, match="out of floating-point range"):
        compile_network(_ab(("f1", "b1"), ("f2", "b2")),
                        {"f1": 1e200, "b1": 1e-200, "f2": 1e-200, "b2": None})  # fmt: skip
    net = Network(
        (Species("A", amount=1.0), Species("B")),
        (Reaction((("A", 1),), (("B", 1),), params=(("kf", "f"), ("kb", "b")), label="C1"),
         Reaction((("A", 1),), (("B", 1),), params=(("kf", "f"), ("K", "K")), label="C2")),
    )  # fmt: skip
    with pytest.raises(ValueError, match="out of floating-point range"):
        compile_network(net, {"f": 1e-200, "b": 1e200, "K": None})


def test_an_empty_kf_shared_with_a_kb_is_derived():
    """(k_f, k_b) = (4, x) and (x, 1) in parallel: 4/x = x, so x = 2 (it was
    'derived' as NaN, the k_f occurrence ignored)."""
    report = wegscheider(_ab(("a", "x"), ("x", "b")), {"a": 4.0, "b": 1.0, "x": None})
    assert report.derived["x"] == pytest.approx(2.0, rel=1e-14)
    assert report.problems == [] and report.underivable == []


def test_a_shared_kf_that_cancels_is_not_locked():
    """Parallel A ⇌ B sharing k_f: moving it cancels around the cycle, so it
    stays fittable; the two k_b are locked."""
    report = wegscheider(_ab(("f", "b1"), ("f", "b2")), {"f": 1.0, "b1": 1.0, "b2": 1.0})
    assert report.locked == {"b1", "b2"}


def test_forced_zeros_are_scale_free():
    """Conservation Σ 2^j S_j (from 2 S_j ⇌ S_j+1) with S_0 only: S_30 can reach
    2^-30, so nothing is forced to zero (a unit box on d hid it)."""
    from echemlab.network import _forced_zeros

    L = np.array([[2.0**j for j in range(31)]])
    assert not _forced_zeros(L, np.eye(31)[0]).any()


# ------------------------------------------------- resolved copies, protonation loops
def _one_sided_square():
    """The square with the H⁺ on its first couple only: H⁺ do not balance around the loop,
    so it is no cycle and its four given constants need not close (495.80 mV apart)."""
    spec = _square_spec(pKa_red=8.0)
    return replace(spec, transfers=(replace(spec.transfers[0], protons=1), spec.transfers[1]))


def test_a_resolved_mechanism_resolves_again_unchanged():
    """Resolution turns the H⁺ into a reservoir, so a resolved copy
    re-judged on its own network showed a cycle that does not close: at_pH() twice, or
    engine.resolve() of a resolved copy, refused a valid mechanism. Cycles are judged on
    the original network."""
    spec = _one_sided_square()
    spec.validate()
    res = spec.at_pH()
    assert res.at_pH() == res
    res.validate()
    assert engine.resolve(res) == res
    assert res.at_pH(5.0) == spec.at_pH(5.0)  # another pH: resolved from the original
    assert engine.resolve(res, pH=5.0) == spec.at_pH(5.0)


def _diamond(pKa_cd=5.0):
    """A + H⁺ ⇌ B, A + H⁺ ⇌ C, B + H⁺ ⇌ D, C + H⁺ ⇌ D: two H⁺ either way round."""
    steps = (("A", "B", 5.0), ("A", "C", 5.0), ("B", "D", 5.0), ("C", "D", pKa_cd))
    return MechanismSpec(
        "diamond", tuple(SpeciesSpec(n, D, 1.0 if n == "A" else 0.0) for n in "ABCDR"),
        (ElectronTransfer("A", "R", 0.0),),
        tuple(ChemicalStep("protonation", (a,), (b,), 1e9, pKa=p) for a, b, p in steps),
        pH=7.0,
    )  # fmt: skip


def test_a_balanced_protonation_diamond_is_a_cycle():
    """A protonation loop whose H⁺ balance
    (two either way) is a thermodynamic cycle, pKa_AB + pKa_BD = pKa_AC + pKa_CD (an
    earlier rule refused every protonation loop as "closed loop"). Closed: accepted; open: refused;
    one pKa empty: derived. Only loops that take up H⁺ at every turn stay refused."""
    _diamond().validate()
    with pytest.raises(ValueError, match="does not close"):
        _diamond(6.0).validate()
    assert _diamond(None).cycle_pKa(3) == pytest.approx(5.0, abs=1e-12)
    _diamond(None).validate()


def _two_squares(pK3):
    """Two squares sharing the Red ⇌ HRed edge, whose pKa (C2) is empty: both fix it."""
    names = ("Ox", "Red", "HOx", "HRed", "Ox2", "HOx2")
    return MechanismSpec(
        "two squares", tuple(SpeciesSpec(n, D, 1.0 if n == "Ox" else 0.0) for n in names),
        (ElectronTransfer("Ox", "Red", 0.0), ElectronTransfer("HOx", "HRed", 0.15),
         ElectronTransfer("Ox2", "Red", 0.05), ElectronTransfer("HOx2", "HRed", 0.12)),
        (ChemicalStep("protonation", ("Ox",), ("HOx",), 1e9, pKa=5.0),
         ChemicalStep("protonation", ("Red",), ("HRed",), 1e9),
         ChemicalStep("protonation", ("Ox2",), ("HOx2",), 1e9, pKa=pK3)),
        pH=7.0,
    )  # fmt: skip


def test_overlapping_squares_sharing_one_empty_pka():
    """Both squares fix the one empty pKa. Agreeing: derived (Laviron
    1980 eq. 30 on either square); disagreeing by 0.5 pKa: refused, never derived from one
    square with the other ignored."""
    pk2 = 5.0 + 0.15 * F_RT / LN10  # square 1
    pk3 = pk2 - (0.12 - 0.05) * F_RT / LN10  # square 2 then fixes the same pk2
    spec = _two_squares(pk3)
    assert spec.cycle_pKa(1) == pytest.approx(pk2, abs=1e-12)
    spec.validate()
    with pytest.raises(ValueError, match="does not close"):
        _two_squares(pk3 + 0.5).validate()


def _mixed_n(E3):
    """A + 2e⁻ ⇌ C beside A + e⁻ ⇌ B, B + e⁻ ⇌ C: 2E⁰₁ = E⁰₂ + E⁰₃."""
    return MechanismSpec(
        "mixed n", tuple(SpeciesSpec(n, D, 1.0 if n == "A" else 0.0) for n in "ABC"),
        (ElectronTransfer("A", "C", 0.1, n=2), ElectronTransfer("A", "B", 0.3),
         ElectronTransfer("B", "C", E3)),
    )  # fmt: skip


def test_a_balanced_cycle_of_mixed_n():
    """e⁻ weighted by n, 2·0.1 = 0.3 + (−0.1) V. Closed: accepted;
    10 mV off: refused; empty: derived to round-off."""
    _mixed_n(-0.1).validate()
    with pytest.raises(ValueError, match="does not close"):
        _mixed_n(-0.09).validate()
    net, values = from_mechanism(_mixed_n(None))
    assert wegscheider(net, values).derived["ET3.E0"] == pytest.approx(-0.1, abs=1e-15)


@pytest.mark.parametrize("both", [True, False])
def test_square_h_balance_through_validate(both):
    """H⁺ on both couples balance around the loop: a cycle, which
    derives the empty pKa (as with no H⁺ at all) and refuses four values that do not close.
    H⁺ on one couple only: no cycle, so nothing derives it and any four values pass."""
    spec = _square_spec(pKa_red=None)
    m = (1, 1) if both else (1, 0)
    sq = replace(spec, transfers=tuple(replace(t, protons=p) for t, p in zip(spec.transfers, m)))
    if both:
        assert sq.cycle_pKa(1) == pytest.approx(spec.cycle_pKa(1), abs=1e-12)
        sq.validate()
    else:
        with pytest.raises(ValueError, match=r"fill in: C2\.pKa"):
            sq.validate()
    given = replace(sq, chemistry=(sq.chemistry[0], replace(sq.chemistry[1], pKa=8.0)))
    if both:
        with pytest.raises(ValueError, match="does not close"):
            given.validate()
    else:
        given.validate()


def test_edits_of_a_resolved_copy_are_judged_on_its_original():
    """with_value (the fit) and a pH or concentration series dropped the mark,
    so a resolved copy with a new D, or moved to another pH, was refused again. An edit that
    leaves the cycles alone is accepted; one that opens a cycle of the original is refused
    (the original carries the pKa its cycle derived, as the resolved rates do)."""
    from echemlab import series

    spec = _one_sided_square()
    res = spec.at_pH()
    assert res.at_pH() is res
    res.with_value("D.all", 2e-5).validate()
    assert res.with_value("D.all", 2e-5).at_pH(5.0) == spec.with_value("D.all", 2e-5).at_pH(5.0)
    res.with_value("ET2.E0", 0.3).validate()  # no cycle: any E⁰
    moved, _ = series.apply(res, Waveform(), "pH", 5.0)
    assert engine.resolve(moved) == spec.at_pH(5.0)
    series.apply(res, Waveform(), "c.Ox", 2.0)[0].validate()
    square = _square_spec(pKa_red=None).at_pH()  # H⁺ balanced: a cycle
    square.with_value("D.all", 2e-5).validate()
    square.with_value("C1.k", 2 * square.get("C1.k")).with_value(
        "C1.kb", 2 * square.get("C1.kb")
    ).validate()
    for key, value in (
        ("ET2.E0", square.get("ET2.E0") + 0.01),
        ("C2.kb", 2 * square.get("C2.kb")),
        ("C1.k", 2 * square.get("C1.k")),
    ):
        with pytest.raises(ValueError, match="does not close"):
            square.with_value(key, value).validate()
    assert not {"ET1.E0", "ET2.E0"} & set(square.param_keys())


def test_bulk_edit_of_a_resolved_copy_keeps_its_totals():
    """with_bulk set one species in the original's typed bulk, so O = 0 on
    a resolved O ⇌ HO left the original with no bulk at all (engine.resolve refused it) and
    any edit changed the conserved total. The original takes the edited copy's bulk."""
    spec = MechanismSpec(
        "acid", (SpeciesSpec("O", 1e-5, 1.0), SpeciesSpec("R", 1e-5, 0.0),
                 SpeciesSpec("HO", 1e-5, 0.0)),
        (ElectronTransfer("O", "R", 0.0),),
        (ChemicalStep("protonation", ("O",), ("HO",), 1e9, pKa=6.0),),
        pH=7.0,
    )  # fmt: skip
    res = spec.at_pH()
    c_ho = res.species[2].c_mM
    assert c_ho > 0.05
    emptied = res.with_bulk("O", 0.0)
    emptied.validate()
    again = engine.resolve(emptied)
    assert sum(s.c_mM for s in again.species) == pytest.approx(c_ho, rel=1e-12)
    same = res.with_bulk("O", res.species[0].c_mM)
    assert engine.resolve(same) == res


def test_zero_gated_rate_keeps_the_original():
    """A gated step's rate was mapped back by the ratio of the typed to the
    resolved rate, so a zero rate had no image and the edit lost the original (the one-sided
    square, no cycle, then refused for 495.80 mV). The gate fraction maps it back."""
    spec = _one_sided_square()
    gated = ChemicalStep("first_order", ("Red",), (), 0.0, pKa=7.5, active_form="base")
    spec = replace(spec, chemistry=spec.chemistry + (gated,))
    spec.validate()
    res = spec.at_pH()
    for value in (0.0, 1.0):
        edited = res.with_value("C3.k", value)
        edited.validate()
        assert edited.unresolved.chemistry[2].k == pytest.approx(
            value * (1 + 10.0 ** (7.5 - 7.0)), rel=1e-12
        )
        assert engine.resolve(edited) == edited


def test_extreme_acid_gate_keeps_the_original():
    """The acid fraction was 1 - f_base, which cancels to 0.0 at
    pH - pKa = 20, so an edited rate divided by zero and lost the original; a later pH
    change then left the typed rate ungated. The fraction is now computed directly."""
    spec = MechanismSpec(
        "acid gate", (SpeciesSpec("O", 1e-5, 1.0), SpeciesSpec("R", 1e-5, 0.0)),
        (ElectronTransfer("O", "R", 0.0),),
        (ChemicalStep("first_order", ("R",), (), 0.0, pKa=0.0, active_form="acid"),),
        pH=20.0,
    )  # fmt: skip
    spec.validate()
    res = spec.at_pH()
    edited = res.with_value("C1.k", 1.0)
    edited.validate()
    original = edited.unresolved
    assert original is not None and original.chemistry[0].pKa == 0.0
    assert original.chemistry[0].k == pytest.approx(1 + 1e20, rel=1e-12)
    assert engine.resolve(edited) == edited
    moved = edited.at_pH(10.0)  # the gate applied again: f_acid = 1 / (1 + 10^10)
    assert moved.chemistry[0].k == pytest.approx((1 + 1e20) / (1 + 1e10), rel=1e-12)
