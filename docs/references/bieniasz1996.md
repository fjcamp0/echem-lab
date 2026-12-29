---
type: reference
key: bieniasz1996
title: "Automatic derivation of the governing equations that describe a transient electrochemical experiment, given a reaction mechanism of arbitrary complexity. Part 1. Problem parameters and initial conditions"
authors: ["L. K. Bieniasz"]
container: "Journal of Electroanalytical Chemistry"
volume: "406"
year: 1996
pages: "33–43"
doi: "10.1016/0022-0728(95)04448-5"
tags: [reaction-network, stoichiometric-matrix, wegscheider, thermodynamic-cycles, equilibrium-initial-conditions, mechanism-compiler]
used_in: [echemlab/network.py]
validated_by: [tests/test_network.py::test_wegscheider_derives_K_of_a_chemical_triangle, tests/test_network.py::test_equilibrated_bulk_of_a_reversible_step_is_the_closed_form, tests/test_network.py::test_illegal_loops_of_bieniasz_eqs_27_and_28_are_warned, tests/test_network.py::test_legal_loops_through_irreversible_steps_are_not_warned, tests/test_network.py::test_non_conservative_ec_compiles_with_a_warning]
related: ["L. K. Bieniasz, A reaction compiler for electrochemical kinetics, Computers & Chemistry 20 (1996) 403–418, doi:10.1016/0097-8485(96)00003-4 (the 1996c of the code comments: reaction classes, p. 408 with Table 1, p. 407)"]
---

# Bieniasz 1996 (Part 1, with the reaction compiler 1996c)

A procedure, meant to be programmed, that gives a simulator self-consistent constants and
equilibrium initial conditions for a mechanism of any complexity, all on the
stoichiometric matrix N (electron included). It also tests a mechanism for illegal loops
and stoichiometric inconsistency. The companion compiler paper (1996c) classifies
reactions from their species and reports the same checks as errors.

## What echem-lab takes from it

- Assumption 2 (p. 34), with 1996c p. 408 and Table 1 (p. 407): reactions are classed from
  the species they involve, electrochemical, heterogeneous or homogeneous. echem-lab merges
  the first two into boundary reactions and calls the third a volume reaction.
- Eq. 3 (p. 35) and eq. 25 (p. 37): the constant of a dependent reaction is the product of
  the constants of the independent ones, K_r = Π K_i^{ω_i}. Taking logarithms gives the
  Wegscheider condition Σ ω_r ln K_r = 0 on every thermodynamic cycle.
- Eq. 21 (p. 37) and eq. 24 (p. 37): K = Π[A_s]^{ν_sr} for a chemical step, and the constant
  of an electron transfer, K = exp[−(ν_er F/RT)(E⁰_r − const.)], with the constant set to zero.
- §3.1 and eqs. 27–28 (p. 38): a loop through irreversible steps is illegal when the infinite
  contributions to the dependent reaction's ln K do not agree in sign. The paper's examples
  are A₁ → A₂ → A₃ → A₁ (eq. 27) and A₁ ⇌ A₂ → A₃ ⇌ A₁ (eq. 28).
- Eqs. 31–32 (p. 38): a network must have a conservation law with all masses positive, tested
  by a linear programme (Phase I of the simplex method, pp. 38–39). 1996c lists the check on
  p. 411.
- Eq. 38 (p. 40): the equilibrium relations of the reactions initially at equilibrium, written
  as N_initᵀ ζ = κ, with ζ = ln c and κ = ln K.

## Where in echem-lab

- `echemlab/network.py` (`Network.is_volume`): the volume and boundary split.
- `echemlab/network.py` (`cycles`, `wegscheider`, `ln_K`): the right null space of N with the
  electron and H⁺ rows counted, Σ ω_r ln K_r = 0 on each cycle (eq. 25), the derivation of an
  empty constant a cycle fixes, and the electron-transfer constant of eq. 24.
- `echemlab/network.py` (`illegal_loops`): the sign-counting test of §3.1, as a compile-time
  warning. The paper's E⁰-versus-rest-potential groups for electrochemical members are not
  applied: a transfer always counts as a member with a finite constant.
- `echemlab/network.py` (`_positive_conservation`): eqs. 31–32 as a linear programme (SciPy
  `linprog`).
- `echemlab/network.py` (`equilibrium_bulk`, `_newton`): the equilibrated bulk, whose
  equilibrium rows are eq. 38 restricted to volume reactions.
- Manual: `docs/manual/03_simulate.md` and `docs/manual/09_troubleshooting.md` (the loop
  warning), `docs/manual/11_methods_references.md` (rows "Network and compilation",
  "Thermodynamic cycles", "Start at equilibrium").

## How it is checked

- `tests/test_network.py::test_wegscheider_derives_K_of_a_chemical_triangle`: eq. 25 on a
  chemical triangle, the missing constant derived from the other two, and a given constant
  that does not close the cycle refused.
  `::test_wegscheider_derives_a_square_e0_to_round_off`: the same condition, with the electron
  and H⁺ counted, derives a missing E⁰ of a square scheme from the two pKa values.
- `tests/test_network.py::test_equilibrated_bulk_of_a_reversible_step_is_the_closed_form` and
  `::test_equilibrated_bulk_of_a_second_order_step_and_its_zero_group`: the equilibrated bulk
  against closed forms.
- `tests/test_network.py::test_illegal_loops_of_bieniasz_eqs_27_and_28_are_warned`: the
  paper's two examples are warned, with the exact message.
  `::test_legal_loops_through_irreversible_steps_are_not_warned`: a legal loop is not.
- `tests/test_network.py::test_non_conservative_ec_compiles_with_a_warning`: eqs. 31–32.
  `::test_the_conservation_test_leaves_the_electron_row_out_by_design` pins the choice below.
- `tests/test_network_warnings.py::test_the_builder_shows_an_illegal_loop_and_does_not_block`:
  the warning reaches the builder.

## Notes

- Warnings, not errors: the paper and 1996c treat a non-conservative network and an illegal
  loop as errors. echem-lab compiles both with a warning, because an inactive product
  (`B →`) is non-conservative by design.
- The conservation test leaves out the electron and H⁺ rows, because the electrode and the
  buffer are reservoirs. The paper's N includes the electron (p. 35), so its test is
  stricter: A + e⁻ ⇌ B together with B ⇌ A fails it and passes here.
- The paper closes eq. 38 with freely chosen concentrations for the free species (eqs.
  39–41, Gauss–Jordan elimination). echem-lab keeps each conserved total of the typed bulk
  and solves a damped Newton in ln c; that choice, and the 1 µV-per-electron tolerance on
  cycles, are echem-lab's own.
- The paper sets eq. 25 aside when formal potentials differ widely (p. 37); echem-lab applies
  it to every reversible cycle.
- "1996a" and "1996c" are echem-lab's labels for this paper and the compiler paper. The
  compiler paper's own reference list uses "Bieniasz (1996c)" for another paper
  (J. Electroanal. Chem. 404 (1996) 195).
