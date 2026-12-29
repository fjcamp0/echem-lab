---
type: reference
key: britz2005
title: "Digital Simulation in Electrochemistry, 3rd ed."
authors: ["D. Britz"]
container: "Lecture Notes in Physics 666, Springer, Berlin Heidelberg"
year: 2005
doi: "10.1007/b97996"
doi_note: "the DOI is that of the whole book (Crossref); ISBN 3-540-23979-0 (978-3-540-23979-6)"
tags: [digital-simulation, boundary-conditions, uncompensated-resistance, adsorption, textbook]
used_in: [echemlab/mixed.py, echemlab/solution.py]
validated_by: [tests/test_cpe_ru.py::test_alpha_near_one_is_the_rc_circuit, tests/test_kirchhoff_row.py::test_f4_cdl_zero_matches_the_state_space_reference, tests/test_kirchhoff_row.py::test_f5_small_cdl_is_a_true_ode]
---

# Britz 2005

A textbook on the digital simulation of electrochemical experiments: finite-difference
approximations, explicit and implicit time stepping, unequal grids, boundary conditions with coupled
reactions, adsorption, uncompensated resistance and double-layer capacitance, two-dimensional
systems and convection. It is one entry for the whole book. echem-lab uses a few chapters as the
reference for a pattern or a balance, not as a source of numbers.

## What echem-lab takes from it

By chapter, only what public code or the manual uses. Equations are cited by their chapter
numbering; no page locators are given.

- Chapter 10 (adsorption): the coverage of an adsorbed species is treated as an extra state at the
  electrode boundary, either through an isotherm (algebraic) or through rate equations (ODE). The
  book's chapter has no electron transfer of the adsorbed species.
- Chapter 11 (uncompensated resistance and capacitance), eqs. 11.4 to 11.6: the balance of the
  double-layer charging current and the faradaic current across the uncompensated resistance, which
  fixes the potential actually at the interface. The book writes it for linear-sweep voltammetry
  and solves it with a Newton iteration at each time step.
- Chapter 6 (boundary conditions): cited with chapters 10 and 11 in the reference text of
  models that couple a surface layer to the solution. No equation of it is used in public code.

## Where in echem-lab

- `echemlab/mixed.py`: the coupling of a layer to the solution at x = 0 follows the boundary-state
  pattern of chapter 10, with finite-rate exchange steps in place of an isotherm; the
  `britz2005` entry of the model's citations lists chapters 6, 10 and 11. The same module says that
  its R_u treatment (the drop as an ODE state solved with everything else) is what chapter 11 does
  with a per-step Newton iteration.
- `docs/manual/11_methods_references.md`: the "R_u and C_dl (Kirchhoff row)" row cites eqs. 11.4 to
  11.6 for the balance that `solution.simulate` implements as one row on the effective potential
  (`solution.kirchhoff_root`, `KIRCHHOFF_ROW`).

## How it is checked

No test reproduces a number printed in the book.

- `tests/test_kirchhoff_row.py::test_f4_cdl_zero_matches_the_state_space_reference` and
  `tests/test_kirchhoff_row.py::test_f5_small_cdl_is_a_true_ode`: the Kirchhoff row against an
  independent state-space reference, for C_dl = 0 and for small C_dl. These check the balance of
  chapter 11, not the book's results.
- `tests/test_cpe_ru.py::test_alpha_near_one_is_the_rc_circuit`: with the constant-phase exponent
  near 1 the series resistor and capacitor give the RC charging current. The closed form is the
  ideal series-RC circuit; chapter 11 reports the same time constant for the capacitive current.

## Notes

- Britz's current is positive for reduction; echem-lab's is positive for oxidation.
- Eq. 11.12 and the fifth row of eq. 11.18, as printed, omit a factor γc in each ρ/δT term.
  echem-lab's formulation does not use them, but anyone comparing against the book has to rederive
  them.
- The book has no surface-confined redox couple, no film, no Laviron or Marcus kinetics: kinetics is
  Butler–Volmer throughout. It is not a source for those parts of echem-lab.
- The software and web addresses of its last chapters date from 2004.
