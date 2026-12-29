---
type: reference
key: rudolph1991
title: "A fast implicit finite difference algorithm for the digital simulation of electrochemical processes"
authors: ["M. Rudolph"]
container: "Journal of Electroanalytical Chemistry and Interfacial Electrochemistry"
volume: "314"
year: 1991
pages: "13–22"
doi: "10.1016/0022-0728(91)85425-O"
tags: [digital-simulation, homogeneous-kinetics, ce-mechanism, fast-equilibrium, lumping]
used_in: [echemlab/lumping.py, echemlab/engine.py]
validated_by: [tests/test_lumping.py::test_rudolph_1991_table_2_stays_kinetic_however_fast, tests/test_lumping.py::test_lambda_is_rudolphs_group_and_the_time_scale_follows_the_technique, tests/test_equilibrium_rows.py::test_a_step_not_marked_fast_stays_kinetic_on_the_algebraic_path]
---

# Rudolph 1991

A digital-simulation paper for cyclic voltammetry at a planar electrode. It combines an
exponentially expanding space grid with a fully implicit (backward Euler) time step, so the
homogeneous rate constants can be as large as wanted without a stability limit. It works out four
mechanisms (a quasi-reversible E, a catalytic EC′, a CE with a preceding first-order equilibrium,
and an EC₂ dimerisation) and checks each against known peak currents, three of them in tables. Every
fast chemical step stays in its kinetic form: the paper never replaces a fast equilibrium by an
algebraic relation.

## What echem-lab takes from it

- Table 2 (p. 21): the CE mechanism with the group K_c·√(k_c/a) held at 0.1, where K_c = k_f/k_b,
  k_c = k_f + k_b and a = Fv/RT. The rate k_c/a runs from 25 to 2.5×10⁹ while the dimensionless
  peak current stays at 0.0788 (the paper prints 0.07880 to 0.07883 against a reference of 0.079).
  That is about 18 % of the reversible peak, 0.446 (p. 20). So a fast preceding step does not
  become an equilibrium merely because its rate constant is large: the equilibrium constant and
  the rate enter together.
- p. 20, mechanism 1: the reversible peak height, 0.4463 in the paper's units, taken from
  Nicholson and Shain 1964 (its ref. 6); the 18 % above is measured against it.

## Where in echem-lab

- `echemlab/lumping.py` (`lumping_numbers`, `screen`, `check`): for each step marked fast, the
  group Λ = K_s·√((k_f + k_b)·τ), with τ the time scale of the experiment. A step whose Λ is below
  `LUMP_MIN` is outside the regime where the equilibrium reduction is trusted; `screen` warns and
  `check` refuses. The group is echem-lab's generalisation of the one the table holds fixed; the
  threshold `LUMP_MIN` = 50 is also echem-lab's, not a value from the paper: it keeps the
  Nicholson–Shain deficit of a CE peak, about 0.47/Λ, below 1 %.
- `echemlab/engine.py` (`run`, `_note_rows`): records the same screen in the run's metadata for a
  lumped run and for a run that holds the fast steps as algebraic equilibrium rows.

## How it is checked

- `tests/test_lumping.py::test_rudolph_1991_table_2_stays_kinetic_however_fast`: two rows of
  Table 2 (K = 0.02 with k_c/a = 25, and K = 0.002 with k_c/a = 2.5×10³), run as kinetic steps with
  the potential referred to the apparent E⁰′. The peak current is 0.0788 within 5×10⁻⁴.
- `tests/test_lumping.py::test_lambda_is_rudolphs_group_and_the_time_scale_follows_the_technique`:
  Λ equals the table's 0.1 for that pair, and the screen warns and refuses it.
- `tests/test_equilibrium_rows.py::test_a_step_not_marked_fast_stays_kinetic_on_the_algebraic_path`:
  the same table-2 row, not marked fast, gives the same current to the bit on the algebraic path.

## Notes

- Table 2 does not say which E⁰ the 0.2 V starting potential is referred to. The printed values
  are reproduced only with the potential axis referred to the apparent potential
  E⁰′ = E⁰ + (RT/F)·ln[K_c/(1 + K_c)]; the tests do that. It is a reading of the table, not a
  statement of the paper.
- The 0.47/Λ deficit of a CE peak below its lumped value, which the lumping warning quotes, is
  the Nicholson–Shain working-curve slope. It is not a result of this paper.
- Eq. 16 (p. 15) prints k_hh where k_hb is meant. Not used.
- The paper treats only equal diffusion coefficients for all species. It gives no thin-reaction-
  layer approximation and no criterion for lumping; those are not taken from it.
