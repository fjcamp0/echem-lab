---
type: reference
key: compton2014
title: "Understanding Voltammetry: Simulation of Electrode Processes"
authors: ["R. G. Compton", "E. Laborda", "K. R. Ward"]
container: "Imperial College Press, London (1st ed.)"
year: 2014
pages: "33, 73–80, 85, 88, 90–94, 107, 111–112, 133–135"
doi_note: "none (book); ISBN 978-1-78326-323-3 (hardcover). The 2nd edition (2020) is a different book and is not used"
tags: [simulation, expanding-grid, adaptive-grid, cottrell, closed-form-reference, radial-diffusion]
used_in: [echemlab/solution.py, echemlab/grid.py, echemlab/integral_equation.py]
validated_by: [tests/test_core_weights.py::test_a1_cottrell_at_the_default, tests/test_core_weights.py::test_a7_quasi_reversible_step, tests/test_staircase_technique.py::test_g4_solution_staircase_is_compton_eq_4_15, tests/test_oracle_ie.py::test_sphere_step_closed_form_tends_to_eq_4_71, tests/test_core_radial.py::test_b1_cottrell_at_a_sphere]
---

# Compton, Laborda and Ward 2014

A textbook on writing voltammetry simulations: the dimensionless model (ch. 2), finite
differences with backward-implicit steps and the Thomas algorithm (ch. 3), unequal grids,
kinetics and other one-dimensional geometries (ch. 4), first- and second-order chemistry
(chs. 5–6), and further topics with C++ listings. echem-lab does not use its discretisation.
It takes the domain and grid conventions and a set of closed forms to test against.

## What echem-lab takes from it

- Eq. 2.20 (p. 33), with the d_max form on p. 88: the simulated domain extends to
  6√(D_max·t_max) from the electrode. The same rule applies radially (p. 91: 1 ≤ R ≤
  1 + 6√T_max).
- Eq. 4.1 (p. 73): an exponentially expanding grid, spacings h_i = h ω^i. The book's example
  uses ω = 1.1; it leaves h and ω to a convergence study (p. 76).
- Eq. 4.8 (p. 76) with §6.2 (pp. 133–135): a dense patch from the electrode out to a distance
  X_s, then an expanding grid, with X_s set from a preliminary look at the profiles.
- Eq. 4.62 (p. 91): the radial diffusion equation with ξ = 1 for a cylinder and 2 for a sphere.
- Closed forms used as test references: Cottrell, eq. 4.12 and the profile eq. 4.13 (p. 79);
  the staircase CV, eqs. 4.15 and 4.19 (p. 80); the quasi-reversible step, eqs. 4.36–4.37
  (p. 85); the sphere at any reversibility, eqs. 4.69–4.70 (p. 92) and its diffusion limit,
  eq. 4.71 (p. 94); the catalytic plateau and its transient, eqs. 5.36–5.38 (pp. 111–112).

## Where in echem-lab

- `echemlab/solution.py`: `DOMAIN_FACTOR` (6) sets the length of every mesh from the largest
  diffusion coefficient; `_mesh` builds the nodes as the partial sums of eq. 4.1, with
  expansion `MESH_GAMMA` (1.02, or 1.05 when no physical length caps the first spacing).
  `RADIAL_EXPONENT` is eq. 4.62's ξ. The radial term is integrated in conservative form
  with box weights (`_metric`, from Rudolph 2004), so the book is cited for the equation and
  Rudolph for the weights.
- `echemlab/grid.py` (`plan`, module docstring): the adaptive patch takes eq. 4.8's shape,
  dense from the electrode to X_s and expanding beyond. X_s comes from a first run, not from
  a layer thickness chosen in advance. The patch is the first run's own map compressed by a
  common divisor, never coarser than the fixed grid, and frozen for the run. The static
  patch of §6.2 is cited as a published relative. Eq. 4.9, which refines towards a zero-flux
  wall, is not used.
- `echemlab/integral_equation.py`: the sphere's step limit (eq. 4.71) as a check of the
  integral-equation kernel.
- Manual: `docs/manual/11_methods_references.md` (rows "Expanding grid", "Sphere,
  hemisphere, cylinder", "Adaptive grid").

## How it is checked

- Eq. 4.12: `tests/test_core_weights.py::test_a1_cottrell_at_the_default`,
  `tests/test_algebraic_rows.py::test_a1_cottrell_through_the_nernst_row`,
  `tests/test_default_engine.py::test_planar_cottrell_through_engine_run_default`.
  Its integral, the charge, is `tests/test_programme.py::test_b_chronocoulometry_is_the_integral_of_cottrell`.
- Eq. 4.13: `tests/test_core_weights.py::test_a2_cottrell_profile`.
- Eqs. 4.15 and 4.19: `tests/test_staircase_technique.py::test_g4_solution_staircase_is_compton_eq_4_15`
  and `::test_g5_sampling_at_gamma_0_3_reproduces_the_cv_peak`, through the helper `_compton_scv`.
- Eqs. 4.36–4.37: `tests/test_core_weights.py::test_a7_quasi_reversible_step`.
- Eqs. 4.69–4.70: `tests/test_oracle_ie.py::test_sphere_step_matches_its_closed_form` and
  `::test_small_sphere_step_matches_its_closed_form_at_large_a_sqrt_h`, with
  `tests/test_oracle_mixed.py::test_sphere_step_reference_limits`. The closed form in
  these tests is the book's rewritten in terms of the forward and backward rate constants.
- Eq. 4.71: `tests/test_core_radial.py::test_b1_cottrell_at_a_sphere`,
  `tests/test_oracle_ie.py::test_sphere_step_closed_form_tends_to_eq_4_71`.
- Eq. 5.36 (planar limit, large excess of the reagent): `tests/test_second_order_native.py::test_d6_second_order_catalysis_plateau`.
- Eq. 5.37 in its planar limit (Delahay–Stiehl): `tests/test_core_weights.py::test_c4_catalytic_step`
  (the test cites the same form to Delahay–Stiehl via Bieniasz 2000).
- Eq. 4.8: `tests/test_adaptive_grid.py::test_a_patch_compresses_the_map_up_to_its_edge_and_conserves_the_domain`.

## Notes

- Eqs. 4.36 and 4.69 print the exponent as "exp(χ/2)² erfc(χ/2)". Read as exp(χ²/4), they
  become the standard erfcx form, which the tests of eqs. 4.36–4.37 and 4.69–4.70 use; the
  other reading, e^χ, grows without bound and cannot be a current (pp. 85 and 92).
- Eqs. 5.36–5.38 (pp. 111–112) print k₁ + k₋₁ without primes. The square root is a
  length⁻¹ only for the pseudo-first-order constants k′₁ = k₁c*_Y and k′₋₁ = k₋₁c*_Z (p. 107),
  so read them as primed.
- The book's h and T_max are in units of the electrode-scale ε, so only the ratios (6√T_max, ω)
  carry over to echem-lab's physical units.
