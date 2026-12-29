---
type: reference
key: hairer_wanner1996
title: "Solving Ordinary Differential Equations II: Stiff and Differential-Algebraic Problems"
authors: ["E. Hairer", "G. Wanner"]
container: "Springer Series in Computational Mathematics 14, 2nd rev. ed., Springer, Berlin Heidelberg"
year: 1996
pages: "74, 118–127, 372–381, 403, 539–540, 572–573"
doi: "10.1007/978-3-642-05221-7"
doi_note: "book DOI printed on the copyright page (Crossref gives the title without its subtitle); ISBN 978-3-642-05220-0"
tags: [stiff-ode, radau-iia, mass-matrix, dae, newton-iteration, step-control]
used_in: [echemlab/integrators.py, echemlab/surface.py]
validated_by: [tests/test_integrators.py::test_sentinel_identity_mass_equals_upstream_radau, tests/test_integrators.py::test_mass_matrix_convergence_order, tests/test_integrators.py::test_index1_dae_closed_form, tests/test_integrators.py::test_index2_dae_closed_form, tests/test_algebraic_rows.py::test_a3_a4_nernst_row_against_the_exact_curve]
---

# Hairer and Wanner 1996

Volume II of the Hairer–Nørsett–Wanner monograph: stiff problems (ch. IV), multistep methods
for them (ch. V), singular perturbations and index-1 differential-algebraic equations
(ch. VI), higher-index equations (ch. VII), with the Fortran codes in an appendix. Section
IV.8 is the design document of RADAU5, the three-stage, order-5 Radau IIA code. SciPy's
`Radau` re-implements that algorithm and cites IV.8 as its method reference.

## What echem-lab takes from it

echem-lab's integrator is a vendored copy of SciPy 1.18.1's `Radau`. SciPy's class has no
mass matrix; echem-lab adds the book's own mass-matrix form (p. 127). Both the method and
the mass form are therefore the book's.

- Table 5.6 (p. 74): the Radau IIA tableau for s = 3, order 5. The method is stiffly
  accurate (p. 376, eq. 1.13), so the step end is the last stage value.
- IV.8, eqs. 8.2b–8.25 (pp. 119–124): the simplified Newton iteration in transformed form,
  its convergence test and restart rule, the starting values from the previous step's
  collocation polynomial (8.5′), the error estimate (8.16–8.20), the step-size rule (8.21)
  and the predictive controller (8.23–8.25).
- Eqs. 8.13a, 8.19a, 8.27 (p. 127): the same method for M y′ = f(x, y) with a constant matrix
  M. echem-lab uses a constant diagonal M, so a mass that depends on y or t is outside the
  method.
- VI.1 (pp. 374–380, eqs. 1.17–1.24): the method applies unchanged when M is singular. The
  zero rows are the algebraic constraints of an index-1 problem, and the order is kept.
  Radau IIA is stiffly accurate, which is what makes this work.
- VII.7 (pp. 539–540) and the RADAU5 listing (p. 572): index-2 variables enter the error
  estimate multiplied by h.
- VI.3, Table 3.1 (p. 403): the error bound for the stiff component of a singular perturbation
  problem, O(h⁵) + O(ε h³) for s = 3, ε the small parameter (in the test, the small mass c of
  the stiff row).

## Where in echem-lab

- `echemlab/integrators.py` (`MassMatrixRadau`): the tableau constants, the transformation of the
  iteration matrix, `solve_collocation_system` (Newton), the error estimate, `predict_factor` (step
  control) and the dense output are the book's through SciPy. The module docstring lists echem-lab's
  changes: the mass matrix in the Newton residual, the iteration matrices and the error estimate
  (eqs. 8.13a, 8.27, 8.19a); algebraic rows with a per-row DAE index, with RADAU5's index-2 scaling
  by h in the error norm, which echem-lab also applies to the Newton norm; per-row tolerances;
  forward sensitivities; and the Jacobian age cap.
- `echemlab/surface.py` (`RADAU_C1`): the first collocation node (4 − √6)/10 of Table 5.6,
  before which a step's polynomial slope is an extrapolation. The surface solver also cites
  VI.1 and VI.3 for treating a very fast Kirchhoff term as a state of its own.
- `tests/test_ohmic_layer_speed.py`: an independent reference written as an index-1 problem
  in state-space form (VI.1, p. 374, eq. 1.8).
- Manual: `docs/manual/11_methods_references.md` (rows "MassMatrixRadau", "R_u and C_dl
  (Kirchhoff row)", "Jacobian age cap").

## How it is checked

- `tests/test_integrators.py::test_sentinel_identity_mass_equals_upstream_radau`: with M = I
  the copy equals the installed SciPy `Radau` step for step, so the book's method is
  SciPy's. `::test_sentinel_rejected_step_reestimate_equals_upstream_radau` covers the
  re-estimate after a rejected step (eq. 8.20).
- `tests/test_integrators.py::test_mass_given_first_step_equals_divided_ode`,
  `::test_mass_constant_jacobian_equals_divided_ode`, `::test_mass_matrix_is_not_ignored` and
  `::test_mass_matrix_closed_form_with_scaled_component`: the mass form agrees with the ODE
  divided through by M, and with a closed form.
- `tests/test_integrators.py::test_mass_matrix_convergence_order`: classical order 5 where
  the step is resolved, and the order reduction Table 3.1 predicts for the stiff component.
- `tests/test_integrators.py::test_index1_dae_closed_form`, `::test_index2_dae_closed_form`
  and `::test_index2_scaling_acts`: singular M against closed forms, and the h-scaling.
- `tests/test_algebraic_rows.py::test_a3_a4_nernst_row_against_the_exact_curve`: a Nernst row
  (an algebraic constraint) through the core.
- `tests/test_jacobian_age.py::test_mm_radau_jac_max_age_refreshes_a_jacobian_that_moves_with_t`:
  the age cap, which the book does not have.

## Notes

- Differences between SciPy and the book, inherited unchanged: SciPy needs at least two
  Newton iterations (the book's η₀ lets a step stop after one); the Newton tolerance and
  the maximum number of iterations differ from the RADAU5 defaults (pp. 572–573); the better
  error estimate (8.20) is used only after a rejected step, not in the first step; the
  step is kept for any growth factor below 1.2, where the book's band on p. 124 is 1.0 to 1.2.
