---
type: reference
key: caracotsios_stewart1985
title: "Sensitivity analysis of initial value problems with mixed ODEs and algebraic equations"
authors: ["M. Caracotsios", "W. E. Stewart"]
container: "Computers & Chemical Engineering"
volume: "9"
year: 1985
pages: "359–365"
doi: "10.1016/0098-1354(85)85014-6"
doi_note: "title as printed; Crossref gives \"odes\" in lower case"
tags: [forward-sensitivities, dae, staggered-corrector, parameter-identifiability, radau-iia]
used_in: [echemlab/integrators.py]
validated_by: [tests/test_integrators.py::test_sens_linear_ode_closed_form, tests/test_integrators.py::test_sens_index1_dae_closed_form, tests/test_integrators.py::test_sens_off_path_equals_upstream_with_and_without_hook, tests/test_sensitivities.py::test_i2_extended_against_refined_differences]
---

# Caracotsios and Stewart 1985

A short method paper on forward parametric sensitivities W = ∂u/∂θ of E u′ = f(t, u; θ),
with E any constant matrix, so that algebraic equations may be mixed with ODEs. It is
built into the BDF code DASSL. The sensitivities enter its local error test.

## What echem-lab takes from it

- Eqs. 4a–4b (p. 359): the sensitivity equations E W′ − J W = ∂f/∂θ with
  W(t₀) = ∂u₀/∂θ.
- Eqs. 10–11 (p. 361): the simultaneous corrector on the joint system, which the paper
  rejects because it needs second derivatives. echem-lab does not run it either.
- Eqs. 12–15 (p. 361): the staggered step. The state's corrector converges first, and the
  sensitivity equation, linear and with the same coefficients, is solved afterwards at the
  converged state. The paper credits the shared coefficients to earlier work (p. 360).
- The warning on p. 361: tolerances on u give a good W only if J is updated before W is
  computed; if the iteration matrix is updated only occasionally, the tolerances on W are
  essential.

echem-lab takes the principle; the scheme differs, as described below.

## Where in echem-lab

- `echemlab/integrators.py` (`MassMatrixRadau._sens_step`, `_sens_iterate`,
  `SensitivityHook`): after each accepted step, the linear collocation system of
  s = ∂y/∂p is solved for all parameters at once with the stage Jacobians J(Y_j) of the
  accepted step and ∂f/∂p at the stages. The docstring says so: the staggered principle of
  this paper, applied to Radau IIA instead of BDF. The system is iterated like Newton on the
  step's own LU pair, and s gets the integrator's own cubic dense output.
- Differences, echem-lab's own: Radau IIA collocation instead of BDF; an iteration stopped by
  a tolerance (`SENS_TOL`, at most `SENS_MAXITER` iterations) instead of one direct solve; and
  the sensitivities stay out of step-size control. With a hook the steps, counts and y are
  identical to the run without one, which a fit checks before it trusts a sensitivity
  Jacobian. The paper's warning on p. 361 is met by fresh stage Jacobians and an iteration on
  the exact collocation system, stopped at `SENS_TOL`.
- Index-2 rows (the Nernst multiplier) are beyond the paper, whose solvability condition is
  index 1 (eq. 7, p. 360).
- Manual: `docs/manual/11_methods_references.md` (row "Forward sensitivities").

## How it is checked

- `tests/test_integrators.py::test_sens_linear_ode_closed_form`,
  `::test_sens_nonlinear_ode_stage_jacobians`, `::test_sens_index1_dae_closed_form` and
  `::test_sens_index2_dae_closed_form`: the sensitivities against closed forms, with the
  Jacobian varying inside a step, for ODEs and for DAEs of both indices.
- `tests/test_integrators.py::test_sens_off_path_equals_upstream_with_and_without_hook`: the
  run with sensitivities equals the plain run.
- `tests/test_integrators.py::test_sens_reproduces_prototype_cases`: against finite
  differences of whole runs.
- `tests/test_sensitivities.py::test_i2_extended_against_refined_differences` and
  `::test_i2_a_nernst_row_beside_a_kinetic_transfer`: through the core.
- No test uses the paper's own example (a batch reactor with 90 equations and no closed form).

## Notes

- Eq. 11 (p. 361) prints the range as "i = i, 2, … m"; it means i = 1, 2, …, m.
- Eq. 13 (p. 361) lacks the tilde on its first term. Neither misprint changes the method.
- The paper never uses the word "staggered"; it says the sensitivity equations are solved
  "directly" (p. 359) after the state. "Staggered direct" is the name later literature gives
  the scheme.
- Without error control on W, the paper's warning applies to echem-lab's choice.
  `tests/test_sensitivities.py` holds each column to 1e-4 of its maximum, and two classes
  of column to 1e-3, where steps sized by y alone grow long while the column changes fast.
