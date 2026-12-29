---
type: reference
key: amatore2010
title: "A new strategy for simulation of electrochemical mechanisms involving acute reaction fronts in solution: Principle"
authors: ["C. Amatore", "O. Klymenko", "I. Svir"]
container: "Electrochemistry Communications"
volume: "12"
year: 2010
pages: "1170–1173"
doi: "10.1016/j.elecom.2010.06.009"
tags: [adaptive-grid, reaction-front, ee-mechanism, comproportionation, finite-difference, simulation]
used_in: [echemlab/grid.py]
validated_by: [tests/test_adaptive_grid.py::test_d8_ee_at_equal_d_on_the_adaptive_grid, tests/test_adaptive_grid.py::test_d9_ee_front_with_unequal_d_on_the_adaptive_grid, tests/test_adaptive_grid.py::test_reaction_extent_squares_a_shorthand_second_order_step, tests/test_second_order_fronts.py::test_d8_ee_comproportionation_at_equal_d_leaves_the_cv_unchanged]
---

# Amatore, Klymenko and Svir 2010

A four-page communication on a finite-difference grid that follows reaction fronts in solution.
An exponentially expanding grid, compressed at the electrode, copes with kinetic layers that sit
on the electrode, but not with a sharp front that forms in the bulk and moves outwards at a
speed not known in advance, as in an EE sequence with fast comproportionation. The paper
argues that where the reaction term R_i is large the diffusion term must balance it (the
pure-kinetic limit), so the spatial error of the three-point second difference is set by the
curvature of the rate profile, and the grid must be fine where |R_i| peaks. It locates fronts by
the maxima of |R_i|, filters weak ones by a threshold, covers each front with a uniform mesh of
at least m nodes, and re-places these patches at every time step.

## What echem-lab takes from it

- Eq. 9 (p. 1173): a front is significant where δ²_max·R_i/(D_min·c_ref) exceeds a limit,
  with lim = 1 "found perfectly adequate" and c_ref the smallest non-zero initial
  concentration (pp. 1172–1173). δ_max = 6√(D_max t_max) (p. 1171).
- The start (p. 1173): a classical exponentially expanding grid with relatively few nodes.
- Eqs. 5 and 7 (p. 1171): in the pure-kinetic limit the curvature of a profile is set by the
  reaction rate, and the truncation error is proportional to the curvature of R (Δx²/12D times
  ∂²R/∂x²).
- Eqs. 2–4 (p. 1171) and Fig. 2 (p. 1172): the EE mechanism with comproportionation
  A + C ⇌ 2B, whose constant is fixed by the two formal potentials, as a test case. With equal
  diffusion coefficients the CV does not depend on the comproportionation rate, and the paper's
  computed CVs agree to within 0.05 % (p. 1173).

## Where in echem-lab

- `echemlab/grid.py` (`reaction_extent`): eq. 9 sets how far the adaptive patch reaches. The far
  edge X_s of the patch is one first-run interval past the farther of the last node asked for by the
  curvature indicator and the last node where a step passes eq. 9. echem-lab applies eq. 9 to each
  step's net rate, as the paper's Fig. 1b plots it (p. 1171), not to the species term R_i of eq. 1.
  It takes the modulus |r| from p. 1171, which reads the fronts' extent from the absolute values of
  the reaction terms; eq. 9 is printed without one.
- `echemlab/grid.py` (`first_run_mesh`): the coarse first run, on an exponentially expanding
  grid as the paper starts (p. 1173); the expansion, 1.05, is echem-lab's. Unlike the
  paper's start, its first step keeps every a-priori length (reaction layers, the step cap).
- `echemlab/grid.py` (`indicator`, `plan`): the size of the patch comes from a curvature
  indicator, motivated by the pure-kinetic limit (eq. 5). The indicator is echem-lab's own and
  is scaled on a Cottrell run.
- `tests/test_second_order_fronts.py` (`ee`): the paper's EE mechanism, with k⁰ = 100 cm s⁻¹ in
  place of the paper's 10⁴ (both are reversible at 1 V s⁻¹).
- Manual: `docs/manual/03_simulate.md`, `docs/manual/11_methods_references.md` (row
  "Adaptive grid").

## How it is checked

- `tests/test_second_order_fronts.py::test_d8_ee_comproportionation_at_equal_d_leaves_the_cv_unchanged`
  and `tests/test_adaptive_grid.py::test_d8_ee_at_equal_d_on_the_adaptive_grid`: the paper's own
  validation. At equal D the CV at k_f = 10³, 10⁶, 10⁹ and 5·10¹⁰ M⁻¹ s⁻¹ (Fig. 2's values) is
  compared with the k_f = 0 run, within 2·10⁻⁵ of the peak current on both the fixed and the
  adaptive grid. Like the paper's, it checks an invariance of the current, not the resolution of the
  profiles.
- `tests/test_adaptive_grid.py::test_d9_ee_front_with_unequal_d_on_the_adaptive_grid`: a front
  with unequal diffusion coefficients (D_B = 4D), which is echem-lab's case and not in the
  paper (p. 1173 leaves unequal D to a later paper), within 5·10⁻⁵ of i_p of a Richardson
  reference from the fixed grid at refine 4 and 8.
- `tests/test_adaptive_grid.py::test_reaction_extent_squares_a_shorthand_second_order_step`:
  the criterion applied to a step's net rate, so that a step at equilibrium is no front.

## Notes

- echem-lab does not use the paper's patch. It plans one static patch from a whole first run,
  frozen for the reported run, from the electrode out to X_s (the shape of Compton, Laborda and
  Ward 2014, eq. 4.8), where the paper places a uniform patch of at least m nodes over each
  front and regrids at every time step. A static patch around the front alone was measured
  and gave a larger error than compressing everything from the electrode, because the small
  error of the fixed grid is a sum of opposite-signed parts at the electrode and at the front.
- The paper's m (nodes per front, m = 30 in Fig. 2) is not echem-lab's divisor, the factor by
  which the first run's spacing is divided.
