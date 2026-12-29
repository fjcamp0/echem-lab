---
type: reference
key: katelhon2015
title: "Testing and validating electroanalytical simulations"
authors: ["E. Kätelhön", "R. G. Compton"]
container: "Analyst"
volume: "140"
year: 2015
pages: "2592–2598"
doi: "10.1039/c4an02276a"
tags: [simulation, validation, convergence, testing, unequal-diffusion]
used_in: [echemlab/convergence.py, docs/manual/03_simulate.md, docs/manual/11_methods_references.md]
validated_by: [tests/test_core_weights.py::test_a5_unequal_d_midpoint_against_the_exact_curve, tests/test_algebraic_rows.py::test_a5_unequal_d_through_the_nernst_row]
---

# Kätelhön and Compton 2015

A tutorial review on how to test electrochemical simulation software. It sets out three kinds of
test: conservation of the total amount of material, comparison with analytical results for
reversible cyclic voltammetry and chronoamperometry (planar electrode and microdisc), and
convergence studies that sweep each accuracy parameter against an explicit accuracy target. Its
worked example is a one-dimensional finite-difference code, and the point of the paper is that
passing such tests is necessary and never sufficient.

## What echem-lab takes from it

- Statement that a passed test "can never provide a sufficient validation" (p. 2593): the
  wording behind calling echem-lab's convergence check a resolution check, not an accuracy check.
- Section 4 (p. 2596): results converge to the theory value and never match it exactly, so every
  parameter that sets the accuracy needs a study against a stated accuracy target.
- Fig. 2 and eq. 19 (p. 2596): errors against theory, and the spread of the molecule count,
  level off or grow (the peak-current error by up to about threefold, read off the plot)
  when one grid parameter is refined past 10⁻⁷ with the others held. The text does not
  comment on this; echem-lab reads it as "a run that has stopped moving need not be right".
- Fig. 1 caption (p. 2595): the diffusion-coefficient ratio D_B/D_A = 0.5376, used as the
  unequal-D case of the reversible CV tests.
- Eq. 11 (p. 2595), the mid-point potential of a reversible CV with unequal diffusion
  coefficients, in its corrected sign (see Notes). The tests use E₁/₂ − E⁰ = (RT/2F)·ln(D_R/D_O),
  −7.97 mV at this ratio and 25 °C.

## Where in echem-lab

- `echemlab/convergence.py` (module docstring and `RESOLUTION_NOTE`): the check reruns a result at
  finer numerics and says what moved; the docstring and the note cite the paper for "resolution,
  not accuracy".
- `docs/manual/03_simulate.md` (the convergence-check section) cites Fig. 2, p. 2596, and the same
  three-fold growth.
- `docs/manual/11_methods_references.md`: the Convergence check row and the references table.

## How it is checked

- `tests/test_core_weights.py::test_a5_unequal_d_midpoint_against_the_exact_curve`: D_R/D_O =
  0.5376, the simulated peak mid-point against the exact reversible curve at the run's own
  switching potential, within 0.2 mV, and ΔE_p within 0.3 mV.
- `tests/test_algebraic_rows.py::test_a5_unequal_d_through_the_nernst_row`: the same case through
  the algebraic Nernst row, same tolerances, and the peak current function within the default
  relative tolerance (5 × 10⁻⁵).
- The convergence check itself compares two numerical runs, not a run against theory, so no test
  reproduces the paper's study.
  `tests/test_convergence_provenance.py::test_a_coarse_native_run_is_flagged_and_its_manifest_records_it`
  tests that the check flags a coarse run; it takes no number from the paper.

## Notes

- Eq. 11 (p. 2595) prints the sign of the log term the wrong way round: for A + ne⁻ ⇄ B
  the mid-point is E⁰_f + (RT/2F) ln(D_B/D_A). Fig. 2's mid-point error stays near 10⁻⁴ at
  every grid step, far below the 16 mV the printed sign would leave, and Fig. 1 draws the
  mid-point lines at about −8 mV (taking E⁰_f = 0). The tests use the corrected form.
- Eq. 16 (p. 2595, the microdisc half-wave potential) has γ = √(D_B/D_A) in print; a steady-state
  derivation gives D_A/D_B. echem-lab has no 2D solver and does not use eq. 16.
- Eq. 18 (p. 2595) prints 0.8863 where Shoup and Szabo have 0.8862 (the value √π/2 = 0.886227).
- The paper's convergence study measures error against analytical values over a sweep of each
  parameter; echem-lab's check is a self-comparison after one refinement step. The two answer
  different questions.
