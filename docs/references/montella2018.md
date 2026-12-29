---
type: reference
key: montella2018
title: "Further investigation of the equivalence of staircase and linear scan voltammograms. III-Averaged-current staircase voltammetry applied to electrochemical reactions involving adsorbed species"
authors: ["C. Montella"]
container: "Journal of Electroanalytical Chemistry"
volume: "808"
year: 2018
pages: "348–361"
doi: "10.1016/j.jelechem.2017.12.016"
related: ["C. Montella, J. Electroanal. Chem. 817 (2018) 73–88, doi 10.1016/j.jelechem.2018.03.050 (Part IV, soluble species; key montella2018_iv)"]
tags: [staircase-voltammetry, adsorption, surface-layer, ohmic-drop, double-layer-charging]
used_in: [echemlab/solution.py, echemlab/surface.py, app_parts/fit_cv.py, app_parts/simulate_tab.py]
validated_by: [tests/test_staircase_technique.py::test_g2_layer_staircase_is_montella_iii, tests/test_staircase_technique.py::test_g3_layer_staircase_behind_ru_and_cdl_is_montella_eq35, tests/test_staircase_layers.py::test_g2_layer_staircase_through_surface_simulate, tests/test_staircase_layers.py::test_g3_layer_staircase_behind_ru_and_cdl_through_surface_simulate, tests/test_staircase_layers.py::test_a_nernstian_layer_staircase_is_its_closed_form_and_the_fast_core_limit]
---

# Montella 2018

Part III of a series on when a staircase voltammogram equals the linear-scan one, now for a
reaction of an adsorbed layer. It writes the Langmuir (and Frumkin) layer in dimensionless
form, solves the response of a cyclic staircase step by step in closed form for the case
without ohmic drop, and integrates the model numerically when an uncompensated resistance and
a double-layer capacitance are added. It compares the current sampled at a fraction γ of each
step, the step average, and the ramp current.

## What echem-lab takes from it

- Eq. 10: the dimensionless rate constant Λ = k*/(zfv) and the dimensionless time and current.
  echem-lab's staircase tests set k_s = Λ·f·v with z = 1.
- Eq. 13, with the sentence after eq. 15: for a reversible (Nernstian) layer the staircase
  current sampled at any fraction of a step is identically zero (when ohmic drop is
  disregarded), so no sampling fraction makes a staircase equal the ramp. echem-lab therefore
  keeps a Nernstian layer without R_u on its ramp default when asked for a staircase.
- Eqs. 16–20: the coverage on each step relaxes at first order towards its equilibrium
  value, with the earlier steps summed from the initial equilibrium coverage (eq. 17);
  from it, the current sampled at fraction γ of step n (eq. 19) and its step average
  (eq. 20).
- Eqs. 30, 33 and 35: the layer behind an uncompensated resistance with a double-layer
  capacitance (dimensionless ρ and K), its total current, and the step average of it.
  The tests use the parameters of Fig. 4 (Δξ = 0.2, ρΛ = 0.05, K = 0.03); no value is
  read off the figures.

## Where in echem-lab

- `app_parts/fit_cv.py` (`_nernst_layer`): a Nernstian layer without R_u is read, sampled at
  the end of a step, as zero current (eq. 13), so the fit keeps the ramp default.
- `echemlab/solution.py`: the start of a programme with a first jump follows eq. 17, which
  begins from the equilibrium coverage at the initial potential.
- `echemlab/surface.py` (comment above the staircase path): eqs. 30 and 35 are the reference
  for the core's staircase behind R_u with C_dl.
- `app_parts/simulate_tab.py`: the note shown when a staircase has no closed-form check says the
  test suite checks it against this paper.

## How it is checked

- `tests/test_staircase_technique.py::test_g2_layer_staircase_is_montella_iii`, and the
  same through `surface.simulate` in `tests/test_staircase_layers.py::test_g2_layer_staircase_through_surface_simulate`:
  sampled (eq. 19) and averaged (eq. 20) currents of a Langmuir layer, Λ = 0.01, 1, 100,
  within 1e-6 of the largest averaged current.
- `…::test_g3_layer_staircase_behind_ru_and_cdl_is_montella_eq35` and
  `…::test_g3_layer_staircase_behind_ru_and_cdl_through_surface_simulate`: the step
  average equals eq. 35 from the core's own coverage and potential (1e-10) and eq. 30
  integrated apart with SciPy (1e-6), at ρ = 0.03, 0.3, 3.
- `tests/test_staircase_layers.py::test_a_nernstian_layer_staircase_is_its_closed_form_and_the_fast_core_limit`:
  a point sample on a hold of a Nernstian layer is zero, as eq. 13 implies (the test
  itself cites no paper).

## Notes

- The file read is the accepted manuscript, without journal pagination: equations and
  figures are cited by number, and the volume and pages in the header are Crossref's.
