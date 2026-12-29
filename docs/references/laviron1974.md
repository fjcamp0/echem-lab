---
type: reference
key: laviron1974
title: "Surface linear potential sweep voltammetry"
authors: ["E. Laviron"]
container: "Journal of Electroanalytical Chemistry and Interfacial Electrochemistry"
volume: "52"
year: 1974
pages: "395–402"
doi: "10.1016/S0022-0728(74)80449-3"
tags: [surface-voltammetry, adsorbed-layer, frumkin-isotherm, lateral-interaction, reversible, peak-width]
used_in: [echemlab/surface.py, echemlab/mixed.py, echemlab/literature.py, app_parts/simulate_tab.py]
validated_by: [tests/test_surface.py::test_frumkin_peak_height_and_width, tests/test_surface.py::test_frumkin_shift, tests/test_surface.py::test_frumkin_width_formula_matches_the_simulated_peak_at_the_limit, tests/test_literature_cases.py::test_frumkin_case_targets_are_laviron_closed_forms, tests/test_literature_cases.py::test_case_reproduces_its_printed_row, examples/literature/laviron1974_frumkin/]
---

# Laviron 1974

A theory of linear-sweep voltammetry of a reversible couple whose two forms are both strongly
adsorbed, in fast adsorption equilibrium, with a Frumkin-type isotherm that includes water
displacement and interactions between the adsorbed molecules. With strong adsorption the
adsorbed amount stays constant, so the layer is closed and Nernstian. The paper gives the
current as a function of the oxidised fraction, and from it the peak height, the peak potential
and the peak width. It has no experiments of its own; it re-reads earlier data. The peak shape
depends on a single product, νGθ_T, which can be negative (repulsion) or positive (attraction).

## What echem-lab takes from it

- Eqs. 13–15 (p. 397): the dimensionless current Ψ and its maximum Ψ_p = 1/(4 − 2νGθ_T),
  which is 1/4 for a Langmuir layer (no interaction).
- Eq. 16 (p. 397): the peak potential. With the interaction coefficients that differ between the
  two forms, the peak shifts with coverage by (RT/nF)(a_R − a_O)νθ_T.
- Eq. 17 (p. 398) and eqs. 18–19 (p. 398): the shape of the wave and its width at half height,
  nδ = (2RT/F)|ln[(1+β)/(1−β)] − νGθ_T β|, with β = √[(2−νGθ_T)/(4−νGθ_T)]. At νGθ_T = 0 the width
  is 90.6/n mV (p. 399).
- p. 400: the width goes to zero and Ψ_p to infinity as νGθ_T tends to 2. This is the limit
  echem-lab keeps below (νGθ_T ≤ 1.99 for a reversible layer); past it echem-lab treats a layer with
  finite k_s as a mean-field phase transition; the paper only gives the limit.
- Eqs. 1–2 (p. 395): the isotherm with each form's own interaction constants. echem-lab reads
  them as the statement that the isotherm is a monolayer model on a fixed site density.
  The paper's brace grouping in these two equations is ambiguous; it cancels when both forms
  displace the same number of water molecules.

## Where in echem-lab

- `echemlab/surface.py` (`_frumkin_width`, `_frumkin_logit`, `peak_scale_V`, `G_LIMIT`): the width
  of eqs. 18–19, rewritten in a form that does not lose precision as νGθ_T tends to 2; the Frumkin
  equilibrium is solved from eq. 17 with θ_T. A narrowing factor W(g)/W(0) taken from the same
  equations scales the width used for step-size control.
- `echemlab/surface.py` (`SurfaceModel.g`): νGθ_T is the sum λ − γ − μ + β of the four
  interaction coefficients that echem-lab takes from Laviron and Roullier 1980; the shift of
  eq. 16 maps onto the same four coefficients.
- `echemlab/mixed.py`: eqs. 1–2 are the reason an interacting layer in a mixed model must
  be a monolayer with a site capacity, and why its uptake and release rates stay Langmuir.
- `echemlab/literature.py` (`psi_p_ads`, `fwhm_mV`): the observables of a layer case are the
  peak of eq. 13 and the width δ of the paper.
- `app_parts/simulate_tab.py` (`surface_references`): the reference peak current
  n²F²vAΓ/4RT is Ψ_p = 1/4 of eqs. 13 and 15.

## How it is checked

- `tests/test_surface.py::test_frumkin_peak_height_and_width`: simulated Ψ_p within 0.1 % of
  eq. 15 and the half-height width within 0.2 mV of eqs. 18–19, at νGθ_T = −1, 1 and 1.5.
- `tests/test_surface.py::test_frumkin_shift`: the peak moves by RT/F when
  (a_R − a_O)νθ_T = 1 (eq. 16), within 0.1 mV.
- `tests/test_surface.py::test_frumkin_width_formula_matches_the_simulated_peak_at_the_limit`:
  eqs. 18–19 at νGθ_T = 1.99, a width of about 48 µV for n = 1, against the simulated peak
  within 0.2 %.
- `tests/test_literature_cases.py::test_frumkin_case_targets_are_laviron_closed_forms` and
  `examples/literature/laviron1974_frumkin/`: Ψ_p, nδ and the shift of eq. 16 as a literature
  case at 25 °C, at νGθ_T = −1, 0, 1 and 1.5.

## Notes

- Eq. 17 (p. 398) prints θ_R in the interaction term where θ_T is meant; echem-lab uses θ_T.
- The numbering jumps from eq. 9 to eq. 11 (pp. 396–397); nothing is missing from the derivation.
- The case n_O ≠ n_R (p. 399) is printed with "If n_O = n_R" where "≠" is meant, and its
  peak-potential expression is not consistent with eqs. 1–2. echem-lab does not use that case.
- The discussion on p. 399 speaks of "the variation of Ψ_p with v"; Ψ_p does not depend on v,
  the current does (eq. 13).
- The paper treats a reversible peak only. Applying the width ratio W(g)/W(0) to an
  irreversible peak, as `peak_scale_V` does, is an echem-lab heuristic for step control, not a
  result of the paper.
