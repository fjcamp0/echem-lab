---
type: reference
key: lavironroullier1980
title: "General expression of the linear potential sweep voltammogram for a surface redox reaction with interactions between the adsorbed molecules"
authors: ["E. Laviron", "L. Roullier"]
container: "Journal of Electroanalytical Chemistry and Interfacial Electrochemistry"
volume: "115"
year: 1980
pages: "65–74"
doi: "10.1016/S0022-0728(80)80496-7"
tags: [surface-voltammetry, adsorbed-layer, frumkin-isotherm, lateral-interaction, butler-volmer, any-reversibility]
used_in: [echemlab/surface.py, echemlab/mixed.py, echemlab/start_values.py, echemlab/layers.py, app_parts/about.py]
validated_by: [tests/test_surface.py::test_fast_kinetics_with_asymmetric_interactions_reach_frumkin_limit, tests/test_surface.py::test_frumkin_equilibrium_is_exact_far_from_e0, tests/test_surface.py::test_frumkin_at_the_limit_matches_independent_population_ode, tests/test_frumkin_phase_app.py::test_asymmetric_layer_at_350_k_gives_e0_from_the_centre_not_e_half]
---

# Laviron and Roullier 1980

An extension of Laviron's 1979 theory of a diffusionless surface layer (Butler–Volmer
kinetics, any reversibility, Langmuir isotherm) to a layer with Frumkin-type interactions.
The oxidised and reduced forms occupy the same area, stay in adsorption equilibrium with the
solution, and interact with energies linear in the coverages. The interactions enter the rate
law through four coefficients, two in the reduction term and two in the oxidation term. The
resulting equation for the reduced fraction has no closed solution; the authors integrate it
numerically. Their examples show that with interactions and slow electron transfer the cathodic
and anodic peaks can differ strongly in shape even at a transfer coefficient of one half.

## What echem-lab takes from it

- Eq. 1 (p. 66): coverages θ = Γ/Γ_m with θ_O + θ_R = θ_T. The coefficients below are always
  used already multiplied by θ_T.
- Eq. 3 (p. 66): the rate law. The Butler–Volmer reduction and oxidation terms carry the
  exponentials exp(−2βθ_O − 2γθ_R) and exp(−2λθ_R − 2μθ_O). This is the kinetic law of
  echem-lab's interacting layer, written there as an oxidation rate.
- Eq. 7 (p. 66): the shape parameter νGθ_T = λ − γ − μ + β. It is the same quantity as in
  Laviron 1974, and the validated limit 1.99 is also the largest value the paper lists.
- Eq. 8 (p. 66): the shift parameter sθ_T = λ − γ + μ − β. In the reversible case the wave is
  centred at E⁰′ plus this shift, a positive s moving the wave positive.
- Eqs. 9–10 (p. 67): the paper's own integrated form, the equation for the reduced fraction
  as a function of η with m = RTk_s/nFv. echem-lab integrates the rate law of eq. 3 directly,
  so this equation is a cross-reference, not code.

## Where in echem-lab

- `echemlab/surface.py`: the rate law (`_kinetic_rhs`, `factors`, `rates_grid`), its Jacobian
  (`jac_frumkin`), the equilibrium (`_frumkin_logit`, `_frumkin_centre_target`) and the model
  fields `beta`, `gamma`, `lam`, `mu`, with `SurfaceModel.g` equal to eq. 7.
- `echemlab/layers.py` and `echemlab/mixed.py`: the same law on the core layer block and in
  mixed models. In a mixed model the four coefficients fix only the O/R activity ratio, not
  each species' own interaction, so exchanges with the solution stay Langmuir.
- `app_parts/about.py`: the About text credits the paper for layer interactions up to νGθ_T = 1.99.
- `echemlab/start_values.py` (`_frumkin_e0`): the starting E⁰′ of a Frumkin layer subtracts the
  shift of eq. 8, because E₁/₂ is the centre of the wave, not E⁰′.
- Manual: `docs/manual/11_methods_references.md` (rows "Surface layer" and "E⁰′ (Frumkin
  layer)"), `docs/manual/13_mixed_models.md`.

## How it is checked

- `tests/test_surface.py::test_fast_kinetics_with_asymmetric_interactions_reach_frumkin_limit`:
  with all four coefficients different, a fast kinetic layer matches the reversible layer, and
  the peak height and shift agree with 1/(4 − 2g) and the shift of eq. 8.
- `tests/test_surface.py::test_frumkin_equilibrium_is_exact_far_from_e0`: the equilibrium of
  eq. 3 solved at E − E⁰′ = ±2 V.
- `tests/test_surface.py::test_frumkin_at_the_limit_matches_independent_population_ode`: at
  νGθ_T = 1.99, two cycles, both sweep directions, against the population ODE of eq. 3
  written in the test, within 1e-5 of the peak current.
- `tests/test_frumkin_phase_app.py::test_asymmetric_layer_at_350_k_gives_e0_from_the_centre_not_e_half`:
  the E⁰′ suggestion uses the shift of eq. 8.

## Notes

- Eq. 4 (p. 66) closes its exponential with a mismatched bracket.
- The condition given on p. 67 for peaks of different shape (β ≠ μ and/or β − γ ≠ μ − λ) is not a
  general test: at α = 0.5 the set (β, γ, λ, μ) = (0.5, 0, 0.5, 0) meets it and gives mirror-image
  peaks, while (0.75, −0.75, −0.75, 0.75) fails it and gives very different widths.
- Several figure captions lose their decimal points in print; the values follow from eqs. 7–8.
  The figures are not used as test targets.
- Different coefficient sets give nearly the same curves (p. 73), so k_s cannot be read from
  such data. echem-lab accepts all four coefficients in a fit, but fitting more than two is an
  identifiability problem, not a rule of the paper.
- The paper's current is cathodic positive; echem-lab's is anodic positive. echem-lab also caps
  the common Butler–Volmer exponent at e⁶⁰, which keeps the rate ratio but not the absolute
  rates beyond it; the paper's eq. 3 is not capped.
