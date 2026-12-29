---
type: reference
key: weber1994
title: "Voltammetry of Redox-Active Groups Irreversibly Adsorbed onto Electrodes. Treatment Using the Marcus Relation between Rate and Overpotential"
authors: ["K. Weber", "S. E. Creager"]
container: "Analytical Chemistry"
volume: "66"
year: 1994
pages: "3164–3172"
doi: "10.1021/ac00091a027"
tags: [marcus-theory, surface-voltammetry, reorganisation-energy, electron-transfer-rate, self-assembled-monolayer, adsorbed-layer]
used_in: [echemlab/surface.py, echemlab/mechanism.py, echemlab/mixed.py, app_parts/sidebar.py, app_parts/mixed_form.py]
validated_by: [tests/test_surface.py::test_marcus_rates_match_the_weber_integrals, tests/test_surface.py::test_marcus_rate_levels_off_where_butler_volmer_keeps_rising, tests/test_surface.py::test_marcus_rate_table_matches_direct_quadrature, tests/test_surface.py::test_marcus_layer_matches_an_independent_ode_with_quad_rates, tests/test_film_kinetics.py::test_thin_marcus_film_is_the_marcus_layer, tests/test_oracle_mixed.py::test_marcus_rates_against_independent_quadrature_and_zeng, tests/test_surface.py::test_marcus_rate_departs_from_butler_volmer_as_eta_squared_over_4_lambda]
---

# Weber and Creager 1994

Laviron's treatment of a diffusionless redox layer assumes Butler–Volmer kinetics, so peak
potentials move linearly with the logarithm of the sweep rate once the wave is irreversible.
Weber and Creager replace Butler–Volmer by the nonadiabatic Marcus rate for a metal electrode, an
integral over the Fermi–Dirac distribution of the electrode states, and simulate the sweeps of
the layer. For a reorganisation energy below about 2 eV the peaks move further from E⁰′ at high
sweep rate than Laviron predicts, because the rate stops growing exponentially once the
overpotential reaches the reorganisation energy. They fit peak potential against log sweep rate
for a ferrocene-terminated alkanethiol monolayer on gold, with the standard rate constant and
the reorganisation energy free. A dispersion of rate constants broadens the waves but keeps the
peak potential linear in log sweep rate, so curvature of that plot signals Marcus kinetics.

## What echem-lab takes from it

- Eqs. 1A and 1B (p. 3167): the oxidation and reduction rate constants as the Gaussian-weighted
  Fermi integral over electrode states, with the reorganisation energy λ and the overpotential η
  in energy units.
- The normalisation (p. 3167): the energy-independent prefactor is eliminated by requiring
  k_ox = k_red = k_o at η = 0. echem-lab uses the same normalisation, so its standard rate
  constant k_s of a Marcus couple is the paper's k_o.
- Detailed balance, which follows from eqs. 1A and 1B on completing the square: k_ox = k_red·e^η,
  equivalent to a transfer coefficient of one half at η = 0. echem-lab computes only k_red and
  derives k_ox.

## Where in echem-lab

- `echemlab/surface.py` (`marcus_log_kred`, `_marcus_spline`, `MARCUS_LAMBDA_RANGE_EV`): ln
  k_red/k_s as the eq. 1B integral in x = (ε − ε_F)/kT, by the trapezoid rule on a grid centred
  on the integrand's mode, read from a spline. Solution couples and layers share the table.
- `echemlab/mechanism.py`: Marcus kinetics is accepted for n = 1 only, because eqs. 1A and 1B are
  one-electron rates.
- `echemlab/mixed.py`, `app_parts/sidebar.py`, `app_parts/mixed_form.py`: the same rate in mixed
  models and the λ (eV) input.
- Manual: `docs/manual/11_methods_references.md` (rows "Marcus–Hush–Chidsey transfer" and "Layer
  with Marcus–Hush–Chidsey kinetics"), `docs/manual/03_simulate.md`,
  `docs/manual/13_mixed_models.md`.

## How it is checked

- `tests/test_surface.py::test_marcus_rates_match_the_weber_integrals`: ln k_red and ln k_ox
  against eqs. 1A and 1B evaluated by adaptive quadrature in the test, normalised at η = 0, within
  1e-9, for λ = 0.2, 0.87 and 5 eV.
- `tests/test_surface.py::test_marcus_rate_levels_off_where_butler_volmer_keeps_rising`: at
  λ = 0.2 eV, ln k_red moves by less than 0.01 between η = −1 and −2 V, where Butler–Volmer would
  move it by 19.5.
- `tests/test_surface.py::test_marcus_rate_table_matches_direct_quadrature`: the spline the
  solver reads equals `marcus_log_kred` to 1e-8 in ln k, over |η| up to 99 kT.
- `tests/test_surface.py::test_marcus_layer_matches_an_independent_ode_with_quad_rates`: a
  Marcus layer (λ = 0.3 eV) against an ODE with rates by quadrature, within 1e-6 of the peak
  current.
- `tests/test_film_kinetics.py::test_thin_marcus_film_is_the_marcus_layer`: a thin film with
  λ = 0.5 eV equals the Marcus layer within 1e-3 of the peak current.
- `tests/test_oracle_mixed.py::test_marcus_rates_against_independent_quadrature_and_zeng`: the
  mixed-model rate table against an independent quadrature of eq. 1B, within 1e-8.
- `tests/test_surface.py::test_marcus_rate_departs_from_butler_volmer_as_eta_squared_over_4_lambda`:
  at large λ the rate tends to Butler–Volmer with α = ½, the departure being −η²/4λ in ln k.

## Notes

- Figures 3 (p. 3168), 5 (p. 3169) and 6B (p. 3170) of the paper give rates and peak potentials
  that could serve as end-to-end targets. They are not used as test targets.
- echem-lab integrates the potential-dependent ODE of the layer; the paper's eq. 2 (p. 3168)
  is a staircase of small potential steps. The two coincide as the step goes to zero.
- Applying the rate to couples that diffuse in solution goes beyond the paper, which derives and
  tests it for adsorbed groups only. That transfer rests on the same rate law with a different
  k⁰, as in Henstridge et al. 2012.
- On p. 3170 the Fig. 6 caption gives k_o = 6.6 s⁻¹ for the fitted line while the text gives
  7.0 s⁻¹ (6.6 for a second data set); the page does not settle which is right.
